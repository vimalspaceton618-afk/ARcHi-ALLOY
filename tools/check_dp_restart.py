"""Exercise a real ALLOY binary on a small, authorized ADA fixture."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def command(*argv, **options):
    # A wedged vendor runtime must not keep a validation run alive indefinitely.
    return subprocess.run(argv, timeout=600, text=True, capture_output=True, **options)


def run(*argv):
    result = command(*argv)
    if result.returncode:
        raise RuntimeError(f"{argv[1]} failed: {result.stderr[-1500:]}")
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alloy", required=True)
    parser.add_argument("--backend", required=True, choices=["dp-flex", "dp-cuda", "dp-rocm"])
    parser.add_argument("--devices", required=True)
    parser.add_argument("--accumulation-steps", type=int, choices=(1, 2), default=1)
    parser.add_argument("--release-dir", required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--status", required=True)
    parser.add_argument("--fixture", help="Pinned Python trace, required for GPU verification")
    args = parser.parse_args()
    if args.backend != "dp-flex" and not args.fixture:
        parser.error("Supply --fixture to check two GPU ranks against batched Python TARS")

    print(json.dumps(verify(args, args.accumulation_steps), allow_nan=False))


def verify(args, rounds, interrupt=False):
    def cli(*argv):
        return run(args.alloy, *argv)

    def placement_for(devices, rounds):
        return ["--backend", args.backend, "--devices", devices, "--accumulation-steps", str(rounds)]

    placement = placement_for(args.devices, rounds)
    release = ["--release-dir", args.release_dir, "--pin", args.pin, "--status", args.status]
    data = [*release, "--python", sys.executable]
    preflight = cli("dp-preflight", *placement)
    parity = cli("dp-parity", *placement, "--fixture", args.fixture) if args.fixture else None
    train = ["train-native-packed", *data, *placement]
    with tempfile.TemporaryDirectory(prefix="alloy-dp-") as tmp:
        root = Path(tmp)
        resumed = root / "resume" / "checkpoint.json"
        full = root / "full" / "checkpoint.json"
        if interrupt:
            # Fail the next real governance check after step one is published.
            # No failure switch is exposed by the training binary.
            wrapper = root / "interrupt"
            wrapper.write_text(
                '#!/bin/sh\nif test -f "$RECOVERY"; then exit 73; fi\nexec "$INTERPRETER" "$@"\n',
                encoding="utf-8")
            wrapper.chmod(0o700)
            interrupted = command(
                args.alloy, "train-native-packed", *release, "--python", wrapper, *placement,
                "--steps", "4", "--checkpoint-every", "1", "--out", resumed.parent,
                env=dict(os.environ, RECOVERY=str(resumed), INTERPRETER=sys.executable))
            if (interrupted.returncode == 0 or "status cannot be verified" not in interrupted.stderr
                    or not resumed.is_file()):
                raise RuntimeError("Verifier outage did not preserve a checkpoint")
            first = json.loads(json.loads(resumed.read_bytes())["payload_json"])
            if first["optimizer"]["step"] != 1 or first["data_parallel"] != preflight["placement"]:
                raise RuntimeError("Interrupted run did not stop at the first publication")
        else:
            cli(*train, "--steps", "1", "--out", resumed.parent)
        continuation = cli(*train, "--steps", "4", "--resume", resumed, "--checkpoint-every", "1",
                           "--out", resumed.parent)
        start = time.monotonic()
        result = cli(*train, "--steps", "4", "--out", full.parent)
        elapsed = time.monotonic() - start
        raw = full.read_bytes()
        if raw != resumed.read_bytes():
            raise RuntimeError("Restart changed checkpoint bytes")
        envelope = json.loads(raw)
        state = json.loads(envelope["payload_json"])
        version = 6 if rounds == 1 else 7
        batch = rounds * preflight["world_size"]
        if (envelope["format"] != f"alloy-dp-checkpoint-v{version}"
                or hashlib.sha256(envelope["payload_json"].encode()).hexdigest() != envelope["payload_sha256"]
                or state["release_manifest_sha256"] != args.pin
                or continuation["steps_executed"] != 3 or result["steps_executed"] != 4
                or continuation["data_parallel"] != preflight["placement"]
                or result["data_parallel"] != preflight["placement"]
                or continuation["gpu_trained"] != (args.backend != "dp-flex")
                or preflight["rows_per_update"] != batch
                or result["last_step"]["sequences"] != batch
                or result["last_step"]["accumulation_steps"] != rounds
                or state["data_parallel"] != preflight["placement"]
                or state["optimizer"]["step"] != 4
                or state["processed_sequences"] != 4 * batch
                or result["gpu_trained"] != (args.backend != "dp-flex")):
            raise RuntimeError("Unexpected checkpoint identity or progress")

        def reject(checkpoint, requested, steps, message):
            rejected = command(
                args.alloy, "train-native-packed", *data, *requested, "--steps", str(steps),
                "--resume", checkpoint, "--out", root / "wrong")
            if (rejected.returncode == 0 or message not in rejected.stderr
                    or (root / "wrong" / "checkpoint.json").exists() or full.read_bytes() != raw):
                raise RuntimeError(f"Expected safe rejection at {message}: {rejected.stderr}")

        wrong = ",".join(reversed(args.devices.split(",")))
        reject(full, placement_for(wrong, rounds), 5, "rank placement differs")
        changed = 3 - rounds
        reason = "rank placement differs" if changed * preflight["world_size"] <= 64 else "rows per update"
        reject(full, placement_for(args.devices, changed), 5, reason)
        # A stale cursor can pass both the outer SHA and step × batch checks.
        stale = root / "stale.json"
        state["native_cursor"] = dict.fromkeys(state["native_cursor"], 0)
        envelope["payload_json"] = json.dumps(state, separators=(",", ":"))
        envelope["payload_sha256"] = hashlib.sha256(envelope["payload_json"].encode()).hexdigest()
        stale.write_text(json.dumps(envelope), encoding="utf-8")
        for target in (4, 5):
            reject(stale, placement, target, "train cursor disagrees")
        held_out = cli("eval-native-packed", *data, "--checkpoint", full, "--split", "validation")
        if (not math.isfinite(held_out["loss"]) or held_out["supervised_tokens"] <= 0
                or held_out["split"] != "validation" or held_out["steps"] != 4
                or held_out["data_parallel"] != preflight["placement"]):
            raise RuntimeError("Invalid validation result")
        return dict(
            preflight=preflight, python_parity=parity, verifier_interrupted=interrupt,
            version=command(args.alloy, "--version", check=True).stdout.strip(),
            release_sha256=args.pin, restart_exact=True, reordered_resume_rejected=True,
            stale_cursor_rejected=True, changed_accumulation_rejected=True,
            checkpoint_sha256=hashlib.sha256(raw).hexdigest(),
            four_step_wall_seconds=elapsed, last_step=result["last_step"],
            validation_loss=held_out["loss"], validation_tokens=held_out["supervised_tokens"])


if __name__ == "__main__":
    main()
