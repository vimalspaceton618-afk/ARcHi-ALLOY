"""Exercise a real ALLOY binary on a small, authorized ADA fixture."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time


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

    def run(*argv):
        return json.loads(subprocess.check_output([args.alloy, *argv], text=True))

    def placement_for(devices, rounds):
        return ["--backend", args.backend, "--devices", devices, "--accumulation-steps", str(rounds)]

    rounds = args.accumulation_steps
    placement = placement_for(args.devices, rounds)
    data = ["--release-dir", args.release_dir, "--pin", args.pin,
            "--status", args.status, "--python", sys.executable]
    preflight = run("dp-preflight", *placement)
    parity = run("dp-parity", *placement, "--fixture", args.fixture) if args.fixture else None
    train = ["train-native-packed", *data, *placement]
    with tempfile.TemporaryDirectory(prefix="alloy-dp-") as tmp:
        root = Path(tmp)
        resumed = root / "resume" / "checkpoint.json"
        full = root / "full" / "checkpoint.json"
        run(*train, "--steps", "1", "--out", resumed.parent)
        run(*train, "--steps", "4", "--resume", resumed, "--checkpoint-every", "1",
            "--out", resumed.parent)
        start = time.monotonic()
        result = run(*train, "--steps", "4", "--out", full.parent)
        elapsed = time.monotonic() - start
        raw = full.read_bytes()
        if raw != resumed.read_bytes():
            raise RuntimeError("Restart changed checkpoint bytes")
        envelope = json.loads(raw)
        state = json.loads(envelope["payload_json"])
        version = 6 if rounds == 1 else 7
        batch = rounds * preflight["world_size"]
        if (envelope["format"] != f"alloy-dp-checkpoint-v{version}"
                or preflight["rows_per_update"] != batch
                or result["last_step"]["sequences"] != batch
                or result["last_step"]["accumulation_steps"] != rounds
                or state["data_parallel"] != preflight["placement"]
                or state["optimizer"]["step"] != 4
                or state["processed_sequences"] != 4 * batch
                or result["gpu_trained"] != (args.backend != "dp-flex")):
            raise RuntimeError("Unexpected checkpoint identity or progress")
        def reject(checkpoint, requested, steps, message):
            rejected = subprocess.run(
                [args.alloy, "train-native-packed", *data, *requested, "--steps", str(steps),
                 "--resume", checkpoint, "--out", root / "wrong"], capture_output=True, text=True)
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
        held_out = run("eval-native-packed", *data, "--checkpoint", full, "--split", "validation")
        if not math.isfinite(held_out["loss"]) or held_out["supervised_tokens"] <= 0:
            raise RuntimeError("Invalid validation result")
        print(json.dumps(dict(preflight=preflight, python_parity=parity,
                              version=subprocess.check_output([args.alloy, "--version"], text=True).strip(),
                              release_sha256=args.pin, restart_exact=True, reordered_resume_rejected=True,
                              stale_cursor_rejected=True, changed_accumulation_rejected=True,
                              checkpoint_sha256=hashlib.sha256(raw).hexdigest(),
                              four_step_wall_seconds=elapsed, last_step=result["last_step"],
                              validation_loss=held_out["loss"], validation_tokens=held_out["supervised_tokens"])))


if __name__ == "__main__":
    main()
