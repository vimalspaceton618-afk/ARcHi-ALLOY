"""Run two-device TARS parity, repeatability and governed recovery on Linux."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import sys

from check_dp_restart import command, run, verify


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_trace(trace, expected):
    hashes = trace["step_sha256"]
    if (trace["placement"] != expected or trace["optimizer_device"] != expected["devices"][0]
            or trace["passed"] is not True or trace["routes_activity_and_clocks_match"] is not True
            or trace["steps"] != 4 or len(hashes) != 4 or len(set(hashes)) != 4
            or not all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes)):
        raise RuntimeError("Missing or inconsistent numerical parity evidence")
    return hashes


def check_placement(preflight, backend, devices, rounds):
    placement = preflight["placement"]
    gpu = backend != "dp-flex"
    hardware = placement["hardware"]
    if (preflight["gpu"] is not gpu or preflight["device_arithmetic_passed"] is not True
            or preflight["world_size"] != 2 or preflight["optimizer_device"] != devices[0]
            or placement["fabric"] != backend.removeprefix("dp-")
            or placement["devices"] != devices or placement.get("accumulation_steps", 1) != rounds
            or preflight["rows_per_update"] != 2 * rounds or preflight["accumulation_steps"] != rounds
            or len(hardware) != (2 if gpu else 0)
            or len(set(hardware)) != len(hardware) or not all(hardware)):
        raise RuntimeError("Device preflight differs from requested pair")
    return placement


def check_repeat(original, replay):
    if replay != original:
        step = next(i for i, (a, b) in enumerate(zip(original, replay), 1) if a != b)
        raise RuntimeError(f"Repeated run changed numerical state at step {step}")


def validate(args):
    if not re.fullmatch(r"[0-9]+,[0-9]+", args.devices):
        raise ValueError("Specify exactly two comma-separated device ordinals")
    devices = [int(n) for n in args.devices.split(",")]
    if devices[0] == devices[1]:
        raise ValueError("Device ordinals must differ")
    binary = digest(args.alloy)
    fixture = digest(args.fixture)
    results = []
    for rounds in (1, 2):
        print(f"Checking {args.backend} on {args.devices}, accumulation={rounds}", file=sys.stderr)
        report = verify(args, rounds, interrupt=True)
        placement = check_placement(report["preflight"], args.backend, devices, rounds)
        if results and placement["hardware"] != results[0]["preflight"]["placement"]["hardware"]:
            raise RuntimeError("Physical pair changed between accumulation settings")
        original = check_trace(report["python_parity"], placement)

        def parity(order):
            return run(args.alloy, "dp-parity", "--backend", args.backend,
                       "--devices", ",".join(map(str, order)), "--accumulation-steps",
                       str(rounds), "--fixture", args.fixture)

        replay = check_trace(parity(devices), placement)
        check_repeat(original, replay)
        # Reversing a fresh run exercises the other optimizer owner. Both pass
        # independently against Python. Different cards can round differently.
        swapped = dict(placement, devices=devices[::-1], hardware=placement["hardware"][::-1])
        reverse = parity(devices[::-1])
        report["reverse_bitwise_equal"] = check_trace(reverse, swapped) == original
        report["reverse_parity"] = reverse
        report["repeat_exact"] = True
        results.append(report)

    if binary != digest(args.alloy) or fixture != digest(args.fixture):
        raise RuntimeError("Executable or trace changed during validation")
    driver = {"dp-cuda": "/proc/driver/nvidia/version", "dp-rocm": "/sys/module/amdgpu/version"}
    driver_path = driver.get(args.backend)
    return {
        "schema": "alloy-pair-v1", "passed": True, "backend": args.backend,
        "evidence": "cpu-reference" if args.backend == "dp-flex" else "physical-gpu-pair",
        "binary_sha256": binary, "fixture_sha256": fixture,
        "torch_version": json.loads(Path(args.fixture).read_bytes())["torch_version"],
        "source_commit": command("git", "rev-parse", "HEAD", check=True).stdout.strip(),
        "modified_checkout": bool(command("git", "status", "--porcelain", check=True).stdout),
        "rustc": command("rustc", "--version", check=True).stdout.strip(),
        "kernel": platform.release(),
        "driver": (Path(driver_path).read_text().strip()
                   if driver_path and Path(driver_path).is_file() else None),
        "runs": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("dp-flex", "dp-cuda", "dp-rocm"), required=True)
    for name in ("devices", "alloy", "fixture", "release-dir", "pin", "status"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    print(json.dumps(validate(args), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
