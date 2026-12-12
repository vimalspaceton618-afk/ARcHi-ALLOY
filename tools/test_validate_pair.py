"""Negative controls for the two-device evidence checks. No hardware required."""
import unittest

from validate_pair import check_placement, check_repeat, check_trace


class PairEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.devices = [2, 0]
        self.placement = dict(fabric="flex", devices=self.devices, hardware=[])
        self.preflight = dict(placement=self.placement, gpu=False, world_size=2,
                              device_arithmetic_passed=True, optimizer_device=2,
                              accumulation_steps=1, rows_per_update=2)
        self.trace = dict(passed=True, steps=4, routes_activity_and_clocks_match=True,
                          placement=self.placement, optimizer_device=2,
                          step_sha256=[str(i) * 64 for i in range(4)])

    def test_cpu_cannot_pass_as_gpu(self):
        check_placement(self.preflight, "dp-flex", self.devices, 1)
        for backend in ("dp-cuda", "dp-rocm"):
            with self.assertRaises(RuntimeError):
                check_placement(self.preflight, backend, self.devices, 1)
            for hardware in ([], ["same", "same"], ["", "card"]):
                placement = dict(self.placement, fabric=backend[3:], hardware=hardware)
                fake = dict(self.preflight, gpu=True, placement=placement)
                with self.assertRaises(RuntimeError):
                    check_placement(fake, backend, self.devices, 1)

    def test_invalid_parity_cannot_pass(self):
        for key, value in (("passed", False), ("routes_activity_and_clocks_match", False),
                           ("optimizer_device", 0), ("steps", 3), ("step_sha256", ["f" * 64] * 4)):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                check_trace(dict(self.trace, **{key: value}), self.placement)

    def test_fresh_reversal_must_move_the_optimizer_and_hardware(self):
        original = dict(self.placement, fabric="cuda", hardware=["card2", "card0"])
        expected = dict(original, devices=[0, 2], hardware=["card0", "card2"])
        stale = dict(self.trace, optimizer_device=0, placement=dict(original, devices=[0, 2]))
        with self.assertRaises(RuntimeError):
            check_trace(stale, expected)

    def test_drift_before_an_identical_last_step_is_detected(self):
        first = check_trace(self.trace, self.placement)
        changed = first.copy()
        changed[1] = "a" * 64
        with self.assertRaisesRegex(RuntimeError, "step 2"):
            check_repeat(first, changed)


if __name__ == "__main__":
    unittest.main()
