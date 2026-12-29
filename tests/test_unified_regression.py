"""Regression on known A01 calibration failures, never a blind split."""
from pathlib import Path
import tempfile
import unittest

from benchmark.adapters.mujoco import Native
from benchmark.adapters.mujoco.oracle import plan
from benchmark.verifiers.a01 import grade


class Calibration(unittest.TestCase):
    def test_off_center_tilt_and_clearance(self):
        for seed in (1013, 1016, 1022, 1034):
            key = ("A01", (seed-1000)//10, seed)
            with self.subTest(seed=seed), tempfile.TemporaryDirectory() as tmp:
                tape = plan(*key)
                native = Native(*key, Path(tmp))
                try:
                    raw = native.replay(tape)
                    self.assertTrue(native.stop())
                finally:
                    native.close()
                result = grade(*key, tape, raw)
                self.assertEqual(result["metrics"]["drive_steps"], 2926)
                self.assertFalse(result["metrics"]["first_collision_ticks"])
                self.assertTrue(result["passed"], result["first_failure"])
