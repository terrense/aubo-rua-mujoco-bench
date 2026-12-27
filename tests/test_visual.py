"""Offscreen checks. Requires a working MuJoCo OpenGL backend."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from benchmark import ROOT
from benchmark.visual import VisionCell, export_motion

FIELDS = {"time_s", "rgb", "depth_m", "qpos", "qvel"}


class TestVisionProbe(unittest.TestCase):
    def check_frame(self, observation):
        self.assertEqual(set(observation), FIELDS)
        self.assertEqual(observation["qpos"].shape, (16,))
        self.assertEqual(observation["qvel"].shape, (16,))
        self.assertEqual(observation["rgb"].shape, (72, 128, 3))
        self.assertEqual(observation["rgb"].dtype, np.uint8)
        self.assertGreater(np.ptp(observation["rgb"]), 0)
        self.assertEqual(observation["depth_m"].shape, (72, 128))
        self.assertTrue(np.isfinite(observation["depth_m"]).all())
        self.assertTrue((observation["depth_m"] > 0).all())

    def test_servo_and_validation(self):
        for scene, route in (("bench", "direct"), ("conveyor", "conveyor")):
            with self.subTest(scene=scene):
                with VisionCell(scene, route, "018", width=128, height=72) as cell:
                    first = cell.observe()
                    self.check_frame(first)
                    with self.assertRaises(ValueError):
                        cell.step(np.zeros(17))
                    with self.assertRaises(ValueError):
                        cell.step(np.full(16, np.nan))
                    cmd = first["qpos"].copy()
                    cmd[0] += 0.005
                    second = cell.step(cmd)
                    self.assertAlmostEqual(second["time_s"] - first["time_s"], 0.02)
                    self.assertFalse(np.array_equal(first["qpos"], second["qpos"]))
                    self.check_frame(second)

    def test_recorded_measurements_do_not_expose_payload(self):
        source = ROOT / "llm/deepseek/conveyor__compound/motion.npz"
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "camera"
            n = export_motion(
                source,
                out,
                scene="conveyor",
                route="conveyor",
                item="018",
                start=4,
                stride=3,
                frames=2,
                width=128,
                height=72,
            )
            self.assertEqual(n, 2)
            self.assertEqual(json.loads((out / "manifest.json").read_text())["source_frames"], [4, 7])
            with np.load(source) as original, np.load(out / "controls.npz") as ctrl:
                self.assertEqual(ctrl["sampled_ctrl"].shape, (2, 16))
                for i in (4, 7):
                    with np.load(out / "observations" / f"{i:06d}.npz") as frame:
                        self.check_frame(frame)
                        self.assertEqual(float(frame["time_s"]), original["time"][i])
                        np.testing.assert_array_equal(frame["qpos"], original["qpos"][i, :16])


if __name__ == "__main__":
    unittest.main()
