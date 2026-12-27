"""Physical and counterfactual checks for the isolated moving-stage fixture."""
import json
import unittest

import numpy as np

from benchmark import ROOT
from benchmark.interfaces.moving import run, score


class TestMoving(unittest.TestCase):
    def test_follow_and_stale_coordinates(self):
        folder = ROOT / "benchmark_release/v1_1/interfaces/moving"
        records = json.loads((folder / "summary.json").read_bytes())["records"]
        for key, enabled in [("follow", True), ("frozen", False)]:
            r, data = run(enabled)
            self.assertEqual(r["grade"]["success"], enabled)
            self.assertFalse(r["grade"]["violations"])
            self.assertEqual(r["physics_ticks"], records[key]["physics_ticks"])
            with np.load(folder / (key + ".npz"), allow_pickle=False) as tape:
                archived = tape["measured"]
            self.assertEqual(score(records[key]["evidence"], archived), records[key]["grade"])
            if enabled:
                self.assertGreater(r["grade"]["longest_moving_grip_s"], 0.30)
                self.assertIn("placed", r["grade"]["events"])
                # The four transfer milestones alone are insufficient when measured feed speed is zero.
                data[:, 2] = 0
                invalid = score(r["evidence"], data)
                self.assertTrue(all(invalid["milestones"].values()))
                self.assertFalse(invalid["success"])
            else:
                self.assertTrue(np.all(data[:, 8] == 1))
                self.assertTrue(np.all(data[:, 9] == 0))
                self.assertGreater(data[-1, 3] - data[-1, 6], 0.15)
                self.assertIsNone(r["grade"]["intercept_s"])
