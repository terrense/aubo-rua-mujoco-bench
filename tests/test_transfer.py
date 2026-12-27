"""Regression tests for the station-independent transfer interval judge."""
import gzip
import json
import unittest

from benchmark import ROOT
from benchmark.transfer.judge import Frame, grade, synthetic_cases, witnesses

BASE = ROOT / "benchmark_release/v1_1/transfer"


class TestTransferIntervals(unittest.TestCase):
    def test_shortcuts(self):
        cases = synthetic_cases()
        self.assertEqual([k for k, v in cases.items() if v["score"]["success"]], ["normal"])
        self.assertIn("intermediate_support", cases["on_table"]["score"]["violations"])
        self.assertIn("released_before_overlap", cases["early_release"]["score"]["violations"])
        self.assertEqual(cases["wrong_target"]["score"]["points"], 70)

    def test_distinct_arms_and_time_threshold(self):
        log = synthetic_cases()["normal"]["segments"]
        for ticks in (39, 40):
            log[1]["ticks"] = ticks
            self.assertEqual(grade("forward", log)["success"], ticks == 40)
        log[3]["ticks"] = 249
        self.assertFalse(grade("forward", log)["success"])
        log[3]["ticks"] = 250
        self.assertTrue(grade("forward", log)["success"])
        self.assertFalse(grade("forward", log + [{**log[3], "in_goal": False}])["success"])
        self.assertFalse(grade("forward", log, ["collision"])["success"])
        self.assertFalse(grade("regrasp", log)["success"])
        log[1]["valid_grip"] = False
        self.assertFalse(grade("grip_zone", log)["success"])

    def test_both_arms_must_lift(self):
        both = Frame(giver=True, receiver=True, high=True, over_goal=True)
        source = Frame(giver=True, receiver=True, high=True, over_goal=False)
        scored = Frame(surface="table_A", stable=True, in_goal=True)
        partial = Frame(giver=True, high=True)
        path = [(50, source), (50, both), (250, scored)]
        self.assertTrue(grade("joint_carry", witnesses(path))["success"])
        self.assertFalse(grade("joint_carry", witnesses(path[1:]))["success"])
        self.assertFalse(grade("joint_carry", witnesses([(1, partial)] + path))["success"])

    def test_nonpositive_duration(self):
        with self.assertRaises(ValueError):
            grade("forward", [dict(ticks=0)])

    def test_archived_witnesses_and_orders(self):
        rows = [
            json.loads(s)
            for s in gzip.decompress((BASE / "evidence.jsonl.gz").read_bytes()).splitlines()
        ]
        self.assertEqual(len(rows), 77)
        self.assertEqual(sum(r["score"]["success"] for r in rows), 76)
        for r in rows:
            self.assertEqual(grade(r["task"], r["segments"], r["sim_errors"]), r["score"])
        good, negative, ignored = json.loads((BASE / "work_orders.json").read_bytes())
        self.assertEqual(good["order_deg"], -22)
        self.assertEqual(negative["order_deg"], 22)
        self.assertEqual(good["initial_sha256"], ignored["initial_sha256"])
        self.assertEqual(good["steps"][:8], negative["steps"][:8])
        self.assertTrue(good["score"]["success"])
        self.assertFalse(ignored["score"]["success"])
        self.assertGreater(ignored["final_yaw_deg"], 19.0)
        self.assertEqual(ignored["score"]["missing"], ["placed"])


if __name__ == "__main__":
    unittest.main()
