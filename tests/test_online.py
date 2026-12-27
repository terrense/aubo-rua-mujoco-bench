"""Verify online archives and intervention evidence without sending any requests."""
import json
from pathlib import Path
import unittest
from benchmark import ROOT
from benchmark.online.report import compile_report, load
from benchmark.workshop.judge import grade


OUT = ROOT / "benchmark_release/research/online"


class OnlineArchive(unittest.TestCase):
    def test_public_sequence_and_score(self):
        summary, viewer = compile_report(OUT)
        self.assertEqual(summary, load(OUT / "summary.json"))
        self.assertEqual(viewer, (OUT / "index.html").read_text(encoding="utf8"))
        self.assertEqual(summary["requests"], 128)
        self.assertEqual(summary["actions"], 202)
        self.assertEqual(len(summary["episodes"]), 8)

    def test_live_time_and_threshold(self):
        live = load(OUT / "deepseek/realtime/compound/record.json")
        step = live["steps"][14]
        self.assertEqual(step["choice"]["capability"], "station.query_camera")
        self.assertGreater(step["arrival"]["tray_m"] - step["before"]["tray_m"], 0.05)
        self.assertFalse(live["score"]["safe_stop"])
        self.assertNotIn("stop_miss", live["reached_faults"])
        self.assertTrue(live["final"]["drive"])
        for policy in ["rule", "deepseek"]:
            for case in ["compound", "jam"]:
                report = load(OUT / policy / "realtime" / case / "record.json")
                self.assertAlmostEqual(report["clock"]["wall_s"], report["clock"]["sim_s"], delta=0.25)
                self.assertTrue(report["clock"]["infra_valid"])
                for a, b in zip(report["clock"]["monitor"], report["clock"]["monitor"][1:]):
                    self.assertAlmostEqual(b[0] - a[0], 0.05)
                    self.assertGreater(b[1], a[1])

    def test_branches(self):
        branches = load(OUT / "branches.json")
        self.assertEqual(len(branches), 7)
        for b in branches:
            trace = load(OUT / "deepseek" / b["mode"] / b["case"] / "record.json")
            for j, step in enumerate(b["steps"][: b["prefix"]]):
                old = trace["steps"][j]
                self.assertEqual(step["arrival"], old["arrival"])
                self.assertEqual(step["action"], old["choice"]["capability"])
            n = b["prefix"]
            self.assertEqual(b["steps"][n]["before"], trace["steps"][n]["before"])
            self.assertEqual(b["passed"], not (b["mode"] == "realtime" and n == 15))
            samples = [t["before"] for t in b["steps"][1:]] + [b["final"]]
            self.assertEqual(grade(samples), b["score"])


if __name__ == "__main__":
    unittest.main()
