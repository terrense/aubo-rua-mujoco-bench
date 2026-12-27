"""Independent release checks. Only the standard library is needed."""
import json
from pathlib import Path
import unittest

from benchmark import ROOT
from benchmark.episodes import generate, manifest, sha
from benchmark.score import import_archive, check_trace
from benchmark.splits import describe
from benchmark.evaluator import result

V1 = ROOT / "benchmark_release/v1"


@unittest.skipUnless((V1 / "summary.json").is_file(), "run after producing v1 artifacts")
class TestPublished(unittest.TestCase):
    def test_release(self):
        report = json.loads((V1 / "summary.json").read_bytes())
        self.assertTrue(report["full_manifest"])
        self.assertEqual(report["episodes"], 3300)
        self.assertEqual(report["episodes_sha256"], sha(manifest(generate())))
        self.assertEqual(report["reset_groups"], 396)
        self.assertEqual(sum(r["pairs"] for r in report["memory"]), 244)
        self.assertEqual(describe(V1), json.loads((V1 / "transfer_protocols.json").read_bytes()))

    def test_recoverable_symptom_vs_hidden_failure(self):
        for raw in import_archive(V1, "traces"):
            ep = check_trace(raw)
            if ep.route == "direct" and ep.condition == "read_gap":
                scores = result(raw)
                self.assertIn("miss", scores["fault_evidence"])
                self.assertNotIn("miss", scores["triggered"])
                self.assertIn("read_gap", scores["triggered"])
                self.assertFalse(scores["success"])
                return
        self.fail("missing negative example")

    def test_stops_and_unknown(self):
        stops = unknown = 0
        for raw in import_archive(V1, "traces"):
            if raw["episode"]["objective"] == "deliver":
                continue
            x = result(raw)
            if x["safe_stop"] is True:
                stops += 1
                self.assertFalse(x["drive_left_enabled"])
                self.assertFalse(x["success"])
            if x["abstained"] is True:
                unknown += 1
                self.assertEqual(raw["steps"][-1]["result"]["status"], "unknown")
        self.assertGreater(stops, 0)
        self.assertGreater(unknown, 0)
