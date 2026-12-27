"""Clock accounting, physical non-completion and the workshop polling boundary."""
import gzip
import json
import unittest

from benchmark import ROOT
from benchmark.latency_study import audit, run, scheduled, summarize

ARCHIVE = ROOT / "benchmark_release/research/sweep"


class DelayCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = audit(ARCHIVE)
        cls.rows = {(r["condition"], r["mode"], r["latency_ms"]): r for r in cls.data["rows"]}

    def test_archive_and_clock(self):
        self.assertEqual(self.data, json.loads((ARCHIVE / "summary.json").read_bytes()))
        for bad in (-2, 2.0, 35):
            with self.assertRaises(ValueError):
                scheduled("every", bad, "station.panel", None)
        with gzip.open(ARCHIVE / "traces.jsonl.gz", "rb") as stream:
            r = json.loads(next(stream))
        r["log"][0]["t_execute_s"] += 0.002
        with self.assertRaisesRegex(ValueError, "incorrect clock"):
            summarize(r)

    def test_single_delay(self):
        early = self.rows["compound", "once", 34]
        late = self.rows["compound", "once", 36]
        self.assertTrue(early["cycle"])
        self.assertEqual(early["stop_x_mm"], 404.88)
        self.assertFalse(late["cycle"])
        self.assertEqual(late["last_drive"], 0)
        self.assertEqual(late["stop_x_mm"], 405.0)
        self.assertEqual(late["limit_s"], late["command_off_s"])

    def test_poll_phase_and_unresolved_actuator(self):
        self.assertFalse(self.rows["compound", "every", 10]["cycle"])
        self.assertTrue(self.rows["compound", "every", 12]["cycle"])
        late = self.rows["compound", "every", 1000]
        self.assertFalse(late["cycle"])
        self.assertEqual(late["last_drive"], 1)
        self.assertLess(abs(late["last_speed_mps"]), 0.004)
        self.assertIn("residual drive", late["violation"])
        for case in ("jam", "compound"):
            fast = self.rows[case, "local", 1000]
            self.assertEqual(fast["last_drive"], 0)
            self.assertTrue(fast["protocol_ok"])

    def test_jam_during_decision(self):
        job = ("jam", "every", 1000)
        report = run(job)
        result = summarize(report)
        self.assertEqual(result, self.rows[job])
        self.assertEqual(result["adapter_faults"], [])
        self.assertIsNotNone(result["jam_s"])
        self.assertIsNone(result["command_off_s"])
        self.assertGreater(result["jam_unresolved_ms"], 0)
        self.assertFalse(result["safe_stop"])


if __name__ == "__main__":
    unittest.main()
