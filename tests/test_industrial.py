"""Pure log rejection tests plus a fresh 500 Hz integration with no GUI or services."""
import json
import unittest

import numpy as np

from benchmark import ROOT
from benchmark.industrial.__main__ import audit
from benchmark.industrial.press import Cell
from benchmark.industrial.judge import grade

ARCHIVE = ROOT / "benchmark_release" / "research" / "industrial"


class InsertionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(ARCHIVE / "guarded_+06.npz", allow_pickle=False) as record:
            cls.positive = record["report"]

    def test_paired_log_grades(self):
        self.assertEqual(audit(ARCHIVE), {"guarded": 5, "blind": 1, "retry": 1})
        rows = json.loads((ARCHIVE / "summary.json").read_bytes())["trials"]
        for r in rows:
            self.assertEqual(r["score"]["success"], r["shift_mm"] == 0 or r["mode"] == "guarded")
            if r["shift_mm"]:
                self.assertEqual("overload" in r["score"]["errors"], r["mode"] == "blind")

    def test_measured_motion_not_script_names(self):
        reference = grade(self.positive)
        self.assertTrue(reference["success"])
        # Erase the co-hold, prevent clearing the obstruction, or delete final seat load.
        for j, mask, value in [
            (1, self.positive[:, 2] == 1, 0),
            (9, (self.positive[:, 0] > 11.454) & (self.positive[:, 0] < 14.0), 0),
            (14, self.positive[:, 0] > 15.32, 0),
            (7, self.positive[:, 0] > 15.32, 0.002),
            (14, self.positive[:, 0] > 15.32, 11),
            (5, self.positive[:, 0] > 15.32, 1),
        ]:
            data = self.positive.copy()
            data[mask, j] = value
            self.assertFalse(grade(data)["success"], j)
        self.assertFalse(grade(self.positive[:6000])["success"])

    def test_missing_channel_or_clock(self):
        with self.assertRaises(ValueError):
            grade(self.positive[1:])
        with self.assertRaises(ValueError):
            grade(self.positive[:, :18])
        a = self.positive.copy()
        a[42, 13] = np.nan
        with self.assertRaises(ValueError):
            grade(a)

    def test_feedback_rerun(self):
        c = Cell(6)
        measured = c.run("guarded")
        self.assertEqual(c.m.neq, 0)
        self.assertEqual([e["name"] for e in c.steps[-3:]], ["load_trip", "register", "release"])
        self.assertEqual(c.steps[-2]["fiducial_y_mm"], 6)
        self.assertTrue(grade(measured)["success"])
        np.testing.assert_allclose(measured, self.positive, rtol=1e-6, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
