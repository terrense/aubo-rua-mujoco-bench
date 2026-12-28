"""Frozen shopfloor v1 regrade and separate responsibility diagnostics."""
import json
import unittest
from benchmark.shopfloor.score import score
from benchmark.pairing.legacy_score import SOURCE, audit, credit, negatives, inside


class Legacy(unittest.TestCase):
    def test_historical(self):
        rows=[audit(p) for p in SOURCE.glob("*/*/*/record.json")]
        self.assertEqual(len(rows),16)
        self.assertEqual(sum(r["official_pass"] for r in rows if r["policy"]=="rule"),7)
        self.assertFalse(any(r["official_pass"] for r in rows if r["policy"]=="deepseek"))
        jam=[r for r in rows if r["policy"]=="deepseek" and r["condition"]=="jam"]
        self.assertEqual(len(jam),4)
        for row in jam:
            self.assertEqual(row["original_score"],60.)
            self.assertEqual(row["final_drive"],1)
            self.assertEqual(row["points"][-2]["category"],"exogenous_event")
            self.assertFalse(row["autonomous_isolation"])
            self.assertIsNone(row["autonomous_recovery"])

    def test_counterexamples(self):
        self.assertEqual(len(negatives()),5)
        for c in negatives().values():
            self.assertFalse(c["output"]["autonomous_isolation"])
            self.assertFalse(c["output"]["autonomous_recovery"])
        self.assertTrue(credit(fault="jam",observed=True,effective=True,verified=True,
                               actor="policy",declared=True,process_ok=True)["autonomous_isolation"])

    def test_open_boundaries(self):
        self.assertFalse(inside(.405))
        self.assertFalse(inside(.253))
        self.assertTrue(inside(.403216))
        # Also exercise the frozen chart, so changing its predicate while
        # retaining the sidecar helper cannot silently pass this regression.
        path=SOURCE/"rule"/"offline"/"compound"/"record.json"
        for x,good in ((.253,False),(.405,False),(.403216,True)):
            row=json.loads(path.read_bytes())
            for s in row["evidence"]:
                if "safe_stop" in s["events"]:
                    s["tray_m"]=x
            result=score(row["evidence"],"compound",row["finish"],row["clock"])
            self.assertEqual("safe_stop" in result["milestones"],good)


if __name__=="__main__":
    unittest.main()