"""Boundary fixtures for the portable interval judge and frozen MuJoCo scorer."""
from copy import deepcopy
import unittest

import numpy as np

from benchmark.duopilot.judge import grade
from benchmark.stage3 import bench
from benchmark.pairing.shared.intervals import evaluate, vectors
from benchmark.pairing.shared.interval_vectors import selftest


class IntervalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.values = {v["id"]:v for v in vectors()}
        cls.results = selftest()

    def test_portable_vectors(self):
        self.assertEqual(len(self.results),48)
        self.assertEqual(set(self.results),set(self.values))
        for name, r in self.results.items():
            with self.subTest(name=name):
                self.assertIs(r["passed"],self.values[name]["expect_v2"])
                self.assertIs(r["reason"] is None,r["passed"])
                self.assertTrue(all(type(v) is bool for v in r["checks"].values()))

    def test_old_summed_counterexample(self):
        for task in ("A04","H06"):
            raw=self.values[task+"-fragmented"]["data"]["rows"]
            displacement=np.array([r["travel_m"] for r in raw])
            mask=displacement>.010 if task=="A04" else abs(displacement-.05)<.005
            duration=mask.all(axis=1).sum()*.002
            old=dict(contacts=["switch0","switch1","shoe0","shoe1"],grips=[],final={},
                     max_speed=0.,residual=displacement[-1],hold_s=duration,
                     skew_s=abs(np.argmax(mask[:,0])-np.argmax(mask[:,1]))*.002,
                     overlap_s=duration)
            self.assertAlmostEqual(duration,.4)
            self.assertTrue(all(bench.judge(task,old).values()))
            new=self.results[task+"-fragmented"]
            self.assertFalse(new["passed"])
            self.assertEqual(new["longest_valid_run"],100)
            self.assertEqual([(c["start"],c["end"]) for c in new["candidates"]],[(0,100),(200,300)])

    def test_valid_second_attempt(self):
        pos=self.results["A04-retry"]
        self.assertTrue(pos["passed"])
        self.assertFalse(pos["v1"]["passed"])
        self.assertEqual(pos["events"],dict(start=100,touch=100,qualified=275,end=275,reset=276))
        for case in ("stale-skew","stitch"):
            neg=self.results["A04-"+case]
            self.assertTrue(neg["v1"]["passed"])
            self.assertFalse(neg["passed"])
            self.assertEqual(neg["candidates"][-1]["rejected_by"],["skew"])

    def test_tick_boundaries_and_pulses(self):
        ok=self.results["A04-skew-20"]
        edge=ok["candidates"][0]
        self.assertEqual((edge["start"],edge["end"],edge["skew_margin_ticks"],edge["margin_ticks"]),
                         (20,195,0,0))
        self.assertEqual(self.results["H06-hold-170"]["events"]["qualified"],170)
        x=self.results["D03-exposure"]
        self.assertEqual((x["valid_total_ticks"],x["longest_valid_run"]),(250,125))
        for name in ("speed_m_s","supported","drive_enabled","x_m"):
            self.assertEqual(self.results["D03-pulse-"+name]["longest_valid_run"],129)

    def test_reject_missing_or_malformed(self):
        for k in ("A04-duplicate","H06-missing","A04-scalar-only"):
            self.assertEqual(self.results[k]["reason"],"insufficient_evidence")
        for case,key,value in (("A04-hold-175","travel_m",[.012,np.nan]),
                               ("H06-hold-170","contacts",[True,"false"]),
                               ("D03-250","supported",None),
                               ("B01-ordered","signal",[0,0,0,0,5,0,0,0,0,0])):
            data=deepcopy(self.values[case]["data"])
            data["rows"][0][key]=value
            self.assertEqual(evaluate(case[:3],data)["reason"],"insufficient_evidence")

    def test_b01_frozen_parity(self):
        for name,f in self.values.items():
            if f["task"]!="B01":
                continue
            with self.subTest(case=name):
                expected=grade("direct",[r["signal"] for r in f["data"]["rows"]])
                new=self.results[name]
                self.assertEqual(expected["passed"],new["passed"])
                self.assertEqual({k:round(v/.002) for k,v in expected["events"].items()},new["events"])
        self.assertEqual(self.results["B01-ordered"]["events"],
                         dict(giver=51,cohold=91,receiver=141,placed=391))
        self.assertEqual(self.results["B01-fragmented"]["longest_valid_run"],20)


if __name__=="__main__":
    unittest.main()
