"""Verify the workshop bridge, free-part geometry, timing protocol and offline public cues."""
import unittest

from benchmark.shopfloor.geometry import asset, make_model, NAMES
from benchmark.shopfloor.replay import cue
from benchmark.shopfloor.run import Adapter, RATES, Clock, judge, sample
from benchmark.shopfloor.report import audit
from benchmark import ROOT


class WorkshopChecks(unittest.TestCase):
    def test_assets(self):
        self.assertEqual(set(NAMES), {"018", "020", "079", "038", "001"})
        widths = set()
        for name in NAMES:
            m = make_model(name)
            self.assertEqual(m.neq, 0)
            self.assertEqual(m.nq, 31)
            self.assertEqual(m.nu, 20)
            widths.add(round(float(asset(name)["extents"][0]), 4))
        self.assertEqual(len(widths), 5)

    def test_public_reset(self):
        env = Adapter("018", 11, "jam")
        other = Adapter("018", 11, "compound")
        self.assertEqual(env.public(), other.public())
        self.assertEqual(env.task, other.task)
        self.assertEqual(env.caps, other.caps)
        self.assertEqual(sample(env.sim, env), sample(other.sim, other))
        self.assertEqual(env.public()["agv"], "at_gate")
        self.assertNotIn("condition", env.public())
        self.assertEqual(len(env.caps), 23)
        with self.assertRaises(ValueError):
            env.apply("i5h.pick")

    def test_rates_and_offline(self):
        self.assertEqual(RATES, dict(offline=0, low=.125, medium=.25, realtime=1))
        e = Adapter("018", 11, "clean")
        t = Clock(e.sim, "offline")
        t.start()
        self.assertEqual(t.dispatch(None, lambda x: x, 12), 12)
        self.assertEqual(t.report()["sim_s"], 0)
        self.assertFalse(judge([sample(e.sim, e)], "clean", {"claimed": True}, t.report())["counted_pass"])

    def test_public_branch_selection(self):
        trace = dict(steps=[dict(result=dict(skill="watch", signal=False)),
                            dict(result=dict(skill="query_camera", in_zone=True)), {}])
        self.assertEqual(cue(trace, "early"), 1)
        self.assertEqual(cue(trace, "optical"), 2)
        trace["steps"][0]["result"]["signal"] = True
        self.assertIsNone(cue(trace, "early"))

    def test_published_judgements(self):
        root = ROOT / "benchmark_release" / "shopfloor" / "runs"
        if not root.exists():
            self.skipTest("unpack the evidence archive to check recorded decisions")
        for path in root.rglob("record.json"):
            audit(path.parent)
