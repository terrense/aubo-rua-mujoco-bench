import unittest
from paired_isaac.plans import matrix, manifest
from paired_isaac.remaining import missing


class RemainingTests(unittest.TestCase):
    def test_disjoint_and_failed_runs(self):
        plans = matrix("recovery")
        spec = manifest(plans[0])
        row = dict(spec, task=spec["code"], status="infra_invalid",
                   clock={"rho": spec["rho"], "delay_ms": 0.0},
                   budget={"rounds": spec["budget"], "ticks": spec["deadline"]},
                   configuration=spec, permissions={"profile": spec["profile"]})
        self.assertEqual(missing("recovery", [row]), plans[1:])
        self.assertEqual(missing("recovery", [dict(row, status="unrun")]), plans)
        self.assertEqual(len(missing("timing", [row])), 719)
        with self.assertRaises(ValueError):
            missing("recovery", [row, row])
        with self.assertRaises(ValueError):
            missing("recovery", [dict(row, permissions={"profile": "loading-poll-125-v1"})])
        with self.assertRaises(ValueError):
            missing("recovery", [dict(row, configuration=dict(spec, gentle=False))])
