"""Confirm that identical goal occupancy cannot hide the wrong order."""
import json
import unittest

from benchmark import ROOT
from benchmark.interfaces.batch import ORDER, build, verify


class TestBatch(unittest.TestCase):
    def test_physics_and_two_counterexamples(self):
        model = build()
        self.assertEqual((model.nu, model.nq, model.neq), (12, 12 + 3 * 7, 0))
        data = json.loads((ROOT / "benchmark_release/v1_1/interfaces/batch/summary.json").read_bytes())
        verify(data)
        samples = data["records"]
        nominal = samples["correct"]
        out_of_order = samples["wrong_order"]
        wrong_lane = samples["wrong_lanes"]
        self.assertEqual(nominal["actual_lane"], out_of_order["actual_lane"])
        self.assertTrue(all(x["success"] for x in out_of_order["objects"].values()))
        self.assertFalse(out_of_order["order_ok"])
        self.assertEqual(wrong_lane["observed_order"], list(ORDER))
        self.assertTrue(wrong_lane["serial_ok"])
        self.assertEqual(wrong_lane["actual_lane"], dict(red="red", cyan="yellow", yellow="cyan"))
        self.assertTrue(all(x["physics_ticks"] == 25115 for x in samples.values()))
        nominal["evidence"]["cyan"][0]["ticks"] -= 1
        with self.assertRaises(ValueError):
            verify(data)
