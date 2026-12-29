import json
import unittest

from benchmark.runner.lock import load

load()
from agent_harness.contracts import ExecutionReceipt, ExecutionStatus, ObservationSnapshot
from benchmark.runner.baseline import run_macro


class MacroTest(unittest.TestCase):
    def call(self, answer, status="completed"):
        first = ObservationSnapshot("snap01", .2, "link_arm_base", 1, payload={"private": "SECRET"})
        second = ObservationSnapshot("snap02", .4, "link_arm_base", 2)
        rect = dict(center_m=[1., 2., 3.], size_m=[.1, .04], yaw_rad=0., seed=42)
        estimate = dict(part=rect, zone=rect, task_id="SECRET",
                        motion_checks=dict(joint_range=True, drive_rate=True, steps=2926))
        def transport(prompt, **kwargs):
            data = json.loads(prompt)
            self.assertEqual(data["capabilities"], ["pick_place"])
            self.assertEqual(set(data["view"]), {"part", "zone", "motion_checks"})
            for hidden in ("seed", "SECRET", "task_id", "snap01"):
                self.assertNotIn(hidden, prompt)
            return answer
        def execute(req):
            self.assertEqual(req.capability, "arm.pick_place")
            self.assertEqual(req.arguments, {})
            return ExecutionReceipt(req.episode_id, req.command_id, ExecutionStatus(status),
                                    resource_key=req.resource_key, call_ok=status=="completed")
        stats = run_macro(first, estimate, transport, execute, lambda: second)
        json.dumps(stats, allow_nan=False)
        self.assertEqual(stats["model_calls"], 1)
        self.assertIsNone(stats["error"])
        return stats

    def test_missing_preflight(self):
        first = ObservationSnapshot("snap01", .2, "link_arm_base", 1)
        with self.assertRaisesRegex(ValueError, "preflight"):
            run_macro(first, {}, self.fail, self.fail, self.fail)

    def test_refusal(self):
        for a in ({"finish":True}, {}, {"capability":"pick_place","arguments":{"x":0}},
                  {"capability":"pick_place","arguments":None}, {"capability":"reset","arguments":{}}):
            self.assertEqual(self.call(a)["dispatch_calls"], 0)

    def test_completed(self):
        stats = self.call({"capability":"pick_place","arguments":{}})
        self.assertEqual(stats["dispatch_calls"], 1)
        self.assertEqual(stats["finish"], "expired")
        self.assertTrue(stats["fresh_after"])

    def test_unknown(self):
        stats = self.call({"capability":"pick_place","arguments":{}}, "unknown")
        self.assertEqual(stats["dispatch_calls"], 1)
        self.assertEqual(stats["failure"], "unknown_outcome")
        self.assertIsNone(stats["finish"])
