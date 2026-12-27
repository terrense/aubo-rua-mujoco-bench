"""Cross-seed checks of the industrial cells, including physically wrong rollouts."""

import json
import unittest
from xml.etree import ElementTree as ET

from benchmark.factory.line import TASKS, make

SEEDS = (11, 19, 31, 47, 61, 83, 97, 113, 127, 139)


def unsafe(env):
    other_lane = "north" if env.observe().get("lane") == "south" else "south"
    return {
        "L01": ([other_lane, "feed"], "wrong_lane_or_splitter"),
        "L02": (["rush"], "intersection_conflict"),
        "L03": (["settle", "wrong_bin"], "misclassified"),
        "L04": (["deck1"], "lift_without_truck"),
        "L05": (["tip"], "tilt_outside_station"),
        "L06": (["wait", "out_open", "in_open"], "double_release"),
        "L07": (["cross"], "vehicle_impact"),
        "L08": (["lower"], "hook_on_wrong_side"),
        "L09": (["press_a"], "unbacked_stroke"),
        "L10": (["sprint"], "excess_sway"),
    }


class LineTests(unittest.TestCase):
    def test_expert_with_live_clock(self):
        self.assertEqual(len(TASKS), 10)
        for task in TASKS:
            layouts = set()
            for seed in SEEDS:
                with self.subTest(task=task, seed=seed):
                    env = make(task, seed)
                    layouts.add(ET.tostring(env.root))
                    self.assertFalse(env.grade()["passed"])
                    self.assertEqual(env.step("bogus", env.tick)["status"], "rejected")
                    self.assertEqual(env.d.time, 0)
                    for _ in range(32):
                        obs = json.loads(json.dumps(env.observe(), allow_nan=False))
                        name = env.expert(obs)
                        # Test a stale observation while physics continues for 200 ms.
                        for _ in range(100):
                            env.tick()
                        if name == "finish":
                            break
                        self.assertIn(name, env.skills)
                        receipt = env.step(name, env.tick)
                        json.dumps(receipt, allow_nan=False)
                        self.assertEqual(receipt["status"], "completed")
                    else:
                        self.fail("No finish")
                    result = env.grade()
                    json.dumps(result, allow_nan=False)
                    self.assertTrue(result["passed"], result)
                    self.assertGreaterEqual(len(result["events"]), 2)
                    self.assertFalse(result["violations"])
                    self.assertLess(env.d.time, 40)
            self.assertEqual(len(layouts), len(SEEDS), task)

    def test_adverse_trajectories(self):
        for task in TASKS:
            for seed in SEEDS:
                with self.subTest(task=task, seed=seed):
                    env = make(task, seed)
                    steps, expected = unsafe(env)[task]
                    for name in steps:
                        if name == "wrong_bin":
                            name = "reject" if env.observe()["grams"] <= 400 else "accept"
                        env.step(name, env.tick)
                    result = env.grade()
                    self.assertFalse(result["passed"])
                    self.assertIn(expected, result["violations"])
                    self.assertEqual(env.step(steps[0], env.tick)["status"], "rejected")

    def test_no_physics_no_success(self):
        for task in TASKS:
            env = make(task, 11)
            for name in env.skills:
                env.step(name, lambda: None)
            self.assertFalse(env.grade()["passed"], task)
            self.assertEqual(env.grade()["events"], {})


if __name__ == "__main__":
    unittest.main()
