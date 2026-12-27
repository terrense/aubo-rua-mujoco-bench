"""用手工构造的技能回执做策略单元测试，不生成或报告仿真结果。"""
import unittest

if __package__:
    from .rua import Expert, GIVER, RECEIVER, SYSTEM
else:
    from rua import Expert, GIVER, RECEIVER, SYSTEM


def ok(**fields):
    return {"status": "completed", **fields}


def run_mock(route, miss_arms=(), double_miss=False, delivery=True):
    """闭环仅用于测试。故障配置留在本函数中，不传给 Expert。"""
    policy = Expert(route, "test-item")
    actions = []
    result = None
    for _ in range(25):
        act = policy.decide({"last_result": result})
        actions.append(act)
        skill, arm = act["skill"], act["arm"]
        if skill == "finish":
            return actions
        result = ok(skill=skill, arm=arm)
        if skill == "verify_grasp":
            result["held"] = not (arm in miss_arms and (double_miss or act["args"]["retry"] == 0))
        if skill == "verify_delivery":
            result["success"] = delivery
    raise AssertionError("expert exceeded the test budget")


def pairs(actions):
    return [(a["skill"], a["arm"]) for a in actions]


class ExpertTests(unittest.TestCase):
    def test_normal_paths(self):
        for route in ("direct", "relay"):
            with self.subTest(route=route):
                actions = run_mock(route)
                plan = [("observe", GIVER), ("pick", GIVER), ("verify_grasp", GIVER),
                        ("present" if route == "direct" else "stage", GIVER),
                        ("observe", RECEIVER), ("pick", RECEIVER), ("verify_grasp", RECEIVER)]
                if route == "direct":
                    plan.append(("release", GIVER))
                plan.extend([("deliver", RECEIVER), ("verify_delivery", SYSTEM), ("finish", SYSTEM)])
                self.assertEqual(pairs(actions), plan)
                self.assertIs(actions[-1]["args"]["success"], True)
                for a in actions:
                    self.assertEqual(a["args"]["object_id"], "test-item")
                    self.assertEqual(a["args"]["route"], route)
                    self.assertEqual(a["args"]["retry"], 0)
                    self.assertTrue(a["reason"])

    def test_reobserve_after_confirmed_miss_only(self):
        for route in ("direct", "relay"):
            for missing in ((GIVER,), (RECEIVER,), (GIVER, RECEIVER)):
                with self.subTest(route=route, missing=missing):
                    actions = run_mock(route, missing)
                    plan = pairs(actions)
                    self.assertTrue(actions[-1]["args"]["success"])
                    for arm in (GIVER, RECEIVER):
                        self.assertEqual(plan.count(("retreat", arm)), int(arm in missing))
                        if arm in missing:
                            j = plan.index(("retreat", arm))
                            self.assertEqual(plan[j-1:j+4], [(s, arm) for s in
                                ("verify_grasp", "retreat", "observe", "pick", "verify_grasp")])
                            self.assertEqual([a["args"]["retry"] for a in actions[j-1:j+4]],
                                             [0, 1, 1, 1, 1])
                    if route == "direct":
                        j = plan.index(("release", GIVER))
                        self.assertEqual(plan[j-1], ("verify_grasp", RECEIVER))
                        self.assertEqual(plan.count(("release", GIVER)), 1)

    def test_no_release_before_receiver_confirmation(self):
        for route in ("direct", "relay"):
            for arm in (GIVER, RECEIVER):
                actions = run_mock(route, [arm], double_miss=True)
                plan = pairs(actions)
                self.assertEqual(plan.count(("pick", arm)), 2)
                self.assertNotIn(("release", GIVER), plan)
                self.assertNotIn(("deliver", RECEIVER), plan)
                self.assertIs(actions[-1]["args"]["success"], False)

    def test_no_success_from_completed_delivery_command(self):
        for result in (False, None):
            actions = run_mock("direct", delivery=result)
            self.assertIs(actions[-1]["args"]["success"], result)
            self.assertEqual(actions[-1]["args"]["outcome"], "unknown" if result is None else "failure")

    def test_unconfirmed_or_stale_grasp_check_never_retries(self):
        for r in (None, ok(), {"status": "unknown"}, ok(held="true"),
                  ok(held=True, arm=RECEIVER), ok(held=True, skill="observe")):
            with self.subTest(reply=r):
                expert = Expert("direct", "test-item")
                for last in (None, ok(), ok()):
                    action = expert.decide(dict(last_result=last))
                self.assertEqual(action["skill"], "verify_grasp")
                stop = expert.decide(dict(last_result=r))
                self.assertEqual(stop["skill"], "finish")
                self.assertEqual(stop["args"]["outcome"], "unknown")
                self.assertIsNone(stop["args"]["success"])
                self.assertEqual(expert.decide(dict(last_result=ok(held=True))), stop)

    def test_failed_motion_does_not_assume_empty_gripper(self):
        expert = Expert("direct", "test-item")
        expert.decide({"last_result": None})
        expert.decide({"last_result": ok()})
        stop = expert.decide({"last_result": {"status": "failed"}})
        self.assertEqual(stop["skill"], "finish")
        self.assertEqual(stop["args"]["outcome"], "failure")

    def test_bad_route(self):
        with self.assertRaises(ValueError):
            Expert("bad", "test-item")


if __name__ == "__main__":
    unittest.main()
