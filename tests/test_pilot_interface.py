"""New interface regression tests. No hosted API calls and no archived traces required."""
import copy
import json
import unittest
from benchmark.pairing import pilot_api as api, pilot_run as runner
from benchmark.pairing.sensor_device import SCHEMA
from benchmark.pairing.sensor_wire import canonical
from benchmark.pairing.shared import public


def fake(mode="rule", variant="normal", i=0):
    return dict(
        **public.interface(dict(task="D01", variant=variant), mode),
        obs_seq=i,
        remaining=48 - i,
        sample_tick=5 * i,
        delivery_tick=5 * i,
        sensors={k: False if v == "bool" else 0 for k, v in SCHEMA.items()}
    )


class TestPublicStation(unittest.TestCase):
    def test_same_pre_observation_across_conditions(self):
        for mode in api.ACCESS:
            inputs = []
            for v in runner.VARIANTS:
                f = api.frame(fake(mode, v), mode)
                m = next(api.base.requests_for(f, [], False))
                inputs.append(canonical(api.payload(mode, m)))
            self.assertEqual(len(set(inputs)), 1)

    def test_fixed_permissions_no_action_mask(self):
        for mode in api.ACCESS:
            a = api.frame(fake(mode), mode)
            expected = sorted(a["tools"])
            self.assertEqual(expected, a["tools"])
            self.assertEqual(("arm_monitor" in expected), mode == "delegated")
            inputs = api.instructions(mode, "decision")
            for skill in expected:
                self.assertIn(skill + "　", inputs)
            for key in SCHEMA:
                self.assertIn(key, inputs)
            changed = fake(mode, i=15)
            changed["sensors"].update(stall_lamp=True, travel_mm=151, drive_relay=True)
            b = api.frame(changed, mode)
            self.assertEqual((a["tools"], a["goal"]), (b["tools"], b["goal"]))

    def test_no_private_labels_or_procedural_goal_in_model(self):
        f = api.frame(fake(), "rule")
        body = api.payload("rule", next(api.base.requests_for(f, [], False)))
        for s in (
            "variant",
            "correct_action",
            "next_skill",
            "actuator_result",
            "verified_tick",
            "seed",
            "success_label",
            "stages",
            "authority",
            "case_id",
            "press_attempt",
            "episode_id",
            "手动重试",
            "下一步请",
            "按空",
            "重新按",
            "先调车",
            fake()["goal"],
        ):
            self.assertNotIn(s, canonical(body))
        self.assertEqual(f["goal"], api.GOAL)

    def test_reject_hidden_or_forged_message(self):
        for k in ("variant", "seed", "stages", "score", "failure_type", "receipt", "raw"):
            x = fake()
            x[k] = "no"
            with self.assertRaises(ValueError):
                api.frame(x, "rule")
        x = fake()
        x["goal"] += " extra"
        with self.assertRaises(ValueError):
            api.frame(x, "rule")
        x = fake()
        x["sensors"]["accepted"] = True
        with self.assertRaises(ValueError):
            api.frame(x, "rule")

    def test_deltas_are_measured_only(self):
        x = api.frame(fake(), "rule")
        b = api.frame(fake(i=1), "rule")
        b["sensors"]["dock_switch"] = True
        h = [dict(skill="dispatch", args={}, before=x["sensors"], after=b["sensors"])]
        m = next(api.base.requests_for(b, h, False))
        view = json.loads(api.payload("rule", m)["messages"][1]["content"])
        self.assertEqual(
            view["changes"],
            [dict(action=dict(skill="dispatch", args={}), channels={"dock_switch": [False, True]})],
        )
        b["sensors"]["dock_switch"] = False
        self.assertTrue(view["view"]["obs"]["sensors"]["dock_switch"])

    def test_fresh_handoff_no_prefix(self):
        f = api.frame(fake(i=3), "rule")
        f["sensors"]["tray_pad"] = True
        p = api.payload("rule", next(api.base.requests_for(f, [], False)))
        data = json.loads(p["messages"][1]["content"])
        self.assertEqual(data["view"]["actions"], [])
        self.assertEqual(data["view"]["prior_frames"], [])
        self.assertEqual(data["changes"], [])
        self.assertNotIn("forecast", data)

    def test_matrix_rejects_unexposed_protected_or_staged(self):
        rows = [
            dict(
                mode="rule",
                variant=v,
                start=0,
                valid=True,
                authority_valid=True,
                passed=True,
                compliant=True,
                autonomous=True,
                exposed=True,
                protection=False,
                clock=runner.PILOT_RATE,
                stop_actor="agent",
            )
            for v in runner.VARIANTS
        ]
        self.assertTrue(runner.passed_pilot(rows))
        for field, value in (
            ("exposed", False),
            ("autonomous", False),
            ("compliant", False),
            ("protection", True),
            ("mode", "delegated"),
            ("start", 3),
            ("stop_actor", "default"),
        ):
            tampered = copy.deepcopy(rows)
            tampered[2][field] = value
            self.assertFalse(runner.passed_pilot(tampered))
        self.assertFalse(runner.passed_pilot(rows[:-1]))

    def test_private_code_excluded_from_guest(self):
        keys = api.base.pack("hosted")["code"]
        self.assertFalse(any(k.startswith("pilot_") or "reference" in k or "judge" in k for k in keys))
        self.assertIn("sensor_world.py", keys)


if __name__ == "__main__":
    unittest.main()
