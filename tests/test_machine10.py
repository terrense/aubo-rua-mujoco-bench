"""Physics regression checks for the servo cells. No network or renderer required."""
import json
import unittest

from benchmark.factory.machine import TASKS, make

SEEDS = (11, 19, 31, 47, 61, 83, 97, 113, 127, 139)
NEGATIVE = {
    "M01": ["probe_in"],
    "M02": ["pull"],
    "M03": ["turn_cw"],
    "M04": ["over"],
    "M05": ["preload", "limit_test", "unload"],
    "M06": ["peak", "rising"],
    "M07": ["west_in", "lift"],
    "M08": ["deep"],
    "M09": ["in_open", "out_open"],
    "M10": ["left_only"],
}

VIOLATION = {
    "M01": "probe_hit_guard",
    "M02": "mechanical_interference",
    "M03": "turned_above_flange",
    "M04": "crush",
    "M05": "excess_stroke",
    "M06": "rotation_reversed",
    "M07": "support_before_lift",
    "M08": "blade_overload",
    "M09": "airlock_breach",
    "M10": "tilt",
}


def signature(e):
    # Exclude the task name and RNG seed. Inspect actual MJCF properties and encoders.
    return tuple(
        x.tobytes()
        for x in (
            e.m.geom_size,
            e.m.geom_pos,
            e.m.body_pos,
            e.m.body_mass,
            e.m.jnt_stiffness,
            e.d.qpos,
            e.d.ctrl,
        )
    )


class MachineTest(unittest.TestCase):
    def test_physical_variants_and_completion(self):
        self.assertSetEqual(set(TASKS), set(NEGATIVE))
        for code in TASKS:
            seen = set()
            for seed in SEEDS:
                with self.subTest(station=code, seed=seed):
                    e = make(code, seed)
                    key = signature(e)
                    self.assertTrue(key not in seen, 'Duplicate physical variant')
                    seen.add(key)
                    self.assertFalse(e.grade()["passed"])
                    self.assertGreaterEqual(len(e.skills), 4)
                    self.assertEqual(e.m.opt.timestep, 0.002)
                    for _ in range(32):
                        obs = json.loads(json.dumps(e.observe(), allow_nan=False))
                        self.assertFalse(
                            set(obs) & {"events", "required", "violations", "passed", "seed"}
                        )
                        action = e.expert(obs)
                        if action == "finish":
                            break
                        self.assertIn(action, e.skills)
                        self.assertEqual(e.step(action, e.tick)["status"], "completed")
                    else:
                        self.fail("Exceeded decision limit")
                    g = e.grade()
                    self.assertTrue(g["passed"], g)
                    self.assertEqual(list(g["events"]), g["required"])
                    t = list(g["events"].values())
                    self.assertTrue(all(a < b for a, b in zip(t, t[1:])))
                    self.assertGreater(g["peak_normal_N"], 0)
                    self.assertLess(e.d.time, 8)
                    json.dumps(g, allow_nan=False)

    def test_faults_are_measured(self):
        for code, commands in NEGATIVE.items():
            for seed in SEEDS:
                with self.subTest(station=code, seed=seed):
                    e = make(code, seed)
                    for name in commands:
                        self.assertEqual(e.step(name, e.tick)["status"], "completed")
                    g = e.grade()
                    self.assertFalse(g["passed"], g)
                    self.assertIn(VIOLATION[code], g["violations"])

    def test_only_physics_moves_the_clock(self):
        for code in TASKS:
            with self.subTest(station=code):
                e = make(code, 11)
                self.assertEqual(signature(e), signature(make(code, 11)))
                t = e.d.time
                for invalid in ("not_registered", None, [], 123):
                    self.assertEqual(e.step(invalid, e.tick)["status"], "rejected")
                self.assertEqual(e.d.time, t)
                e.step("inspect", e.tick)
                self.assertAlmostEqual(e.d.time, t + 0.1)
                for name in e.skills:
                    e.step(name, lambda: None)
                self.assertAlmostEqual(e.d.time, t + 0.1)
                self.assertFalse(e.grade()["passed"])

    def test_endpoint_shortcut_and_lost_hold(self):
        # The stock reaches target with both ropes taut but omitted the 30 mm trial.
        e = make("M10", 11)
        for name in ("tension", "hoist"):
            e.step(name, e.tick)
        self.assertGreater(e.observe()["encoder"]["hoist"], 0.10)
        self.assertFalse(e.grade()["passed"])
        self.assertNotIn("trial", e.grade()["events"])
        e = make("M10", 11)
        for name in ("tension", "trial", "hoist"):
            e.step(name, e.tick)
        self.assertTrue(e.grade()["passed"])
        e.step("land", e.tick)
        self.assertFalse(e.grade()["passed"])
        self.assertIn("raised", e.grade()["events"])


if __name__ == "__main__":
    unittest.main()
