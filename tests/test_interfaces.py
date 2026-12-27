"""Portable role tests and continuous-actor regression checks."""
import json
import unittest
from dataclasses import replace

import numpy as np

from benchmark import ROOT
from benchmark.interfaces.roles import Binding, WORKSHOP_REQUIRED, workshop
from benchmark.interfaces.process import ProcessJudge, Witness
from benchmark.interfaces.bench import ChunkEnv, Task, skill_track
from benchmark.interfaces.__main__ import validate


class TestEmbodiment(unittest.TestCase):
    def test_non_vendor_role_ids_and_registry(self):
        binding = Binding(
            "synthetic_fixture",
            {"giver": "tool_B", "receiver": "tool_A"},
            {"giver.pick": "robot.21.capture", "receiver.pick": "robot.07.capture"},
        )
        req = {"giver": ["pick"], "receiver": ["pick"]}
        self.assertEqual(binding.bind(req, binding.skills.values())["giver.pick"], "robot.21.capture")
        history = {"history": [{"capability": "robot.21.capture", "result": {"arm": "tool_B"}}]}
        seen = binding.public_frame(history)
        self.assertEqual(seen["history"][0]["capability"], "giver.pick")
        self.assertEqual(seen["history"][0]["result"]["arm"], "giver")
        self.assertEqual(history["history"][0]["result"]["arm"], "tool_B")
        with self.assertRaises(ValueError):
            binding.bind(req, ["robot.21.capture"])
        with self.assertRaises(ValueError):
            Binding("ambiguous", {"giver": "tool_1", "receiver": "tool_1"}, {})
        with self.assertRaises(ValueError):
            binding.read({"tool_B": (False, True), "tool_A": (False, True)})

    def test_transport_registry(self):
        keys = {"transport": "agv", "giver": "i10h", "receiver": "i5h", "station": "station"}
        caps = {keys[k] + "." + s for k, v in WORKSHOP_REQUIRED.items() for s in v}
        profile = workshop(caps)
        self.assertEqual(profile.bind(WORKSHOP_REQUIRED, caps)["transport.dispatch"], "agv.dispatch")
        with self.assertRaises(ValueError):
            profile.bind(WORKSHOP_REQUIRED, caps - {"i5h.start_return"})

    def test_rename_and_opposite_role(self):
        # Semantic unit test only. No second physical robot is claimed.
        def simulate(giver, receiver):
            binding = Binding("synthetic", dict(giver=giver, receiver=receiver), {})
            judge = ProcessJudge(binding, "direct", 0.002)
            for a, b, n in [(True, False, 50), (True, True, 40), (False, True, 50), (False, False, 250)]:
                w = Witness(
                    {"tool_B": (a, a), "tool_A": (b, b)},
                    "air" if a or b else "destination",
                    bool(a or b),
                    False,
                    not (a or b),
                )
                for _ in range(n):
                    judge.observe(w)
            return judge.grade(fixture_ok=True)

        score = simulate("tool_B", "tool_A")
        self.assertTrue(score["success"])
        self.assertEqual(score["events"], dict(giver=0.1, both=0.18, receiver=0.28, placed=0.78))
        self.assertFalse(simulate("tool_A", "tool_B")["success"])

    def test_no_endpoint_shortcut(self):
        p = Binding("synthetic", dict(giver="alpha", receiver="beta"), {})
        j = ProcessJudge(p, "direct", 0.002)
        w = Witness({"alpha": (False, False), "beta": (False, False)}, "destination", False, False, True)
        for _ in range(251):
            j.observe(w)
        self.assertFalse(j.grade(fixture_ok=True)["success"])

    def test_short_or_interrupted_grip_is_not_a_handoff(self):
        for route in ["direct", "relay"]:
            p = Binding("synthetic", dict(giver="left", receiver="right"), {})
            j = ProcessJudge(p, route, 0.002)

            def hold(a, b, n, surface="air"):
                w = Witness(
                    {"left": (a, a), "right": (b, b)},
                    surface,
                    surface == "air",
                    surface == "intermediate",
                    surface == "destination",
                )
                for _ in range(n):
                    j.observe(w)

            hold(True, False, 50)
            hold(True, True, 39)
            hold(True, False, 1)
            hold(True, True, 1)
            hold(False, True, 60)
            hold(False, False, 300, "destination")
            grade = j.grade(fixture_ok=True)
            self.assertFalse(grade["success"])
            self.assertEqual(grade["events"], {"giver": 0.1})
            if route == "relay":
                self.assertIn("unexpected common hold", grade["violations"])


class TestAdapters(unittest.TestCase):
    def test_real_closed_loop_logical_calls(self):
        def callback(frame, names):
            self.assertIn("giver.observe", names)
            self.assertNotIn("i10h.observe", names)
            self.assertNotIn("i10H", frame["task"])
            if frame["history"]:
                self.assertEqual(frame["history"][0]["capability"], "giver.observe")
                return False
            return "giver.observe"

        result, targets = skill_track(Task(), choose=callback)
        self.assertEqual(result["actions"], ["i10h.observe"])
        self.assertGreater(len(targets), 0)
        self.assertFalse(result["grade"]["success"])

    def test_public_obs_and_atomic_chunk_validation(self):
        with ChunkEnv(horizon=0.02, width=160, height=90) as env:
            o = env.reset()
            self.assertEqual(set(o), {"instruction", "qpos", "qvel", "time_s", "rgb", "depth_m"})
            self.assertEqual(o["rgb"].shape, (90, 160, 3))
            self.assertEqual(o["depth_m"].shape, (90, 160))
            self.assertEqual(env.calibration()["period_s"], 0.002)
            hold = np.repeat(o["qpos"][None, :], 10, axis=0)
            for bad in [
                np.zeros((2, 17)),
                np.zeros((129, 16)),
                np.full((1, 16), np.nan),
                np.zeros((2, 16)),
                np.vstack([hold, hold[-1] + 0.02]),
            ]:
                with self.assertRaises(ValueError):
                    env.step(bad)
                self.assertEqual(env.current_time, o["time_s"])
            _, stopped = env.step(hold)
            self.assertTrue(stopped)
            self.assertFalse(env.finish()["grade"]["success"])
            with self.assertRaises(RuntimeError):
                env.step(hold)
            again = env.reset()
            self.assertTrue(np.array_equal(o["qpos"], again["qpos"]))

    def test_language_changes_without_reset_drift(self):
        task = Task()
        a = task.build()
        b = replace(task, wording="conditional").build()
        self.assertNotEqual(a.task, b.task)
        self.assertTrue(np.array_equal(a.sim.d.qpos, b.sim.d.qpos))
        with self.assertRaises(ValueError):
            Task("conveyor", "conveyor").build()

    def test_published_physics_pairs(self):
        directory = ROOT / "benchmark_release/v1_1/interfaces"
        data = json.loads((directory / "summary.json").read_bytes())
        self.assertEqual(validate(data, directory), 34337)

    def test_gantry_reproduces_both_routes(self):
        from benchmark.interfaces.gantry import run

        reference = json.loads((ROOT / "benchmark_release/v1_1/interfaces/gantry.json").read_bytes())
        self.assertEqual([p["grade"]["route"] for p in reference], ["direct", "relay"])
        for p in reference:
            with self.subTest(route=p["grade"]["route"]):
                result = run(p["grade"]["route"], p["seed"])
                self.assertTrue(result["grade"]["success"])
                self.assertEqual(result["actuators"], 12)
                self.assertEqual(result["equality_constraints"], 0)
                self.assertEqual(result["physics_ticks"], p["physics_ticks"])
                self.assertTrue(np.allclose(result["initial_xyz_wxyz"], p["initial_xyz_wxyz"], atol=1e-6))
                for key, t in p["grade"]["events"].items():
                    self.assertAlmostEqual(result["grade"]["events"][key], t, delta=0.006)

    def test_gantry_matrix(self):
        from benchmark.interfaces.gantry import ITEMS, run

        out = ROOT / "benchmark_release/v1_1/interfaces"
        series = json.loads((out / "gantry_matrix.json").read_bytes())
        rows = series["records"]
        expected = {i["object_id"] for i in ITEMS}
        self.assertEqual(len(rows), 44)
        refs = json.loads((out / "gantry.json").read_bytes())
        for direction in ("forward", "reverse"):
            for route in ("direct", "relay"):
                group = [r for r in rows if r["direction"] == direction and r["grade"]["route"] == route]
                self.assertEqual({r["object_id"] for r in group}, expected)
                successes = sum(r["grade"]["success"] for r in group)
                self.assertEqual(series["success_counts"][direction + "_" + route], successes)
                p = next(r for r in group if r["object_id"] == "018_microphone")
                if direction == "forward":
                    baseline = next(r for r in refs if r["grade"]["route"] == route)
                    self.assertEqual(p["ctrl_qpos_sha256"], baseline["ctrl_qpos_sha256"])
                    self.assertEqual(p["grade"], baseline["grade"])
                else:
                    result = run(route, seed=p["seed"], reverse=True)
                    self.assertEqual(result["actors"], {"giver": "rail_gold", "receiver": "rail_blue"})
                    self.assertTrue(result["grade"]["success"])
                    self.assertGreater(result["initial_xyz_wxyz"][0], 0.3)
                    self.assertLess(result["final_xyz_wxyz"][0], -0.4)
                    self.assertEqual(p["grade"]["milestones"], result["grade"]["milestones"])
                    for key, t in p["grade"]["events"].items():
                        self.assertAlmostEqual(result["grade"]["events"][key], t, delta=0.006)
