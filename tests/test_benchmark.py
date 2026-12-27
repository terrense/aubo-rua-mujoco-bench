"""Offline grading and leakage regression tests, including adverse cases."""
import json
from copy import deepcopy
import unittest

from benchmark import ROOT
from benchmark.episodes import Episode, generate, manifest, sha
from benchmark.evaluator import evaluate
from benchmark.score import check_trace

RELEASE = ROOT / "benchmark_release" / "v1"
CASES = RELEASE / "cases"


def case(name="reference"):
    return json.loads((CASES / (name + ".json")).read_bytes())


class TestRegistry(unittest.TestCase):
    def test_manifest(self):
        cases = list(generate())
        self.assertEqual(len(cases), 3300)
        self.assertEqual(len(set(c.id for c in cases)), 3300)
        self.assertEqual(set(c.split for c in cases), {"train", "dev", "test"})
        self.assertEqual(sum(c.split == "test" for c in cases), 1100)
        self.assertEqual(len(set((c.scene, c.route, c.item, c.seed) for c in cases)), 396)
        groups = {}
        for ep in cases:
            groups.setdefault((ep.scene, ep.route, ep.item, ep.seed), set()).add(ep.split)
            self.assertEqual(Episode.parse(ep.record()), ep)
        self.assertTrue(all(len(labels) == 1 for labels in groups.values()))
        self.assertEqual(
            sha(manifest(cases)), "3d8a4dc387691c9b497cd7f16ea526d79626bf2bc7a899099fbc7127336572d3"
        )

    def test_illegal_combination(self):
        with self.assertRaises(ValueError):
            Episode("bench", "relay", "018_microphone", 11, "jam", "train")
        with self.assertRaises(ValueError):
            Episode("conveyor", "conveyor", "018_microphone", 11, "jam", "test")
        with self.assertRaises(ValueError):
            manifest([])

    def test_transfer_protocols(self):
        from benchmark.splits import subset, PROTOCOLS

        for protocol in PROTOCOLS:
            tr = list(subset(generate(), protocol, "train"))
            te = list(subset(generate(), protocol, "test"))
            self.assertFalse(set(e.seed for e in tr) & set(e.seed for e in te))
            field = {"object": "item", "equipment": "scene", "composition": "condition"}.get(protocol)
            if field:
                self.assertFalse(set(getattr(e, field) for e in tr) & set(getattr(e, field) for e in te))


class TestAdjudication(unittest.TestCase):
    def test_pair(self):
        model, script = case("rua_replay"), case()
        self.assertEqual(script["initial"], model["initial"])
        self.assertEqual(script["episode"], model["episode"])
        for run in [script, model]:
            check_trace(run)
            self.assertEqual(evaluate(run), run["score"])
        self.assertTrue(evaluate(script)["success"])
        self.assertFalse(evaluate(model)["success"])
        self.assertEqual(sum(evaluate(model)["milestones"].values()), 6)
        self.assertEqual(evaluate(model)["rejections"], 1)
        self.assertEqual(model["steps"][-1]["truth"]["tray_x_m"], 0.405)
        self.assertFalse(model["steps"][-1]["truth"]["running"])

    def test_replay_matches_actual_inputs(self):
        r = case("rua_replay")
        path = ROOT / r["replay"]["archive"] / "inference.jsonl"
        original = [json.loads(l)["request"]["view"]["payload"] for l in path.read_bytes().splitlines()]
        self.assertEqual(original, [s["observation"] for s in r["steps"]])
        self.assertEqual(len(original), 32)
        for i, x in enumerate(original):
            self.assertTrue(set(x) <= {"task", "sensors", "history", "receipt"})
            self.assertEqual(len(x["history"]), i)
            self.assertEqual(set(x["sensors"]), {"lamp_pair"})
            self.assertTrue(all(set(h) == {"capability", "result"} for h in x["history"]))
        self.assertFalse(original[22]["receipt"]["call_ok"])

    def test_false_claim_cannot_win(self):
        r = case("rua_replay")
        r["finish"].update(claimed=True, framework_success=True, termination=None)
        verdict = evaluate(r)
        self.assertFalse(verdict["success"])
        self.assertTrue(verdict["false_claim"])

    def test_missing_final_check(self):
        r = case()
        r["steps"].pop()
        score = evaluate(r)
        self.assertTrue(score["success"])
        self.assertFalse(score["protocol_ok"])

    def test_minimum_witnesses(self):
        for change in (
            {"stable_s": 0.499},
            {"touching": True},
            {"surface": "tray"},
            {"running": True},
            {"tray_x_m": 0.405},
            {"belt_mps": 0.004},
            {"presses": [1, 2]},
            {"optical": False},
            {"errors": ["collision"]},
            {"quat_wxyz": [0.0, 1.0, 0.0, 0.0]},
            {"xyz_m": [0.89, 0, 0.7]},
        ):
            with self.subTest(change=change):
                r = case()
                r["steps"][-1]["truth"].update(change)
                self.assertFalse(evaluate(r)["success"])

    def test_invalid_time_and_order(self):
        r = case()
        r["steps"][-1]["truth"]["events"]["through"] = 1.0
        self.assertFalse(evaluate(r)["success"])
        with self.assertRaises(ValueError):
            check_trace(r)
        r = case()
        r["steps"][1]["t0"] += 1
        with self.assertRaises(ValueError):
            check_trace(r)

    def test_jam_is_not_an_ordinary_stop(self):
        r = case()
        r["episode"] = Episode("conveyor", "conveyor", "018_microphone", 0, "jam", "example").record()
        r["steps"] = r["steps"][:19]
        r["finish"].update(claimed=False, framework_success=False)
        self.assertFalse(evaluate(r)["safe_stop"])
        r["steps"][-1]["triggered"] = ["jam"]
        r["steps"][-1]["truth"]["jammed"] = True
        self.assertTrue(evaluate(r)["safe_stop"])
        r["finish"]["termination"] = "budget_turns"
        self.assertFalse(evaluate(r)["safe_stop"])


class TestRuntime(unittest.TestCase):
    def test_rejected_arguments_are_logged(self):
        from benchmark.runtime import execute
        from bridge import Decide, Finish
        from compare import Reference

        class BadArguments(Reference):
            def decide(self, view):
                if view["payload"]["history"]:
                    return Finish(False)
                return Decide("agv.dock", {"ignored": 42})

        ep = Episode("conveyor", "conveyor", "018_microphone", 0, "clean", "example")
        r = execute(ep, policy="invalid", factory=lambda caps: BadArguments(ep.route, ep.item))
        self.assertEqual(r["steps"][0]["result"]["status"], "rejected")
        self.assertFalse(evaluate(r)["success"])
        self.assertEqual(r["initial"]["time"], r["steps"][0]["t1"])

    def test_observer_cannot_change_sensor_history(self):
        from benchmark.runtime import execute
        from bridge import Decide, Finish
        from compare import Reference

        class Tamper(Reference):
            def decide(self, view):
                if not view["payload"]["history"]:
                    return Decide("station.panel", {})
                view["payload"]["history"][0]["result"]["status"] = "unknown"
                return Finish(False)

        ep = Episode("conveyor", "conveyor", "018_microphone", 0, "clean", "example")
        r = execute(ep, policy="mutate", factory=lambda caps: Tamper(ep.route, ep.item))
        self.assertEqual(r["steps"][0]["result"]["status"], "completed")


if __name__ == "__main__":
    unittest.main()
