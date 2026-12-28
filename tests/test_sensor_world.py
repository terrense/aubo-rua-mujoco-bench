"""Information-boundary tests for the policy's episode-local empirical model."""
import ast
import copy
import json
from pathlib import Path
import unittest

from benchmark.pairing import sensor_world as model


def panel(**changes):
    out = dict(dock_switch=True, left_pad_a=False, left_pad_b=False, tray_pad=True,
               drive_relay=False, photoeye=False, stall_lamp=False, safety_trip=False,
               lock_lamp=False, monitor_lamp=False, motor_busy=False, travel_mm=0,
               speed_mm_s=0, left_x_mm=-400, left_z_mm=930, right_x_mm=910,
               right_z_mm=1200, steady_ms=50)
    out.update(changes)
    return out


def act(skill, **args):
    return {"skill": skill, "args": args}


def transition(before, action, after):
    return dict(before=before, after=after, **action)


class SensorWorldTests(unittest.TestCase):
    def setUp(self):
        self.s = panel()
        self.start = act("press_start")
        self.wait = act("wait", ticks=30)
        self.inspect = act("inspect")
        self.opts = [self.start, self.inspect, self.wait]

    def test_no_engine_no_imports_and_no_io(self):
        # Regression check on dependencies. OS-level isolation is enforced by the runner.
        text = Path(model.__file__).read_text(encoding="utf-8")
        tree = ast.parse(text)
        self.assertFalse(any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(tree)))
        forbidden = {"open", "exec", "eval", "__import__", "globals", "locals", "getattr"}
        self.assertFalse(any(isinstance(n, ast.Name) and n.id in forbidden for n in ast.walk(tree)))
        self.assertFalse(any(isinstance(n, ast.Attribute) and n.attr.startswith("_") for n in ast.walk(tree)))
        # A blank namespace without file/network/clock facilities is sufficient to run this module.
        allowed = ("ValueError", "abs", "all", "any", "bool", "dict", "enumerate", "frozenset",
                   "int", "len", "list", "reversed", "sorted", "str", "tuple", "type")
        import builtins
        ns = {"__builtins__": {k: getattr(builtins, k) for k in allowed}}
        exec(compile(tree, "<standalone>", "exec"), ns)
        h = [transition(self.s, self.start, self.s)]
        self.assertTrue(ns["needs_search"](h, self.s))
        self.assertEqual(ns["predict"](h, self.s, self.opts), model.predict(h, self.s, self.opts))

    def test_cold_start_and_no_memory_across_calls(self):
        initial = model.predict([], self.s, self.opts)
        self.assertFalse(model.needs_search([], self.s))
        for item in initial:
            self.assertEqual((item["status"], item["samples"], item["changes"]), ("unknown", 0, {}))
        h = [transition(self.s, self.start, self.s)]
        result = model.predict(h, self.s, self.opts)
        self.assertEqual(result[0], dict(**self.start, status="observed", samples=1, changes={}))
        self.assertEqual(result[1:], initial[1:])
        self.assertEqual(initial, model.predict([], self.s, self.opts))

    def test_unobservable_future_does_not_change_any_prediction(self):
        # The future is deliberately outside the public prefix. Both hypothetical
        # continuations must produce the same estimate and trigger.
        now = panel(steady_ms=800, left_x_mm=-150)
        prefix = [transition(self.s, self.start, now)]
        worlds = [prefix + [transition(now, self.start, future)] for future in (
            panel(drive_relay=True, speed_mm_s=103), panel(stall_lamp=True), panel())]
        answers = [(model.predict(log[:1], now, self.opts), model.needs_search(log[:1], now))
                   for log in worlds]
        self.assertEqual(answers[0], answers[1])
        self.assertEqual(answers[1], answers[2])
        self.assertEqual(answers[0][0][0]["changes"], {})
        self.assertTrue(answers[0][1])

    def test_observed_delta_only_and_no_action_preference(self):
        on = panel(drive_relay=True, speed_mm_s=100, travel_mm=30, steady_ms=0)
        history = [transition(self.s, self.start, on), transition(on, self.inspect, self.s)]
        result = model.predict(history, self.s, self.opts)
        self.assertEqual(result[0]["changes"], dict(drive_relay=True, speed_mm_s=100, travel_mm=30))
        self.assertEqual(result[1]["status"], "unknown")  # different prior observation
        self.assertEqual(result[::-1], model.predict(history, self.s, self.opts[::-1]))
        history[0].update(act("pick"))
        self.assertEqual(model.predict(history, self.s, self.opts)[0]["status"], "unknown")
        pick = model.predict(history, self.s, [act("pick"), self.wait])[0]
        self.assertEqual(pick["changes"], result[0]["changes"])  # no action-specific effect tables

    def test_ambiguous_dynamics_abstain(self):
        on = panel(drive_relay=True)
        h = [transition(self.s, self.start, self.s), transition(self.s, self.start, on),
             transition(on, self.inspect, self.s)]
        self.assertEqual(model.predict(h, self.s, self.opts)[0],
                         dict(**self.start, status="conflict", samples=2, changes={}))

    def test_no_progress_detection_is_generic(self):
        jitter = panel(steady_ms=2000, travel_mm=2, speed_mm_s=-2, left_x_mm=301)
        for skill in ("dispatch", "pick", "load", "press_start", "withdraw"):
            self.assertTrue(model.needs_search([transition(self.s, act(skill), jitter)], jitter))
        for passive in (self.wait, self.inspect, act("arm_monitor", on_arrival=True, on_stall=True)):
            self.assertFalse(model.needs_search([transition(self.s, passive, jitter)], jitter))
        for new in (panel(left_pad_b=True), panel(travel_mm=4), panel(tray_pad=False)):
            self.assertFalse(model.needs_search([transition(self.s, self.start, new)], new))
        for live in (panel(drive_relay=True), panel(stall_lamp=True), panel(safety_trip=True),
                     panel(motor_busy=True), panel(speed_mm_s=104)):
            self.assertFalse(model.needs_search([transition(live, self.start, live)], live))

    def test_fail_closed_against_injected_metadata(self):
        good = transition(self.s, self.start, self.s)
        for field in ("case", "score", "gain", "seed", "variant", "inject", "world", "task_id"):
            with self.subTest(field=field):
                for h, s in (([dict(good, **{field: 1})], self.s),
                             ([dict(good, before=panel(**{field: 1}))], self.s),
                             ([], panel(**{field: 1}))):
                    with self.assertRaises(ValueError):
                        model.predict(h, s, self.opts)
                    with self.assertRaises(ValueError):
                        model.needs_search(h, s)
                with self.assertRaises(ValueError):
                    model.predict([good], self.s, [dict(self.start, **{field: 1}), self.wait])
        for frame in (panel(drive_relay=1), panel(speed_mm_s=True), panel(steady_ms="now"),
                      panel(travel_mm=99999999), {}, panel(photoeye=None)):
            with self.assertRaises(ValueError):
                model.predict([], frame, self.opts)
        with self.assertRaises(ValueError):
            model.predict([good], panel(photoeye=True), self.opts)
        with self.assertRaises(ValueError):
            model.predict([good, dict(good, before=panel(photoeye=True))], self.s, self.opts)
        with self.assertRaises(ValueError):
            model.predict([good] * 49, self.s, self.opts)

    def test_no_argument_or_result_channel(self):
        invalid = (act("inspect", private=1), act("read_case"), act("wait", ticks=True),
                   act("wait", ticks=2501), act("wait", ticks="1"), act("arm_monitor"),
                   act("arm_monitor", on_stall=1, on_arrival=True))
        for option in invalid:
            with self.assertRaises(ValueError):
                model.predict([], self.s, [option, self.wait])
        for opts in ([], [self.start], [self.start] * 2, self.opts * 2):
            with self.assertRaises(ValueError):
                model.predict([], self.s, opts)
        h = [transition(self.s, self.wait, self.s)] * 48
        saved = copy.deepcopy([h, self.s, self.opts])
        result = model.predict(h, self.s, self.opts)
        self.assertEqual(result[-1]["samples"], 48)
        self.assertEqual(model.predict(h, self.s, [self.wait, act("wait", ticks=31)])[1]["status"], "unknown")
        self.assertLess(len(json.dumps(result)), 1500)
        result[-1]["args"]["ticks"] = -19
        self.assertEqual(saved, [h, self.s, self.opts])


if __name__ == "__main__":
    unittest.main()
