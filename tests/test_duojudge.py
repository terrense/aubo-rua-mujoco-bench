"""Counterfactual 500 Hz sensor traces for the AUBO object transfer pilot."""
import unittest
import numpy as np

from benchmark.duopilot.judge import grade

# i10H/i5H loaded, i10H/i5H touching, support, raised, static, goal, crash, fall.
CART = (0, 0, 0, 0, 1, 0, 1, 0, 0, 0)
LEFT = (1, 0, 1, 0, 0, 1, 0, 0, 0, 0)
BOTH = (1, 1, 1, 1, 0, 1, 0, 0, 0, 0)
RIGHT = (0, 1, 0, 1, 0, 1, 0, 0, 0, 0)
TABLE = (0, 0, 0, 0, 2, 0, 1, 0, 0, 0)
GOAL = (0, 0, 0, 0, 3, 0, 1, 1, 0, 0)
AIR = (0, 0, 0, 0, 0, 1, 0, 0, 0, 0)
DIRECT = ((10, CART), (50, LEFT), (40, BOTH), (50, RIGHT), (250, GOAL))
RELAY = ((10, CART), (50, LEFT), (150, TABLE), (50, RIGHT), (250, GOAL))


def trace(*segments):
    return np.array([row for ticks, row in segments for _ in range(ticks)], dtype=np.int8)


class TransferJudge(unittest.TestCase):
    def test_physical_evidence(self):
        for route, steps in (("direct", DIRECT), ("relay", RELAY)):
            with self.subTest(route=route):
                samples = trace(*steps)
                original = samples.copy()
                result = grade(route, samples)
                self.assertTrue(result["passed"])
                np.testing.assert_array_equal(samples, original)
                self.assertEqual(result["placed_s"], 0.500)
                self.assertEqual(result["events"]["placed"], len(samples) * 0.002)
                self.assertEqual(result["events"]["giver"], 0.120)
                self.assertEqual(result["cohold_s"], 0.080 if route == "direct" else 0.0)
                self.assertEqual(result["stage_s"], 0.300 if route == "relay" else 0.0)
                self.assertFalse(grade(route, samples, dt=0.001)["passed"])

    def test_strict_contiguous_dwell(self):
        for route, steps in (("direct", DIRECT), ("relay", RELAY)):
            for i, (n, row) in enumerate(steps[1:], 1):
                with self.subTest(route=route, i=i):
                    short = trace(*steps[:i], (n - 1, row), *steps[i + 1 :])
                    self.assertFalse(grade(route, short)["passed"])
        overlap = trace(*DIRECT[:2], (25, BOTH), (1, LEFT), (25, BOTH), *DIRECT[3:])
        self.assertNotIn("cohold", grade("direct", overlap)["events"])
        wobble = trace(*RELAY)
        wobble[100, 6] = 0
        self.assertNotIn("stage", grade("relay", wobble)["events"])

    def test_shortcuts_do_not_pass(self):
        for route, steps, reason in [
            ("direct", RELAY, "intermediate_support"),
            ("relay", DIRECT, "common_hold"),
            ("direct", DIRECT[1:], "no_cart_start"),
            ("direct", DIRECT[:2] + ((3, AIR),) + DIRECT[2:], "free_flight"),
            ("direct", DIRECT[:2] + ((1, TABLE),) + DIRECT[2:], "intermediate_support"),
            ("direct", DIRECT[:3] + ((30, LEFT), (2, BOTH)) + DIRECT[3:], "broken_transfer"),
            ("direct", DIRECT[:4] + ((2, LEFT),) + DIRECT[4:], "giver_recontact"),
            ("direct", DIRECT[:2] + ((30, GOAL),) + DIRECT[2:], "early_delivery"),
            ("relay", RELAY[:2] + ((2, RIGHT),) + RELAY[2:], "early_receiver"),
            ("relay", RELAY[:3] + ((20, LEFT),) + RELAY[3:], "giver_after_stage"),
            ("relay", RELAY[:4] + ((2, TABLE),) + RELAY[4:], "returned_to_stage"),
        ]:
            with self.subTest(route=route, reason=reason):
                result = grade(route, trace(*steps))
                self.assertFalse(result["passed"])
                self.assertIn(reason, result["violations"])
        self.assertFalse(grade("direct", trace(*DIRECT[:2], DIRECT[-1]))["passed"])

    def test_sensor_and_surface_consistency(self):
        only_contact = trace(*DIRECT)
        only_contact[60:100, 1] = 0
        self.assertNotIn("cohold", grade("direct", only_contact)["events"])
        not_clear = trace(*RELAY)
        not_clear[175, 2] = 1
        self.assertNotIn("stage", grade("relay", not_clear)["events"])
        failed = trace(*DIRECT)
        failed[-1, 3] = 1
        self.assertEqual(grade("direct", failed)["placed_s"], 0.0)
        for col, value in ((4, 4), (7, 0), (8, 1), (9, 1)):
            bad = trace(*DIRECT)
            bad[-1, col] = value
            self.assertFalse(grade("direct", bad)["passed"])
        low = list(AIR)
        low[5] = 0
        for ticks in (10, 21):
            landing = trace(*DIRECT[:-1], (ticks, low), DIRECT[-1])
            self.assertEqual(grade("direct", landing)["passed"], ticks == 10)

    def test_invalid_recording(self):
        samples = trace(*DIRECT)
        self.assertFalse(grade("direct", samples[:0])["passed"])
        for period in (0.0, -1.0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                grade("relay", samples, dt=period)
        with self.assertRaises(ValueError):
            grade("inferred", samples)
        with self.assertRaises(ValueError):
            grade("relay", samples[:, :9])
        for col, value in ((0, 2), (4, 5), (4, -1), (6, float("nan"))):
            bad = samples.astype(float)
            bad[0, col] = value
            with self.assertRaises(ValueError):
                grade("relay", bad)
