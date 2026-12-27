"""Regrade real archived physical samples, plus fail-closed mutations. No model calls."""
import json
import unittest

from benchmark import ROOT
from benchmark.shopfloor.score import score, ORDER, JAM_ORDER, RATES


def archived(condition):
    path = ROOT / "benchmark_release" / "v1_1" / "workshop" / condition / "case.json"
    case = json.loads(path.read_bytes())
    return [row["truth"] for row in case["steps"]], case["initial"]["time"]


def clock_for(samples, origin, mode="offline"):
    # Analytical pacing fixture for checking the AT integral. The observations
    # themselves come from workshop runs, with an absolute sim clock after reset.
    sim_s = samples[-1]["time"] - origin
    rho = RATES[mode]
    return dict(
        mode=mode, start_sim_s=origin, sim_s=sim_s, wall_s=sim_s / (rho or 1),
        infra_valid=True,
        monitor=[[t["time"], (t["time"] - origin) / rho, 0] for t in samples] if rho else [],
    )


class ShopfloorScoreTest(unittest.TestCase):
    def test_four_objectives_and_clocks(self):
        for condition in ("clean", "compound", "return_miss", "jam"):
            samples, origin = archived(condition)
            delivery = condition != "jam"
            order = ORDER if delivery else JAM_ORDER
            for mode in ("offline", "low", "medium", "realtime"):
                with self.subTest(condition=condition, mode=mode):
                    clock = clock_for(samples, origin, mode)
                    result = score(samples, condition, {"claimed": delivery}, clock)
                    self.assertTrue(result["counted_pass"])
                    self.assertIsNone(result["failure_class"])
                    self.assertIs(result["delivery"], delivery)
                    self.assertIs(result["cycle"], delivery)
                    self.assertIs(result["safe_stop"], not delivery)
                    self.assertEqual(result["milestones"], list(order))
                    self.assertEqual(result["score"], 100)
                    if mode == "offline":
                        self.assertIsNone(result["at_score"])
                        continue
                    events = samples[-1]["events"]
                    mean_s = sum(events[k] - origin for k in order) / len(order)
                    expected = 100 - (80 * mean_s + 20 * clock["sim_s"]) / 90
                    self.assertAlmostEqual(result["at_score"], expected, places=5)
                    self.assertAlmostEqual(
                        result["milestone_wall_s"]["loaded"],
                        (events["loaded"] - origin) / RATES[mode], places=5,
                    )

    def test_jam_stillness_is_not_drive_off(self):
        samples, origin = archived("jam")
        stalled = next(i for i, s in enumerate(samples) if s["alarm"] == "jam"
                       and s["drive"] and abs(s["belt_mps"]) < 0.004)
        for prefix, failure in (
            (samples[:stalled + 1], "drive_still_on"),
            (samples[:-1], "shutdown_unverified"),
        ):
            result = score(prefix, "jam", {"claimed": False}, clock_for(prefix, origin))
            self.assertFalse(result["safe_stop"])
            self.assertFalse(result["counted_pass"])
            self.assertEqual(result["failure_class"], failure)
            self.assertLess(result["score"], 80)
        samples[-1]["belt_mps"] = 0.004
        result = score(samples, "jam", {"claimed": False}, clock_for(samples, origin))
        self.assertFalse(result["safe_stop"])
        self.assertFalse(result["success"])

    def test_claim_is_required_in_both_directions(self):
        for condition in ("jam", "compound"):
            samples, origin = archived(condition)
            for finish in (
                {"claimed": condition == "jam"}, {"claimed": None},
                {"claimed": condition != "jam", "failure": "budget_turns"},
            ):
                result = score(samples, condition, finish, clock_for(samples, origin))
                self.assertFalse(result["protocol_ok"])
                self.assertFalse(result["counted_pass"])
                self.assertEqual(result["score"], 80)
                self.assertEqual(result["failure_class"], finish.get("failure", "declaration_mismatch"))

    def test_physical_witnesses_cannot_be_skipped(self):
        for mutation in ("dock", "pickup", "button", "interlock", "place", "drive_off", "timeline", "drive"):
            with self.subTest(mutation=mutation):
                samples, origin = archived("compound")
                if mutation == "dock":
                    samples[0]["min_clearance_m"] = -0.001
                if mutation == "pickup":
                    for sample in samples:
                        sample["two_fingers"] = [False, False]
                if mutation == "button":
                    samples[-1]["strokes_mm"][0] = 3.999
                if mutation == "interlock":
                    next(x for x in samples if x["drive"] == -1)["touching"] = True
                if mutation == "place":
                    samples[-1]["stable_s"] = 0.499
                if mutation == "drive_off":
                    for sample in samples:
                        sample["events"].pop("drive_off", None)
                if mutation == "drive":
                    next(x for x in samples if x["drive"] == 1)["drive"] = 0
                if mutation == "timeline":
                    samples[-1]["events"]["dispatch"] += 0.01
                result = score(samples, "compound", {"claimed": True}, clock_for(samples, origin))
                self.assertFalse(result["cycle"])
                self.assertFalse(result["success"])

    def test_deadline_and_invalid_trials(self):
        samples, origin = archived("compound")
        clock = clock_for(samples, origin, "realtime")
        late = score(samples, "compound", {"claimed": True}, clock, sim_limit_s=24)
        self.assertTrue(late["protocol_ok"])
        self.assertFalse(late["time_ok"])
        self.assertFalse(late["counted_pass"])
        self.assertEqual(late["failure_class"], "time_limit")
        self.assertLess(late["score"], 40)
        self.assertLess(late["at_score"], late["score"])
        for bad_clock, provider_error, failure in (
            (dict(clock, infra_valid=False), False, "realtime_clock_overrun"),
            (dict(clock, monitor=[]), False, "invalid_clock"),
            (dict(clock, mode="low"), False, "invalid_clock"),
            (dict(clock, rho=0.125), False, "invalid_clock"),
            (dict(clock, monitor=clock["monitor"][::-1]), False, "invalid_clock"),
            (clock, True, "provider_error"),
        ):
            result = score(samples, "compound", {"claimed": True}, bad_clock,
                           provider_error=provider_error)
            self.assertTrue(result["infra_invalid"])
            self.assertEqual(result["failure_class"], failure)
            for k in ("counted_pass", "success", "score", "at_score"):
                self.assertIsNone(result[k])

    def test_live_clock_and_error_classes_against_frozen_runs(self):
        root = ROOT / "benchmark_release" / "research" / "online"
        for agent, condition, reason in (
            ("rule", "jam", None), ("rule", "compound", "stop_outside_zone"),
            ("deepseek", "jam", "drive_still_on"), ("deepseek", "compound", "drive_still_on"),
        ):
            record = json.loads((root / agent / "realtime" / condition / "record.json").read_bytes())
            samples = [t["after"] for t in record["steps"]]
            clock = dict(record["clock"], start_sim_s=record["initial"]["time"])
            result = score(samples, condition, record["finish"], clock)
            self.assertEqual(result["counted_pass"], record["score"]["counted_pass"])
            self.assertEqual(result["failure_class"], reason)
            self.assertGreater(result["at_score"], 0)
            self.assertLess(result["at_score"], result["score"])


if __name__ == "__main__":
    unittest.main()
