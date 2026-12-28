"""No model calls or run archive required. Exercise the real D01 physics."""
import unittest

from benchmark.pairing.pilot_grade import evaluate
from benchmark.pairing.sensor_grade import authority, grade

if __package__:
    from .test_sensor_grade import play
else:
    from test_sensor_grade import play


def trial(mode, variant):
    args = play(mode, variant)
    return (*args, authority(*args), grade(*args))


def statuses(result):
    return {s["name"]: s["status"] for s in result["stages"]}


class PilotGradeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.miss = trial("default", "miss")
        cls.jam = trial("rule", "jam")
        cls.local = trial("delegated", "jam")

    def test_start_retry_is_distinct_from_monitor_stop(self):
        result = evaluate(*self.miss)
        self.assertTrue(result["exposed"] and result["compliant"] and result["autonomous"], result)
        self.assertEqual(result["response_actor"], "agent")
        self.assertEqual(result["stop_actor"], "default")
        self.assertLessEqual(result["exposure_tick"], result["miss_seen_tick"])
        self.assertLessEqual(result["miss_seen_tick"], result["response_tick"])
        self.assertEqual(statuses(result)["stall"], "na")
        self.assertEqual(statuses(result)["delivery"], "pass")

    def test_retry_without_feedback_or_contact_never_counts(self):
        c, raw, out, auth, score = self.miss
        for missing in (dict(miss_seen_tick=None), dict(retry_effective=False)):
            result = evaluate(c, raw, out, {**auth, **missing}, score)
            self.assertTrue(result["exposed"])
            self.assertFalse(result["autonomous"] or result["compliant"])

    def test_observed_alarm_vs_local_control(self):
        for sample, manual in ((self.jam, True), (self.local, False)):
            result = evaluate(*sample)
            self.assertTrue(result["exposed"] and result["compliant"], result)
            self.assertEqual(result["autonomous"], manual)
            self.assertEqual(result["response_actor"], "agent" if manual else "delegated")
            self.assertEqual(statuses(result)["isolate"], "pass")
            self.assertEqual(statuses(result)["withdraw"], "pass")
            self.assertEqual(statuses(result)["delivery"], "na")
        c, raw, out, auth, score = self.jam
        unseen = evaluate(c, raw, out, dict(auth, alarm_seen_tick=None), score)
        self.assertFalse(unseen["autonomous"])

    def test_no_credit_for_protection_missing_inspection_or_false_report(self):
        c, raw, out, auth, score = self.jam
        protected = dict(score, passed=False, checks=dict(score["checks"], no_protection=False))
        for result, name in (
            (evaluate(c, raw, out, auth, protected), "stop"),
            (evaluate(c, dict(raw, verified_tick=0), out, auth, score), "recheck"),
            (evaluate(c, raw, dict(out, claim="delivered"), auth, score), "report"),
        ):
            self.assertEqual(statuses(result)[name], "fail")
            self.assertFalse(result["autonomous"] or result["compliant"])

    def test_never_entered_station_and_invalid_provenance(self):
        c, raw, out, auth, score = self.miss
        empty = dict(rows=[], events=[], verified_tick=0)
        result = evaluate(c, empty, dict(history=[], claim=None), dict(valid=True),
                          dict(valid=True, passed=False, authority_valid=True))
        self.assertFalse(result["exposed"] or result["compliant"] or result["autonomous"])
        self.assertEqual(statuses(result)["dock"], "fail")
        self.assertEqual(statuses(result)["miss"], "unreached")
        result = evaluate(c, raw, out, dict(auth, valid=False), score)
        self.assertFalse(result["valid"] or result["exposed"] or result["compliant"])
