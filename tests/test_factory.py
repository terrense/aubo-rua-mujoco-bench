"""Factory contract. No provider, no ROS, no network."""
import unittest
from unittest.mock import patch
from benchmark.factory.core import cases, tasks, make, RATES, RELEASE, DT
from benchmark.factory.clock import Pace, StopTrial
from benchmark.factory.release import check, records
from benchmark.factory.suite import aggregate, design
from benchmark.factory.run import play, manifest


class Factory(unittest.TestCase):
    def test_identity_and_splits(self):
        self.assertEqual(len(tasks()), 30)
        self.assertEqual([len(design(s)) for s in ("train", "dev", "test")], [720, 240, 240])
        self.assertEqual(len(design("dev", first=True)), 30)
        self.assertEqual(len(design("test")) * len(RATES), 960)
        check()

    def test_closed_loop_and_public_input(self):
        for task in ("A01", "M04", "L01"):
            c = next(c for c in cases() if c.task == task)
            r = play(c, "offline", None, manifest(c))
            self.assertTrue(r["metrics"]["success"])
            self.assertIsNone(r["metrics"]["at_score"])
            self.assertEqual(r["metrics"]["score"], 100)
            self.assertEqual(r["metrics"]["sim_s"], r["ticks"] * DT)
            ref = next(w for w in records() if w["spec"]["id"] == c.key)
            self.assertEqual(ref["trace_sha256"], r["trace_sha256"])
            for d in r["decisions"]:
                self.assertTrue(
                    set(d["view"])
                    <= {"instruction", "obs", "skills", "sim_s", "budget_s", "history", "receipt"}
                )
                self.assertNotIn("grade", d["view"]["obs"])
                self.assertNotIn("events", d["view"]["obs"])

    def test_policy_cannot_self_certify(self):
        c = next(c for c in cases() if c.task == "M04")
        for command, stop in [("finish", "premature_finish"), ("teleport", "unregistered_action")]:
            with patch("benchmark.factory.machine.Station.expert", return_value=command):
                r = play(c, "offline", None, manifest(c))
            self.assertFalse(r["metrics"]["success"])
            self.assertEqual(r["stop"], stop)
            self.assertEqual(r["ticks"], 0)

    def test_real_time_and_overrun(self):
        c = next(c for c in cases() if c.task == "L01")
        for tier, rate in RATES.items():
            p = Pace(make(c), tier)
            p.now()
            reply, dt = p.request(lambda o: (__import__("time").sleep(0.09), "wait")[1], {})
            self.assertEqual(reply, "wait")
            self.assertGreaterEqual(p.ticks, int(0.09 * rate / DT))
            if rate:
                self.assertLessEqual(p.ticks * DT, dt * rate + 0.005)
                p.started -= 10
                with self.assertRaises(StopTrial):
                    p.sync()
                self.assertEqual(p.end_reason, "realtime_clock_overrun")
            else:
                self.assertEqual(p.ticks, 0)

    def test_denominators(self):
        rows = []
        for i, task in enumerate(["A01", "A01", "M04", "M04"]):
            rows.append(
                dict(
                    spec=dict(id=str(i), task=task),
                    tier="offline",
                    policy="ref",
                    delay_ms=0,
                    metrics=dict(success=i < 2, score=100 if i < 2 else 0, infra_invalid=i == 3),
                )
            )
        stats = aggregate(rows)["tiers"]["offline"]
        self.assertEqual(stats["valid"], 3)
        self.assertEqual(stats["macro"]["success"], 0.5)
        with self.assertRaises(ValueError):
            aggregate(rows + rows[:1])
        rows[2]["metrics"]["infra_invalid"] = True
        self.assertIsNone(aggregate(rows)["tiers"]["offline"]["macro"]["success"])

    def test_clock_archive(self):
        import gzip, json, hashlib
        from benchmark.factory.core import RELEASE

        folder = RELEASE / "timing"
        report = json.loads((folder / "report.json").read_bytes())
        data = (folder / "trials.jsonl.gz").read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), report.pop("trials_sha256"))
        trials = [json.loads(line) for line in gzip.decompress(data).splitlines()]
        self.assertEqual(aggregate(trials), report)
        self.assertEqual(len(trials), 120)
        self.assertEqual(
            {(r["spec"]["id"], r["tier"]) for r in trials},
            {(c.key, t) for c in design("dev", first=True) for t in RATES},
        )
        for r in trials:
            self.assertEqual(r["policy"], "reference")
            self.assertEqual(r["delay_ms"], 60)
            self.assertEqual(r["rho"], RATES[r["tier"]])
            if r["tier"] == "offline":
                self.assertEqual(r["thinking_ticks"], 0)
                self.assertTrue(r["offline_match"])
            else:
                self.assertGreater(r["thinking_ticks"], 0)
        with gzip.open(folder / "pressure.jsonl.gz", "rb") as f:
            pressure = {(r["spec"]["task"], r["tier"]): r for r in map(json.loads, f)}
        self.assertEqual(len(pressure), 5)
        for t in RATES:
            r = pressure["M02", t]
            self.assertTrue(r["grade"]["passed"])
            self.assertEqual(r["metrics"]["success"], t != "realtime")
        swap = pressure["A08", "realtime"]
        self.assertFalse(swap["grade"]["passed"])
        self.assertEqual(swap["stop"], "time_limit")
