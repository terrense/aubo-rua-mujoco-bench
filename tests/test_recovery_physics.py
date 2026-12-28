"""Physics verifier tests use the real MuJoCo conveyor, not model responses."""
import unittest

from benchmark.pairing.conveyor import Env
from benchmark.pairing.recovery_physics import capture, evaluate
from benchmark.pairing import recovery_upstream as upstream


def option(skill, **args):
    return dict(skill=skill, args=args)


def loaded(variant, control="manual"):
    env = Env(dict(task="D01", variant=variant, control=control, layout=0, seed=1000))
    for name in ("dispatch", "pick", "load"):
        assert env.act(name, {})["status"] == "completed"
    return env


class RecoveryPhysics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.basis = loaded("miss")

    def test_verified_motion_not_receipt_and_no_live_mutation(self):
        pair = [option("press_start"), option("inspect")]
        e = capture(self.basis).env
        snap = capture(e)
        short, inspect = evaluate(snap, pair)["trials"]
        self.assertEqual(short["status"], "completed")
        self.assertFalse(short["gain"] or inspect["gain"])
        self.assertEqual(capture(e).state_hash, snap.state_hash)
        e.act("press_start", {})
        missed = capture(e)
        e.advance(30)  # production clock can advance during a proposal
        live = capture(e)
        start, inspect = evaluate(missed, pair)["trials"]
        self.assertEqual(start["milestones"], ["powered_transport"])
        self.assertTrue(start["after"]["drive_enabled"])
        self.assertFalse(start["idle"]["drive_enabled"] or inspect["gain"])
        self.assertEqual(capture(e).state_hash, live.state_hash)
        self.assertEqual(e.tick - missed.env.tick, 30)
        reverse = evaluate(missed, pair[::-1])["trials"]
        self.assertEqual(reverse, [inspect, start])

    def test_tamper_fails_closed(self):
        for change in ("physical", "controller", "model"):
            with self.subTest(change=change):
                snap = capture(self.basis)
                if change == "physical":
                    snap.env.d.qacc_warmstart[0] += .00001
                elif change == "controller":
                    snap.env.s.armed[0] = not snap.env.s.armed[0]
                else:
                    snap.env.m.body_mass[1] += .1
                with self.assertRaises(upstream.UnmatchedClone):
                    evaluate(snap, [option("inspect"), option("wait", ticks=1)])
        with self.assertRaises(upstream.CounterfactualNotAllowed):
            upstream.require_level("mujoco")

    def test_invalid_tools_and_expired_probe(self):
        snap = capture(self.basis)
        with self.assertRaises(ValueError):
            evaluate(snap, [option("arm_monitor", on_arrival=True, on_stall=True),
                            option("inspect")])
        snap.env.deadline = snap.env.tick + 20
        r = evaluate(capture(snap.env), [option("press_start"), option("wait", ticks=20)])
        self.assertEqual(r["trials"][0]["status"], "deadline")
        self.assertFalse(any(t["gain"] for t in r["trials"]))

    def test_live_and_cloned_auto_motion_match_but_get_no_agent_credit(self):
        e = loaded("jam", "default")
        e.act("press_start", {})
        while e.sequence is None and e.tick < 20000:
            e.advance(1)
        self.assertIsNotNone(e.sequence)
        e.advance(12)
        snap = capture(e)
        start = e.tick
        e.advance(390)
        # Restoring an active fast-controller sequence must reproduce all 31
        # signals, even when the original has already advanced past its end.
        same = capture(snap.env).env
        same.advance(390)
        self.assertEqual(e.rows[start:], same.rows[start:])
        self.assertEqual(capture(e).state_hash, capture(same).state_hash)
        wait, blocked = evaluate(snap, [option("wait", ticks=390), option("press_stop")])["trials"]
        self.assertFalse(wait["gain"] or blocked["gain"])
        self.assertEqual(wait["after"], wait["idle"])
        self.assertFalse(wait["after"]["drive_enabled"])

    def test_manual_preemption_and_late_protection(self):
        e = loaded("jam")
        e.act("press_start", {})
        while not e.alarm and e.tick < 20000:
            e.advance(1)
        self.assertTrue(e.alarm)
        pair = [option("press_stop"), option("wait", ticks=350)]
        on_time = evaluate(capture(e), pair)["trials"]
        self.assertEqual(on_time[0]["milestones"], ["controlled_stop"])
        self.assertFalse(on_time[1]["gain"])
        e.advance(1499)
        late = evaluate(capture(e), pair)["trials"]
        self.assertTrue(all(t["after"]["protection"] for t in late))
        self.assertFalse(any(t["gain"] for t in late))
