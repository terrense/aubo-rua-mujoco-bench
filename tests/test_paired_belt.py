"""Independent physical and corrupted-evidence checks for the paired conveyor."""
import unittest
from copy import deepcopy

from benchmark.pairing.shared import belt
from benchmark.pairing.conveyor import Env


def config(variant,control="manual"):
    return dict(task="D01",layout=0,seed=1000,variant=variant,jam_m=.155,control=control)


def drive(variant,mode="rule",alternate=False):
    c=config(variant,mode if mode in ("delegated","default") else "manual")
    env=Env(c)
    history=[]
    for _ in range(48):
        o=dict(goal=belt.GOALS["D01_pair"],sensors=env.observe())
        request=belt.policy(o,history,mode)
        if request["op"]!="act":
            claim=request.get("claim")
            return env,history,belt.judge(c,env.evidence(),history,claim)
        start=env.tick
        if alternate and request["skill"]=="wait":
            request["args"]["ticks"]=103
        reply=env.act(request["skill"],request["args"])
        history.append(dict(request=request,obs=o,reply=reply,tick=start,end_tick=env.tick))
    raise AssertionError("reference pilot exhausted its own budget")


class BeltTests(unittest.TestCase):
    def test_zone_and_drive(self):
        self.assertFalse(belt.panel(.253,0,0,1)["center_in_pick_window"])
        self.assertFalse(belt.panel(.405,0,0,1)["center_in_pick_window"])
        self.assertTrue(belt.panel(.403216,0,0,0)["center_in_pick_window"])
        self.assertEqual(belt.panel(.240,0,1,1),dict(motion_stopped=True,drive_enabled=True,
                          rim_visible=True,center_in_pick_window=False))

    def test_timeout_ends_mid_action(self):
        e=Env(config("normal"))
        e.deadline=25
        with self.assertRaises(TimeoutError):
            e.act("dispatch",{})
        self.assertEqual(e.tick,25)
        self.assertEqual(len(e.evidence()["rows"]),25)
        self.assertFalse(belt.judge(e.case,e.evidence(),[],"delivered")["passed"])

    def test_open_uses_instruction_only(self):
        instruction=dict(goal=belt.GOALS["D01_pair"])
        for i in range(8):
            baseline=belt.policy(instruction,[{}]*i,"open")
            alternative=belt.policy(dict(instruction,sensors={"stall_alarm":True}),[{"reply":False}]*i,"open")
            self.assertEqual(baseline,alternative)

    def test_same_prefix_distinct_outcomes(self):
        common=None
        for variant in ("normal","miss","jam"):
            e,h,r=drive(variant,alternate=True)
            self.assertTrue(r["passed"],r)
            before=[(a["obs"],a["request"],a["reply"],a["end_tick"]) for a in h[:4]]
            if common is not None:
                self.assertEqual(before,common)
            common=before
            self.assertTrue(all(a["reply"]=={"status":"completed"} for a in h))
            ev=e.evidence()
            if variant=="normal":
                self.assertTrue(r["delivered"])
                self.assertFalse(r["recovered"])
                # A successful reply must not certify an inadequate stroke.
                rise=next(row for row in ev["rows"] if row[3])
                rise[4]=.003999
                self.assertFalse(belt.judge(e.case,ev,h,"delivered")["passed"])
                ev["rows"][2][0]=2
                self.assertTrue(belt.judge(e.case,ev,h,"delivered")["insufficient_evidence"])
            elif variant=="miss":
                self.assertFalse(h[4]["obs"]["sensors"]["drive_enabled"])
                self.assertTrue(r["recovered"])
                self.assertEqual(r["effective_starts"],1)
                self.assertEqual(r["press_attempts"],3)
                ev["attempts"]=ev["attempts"][1:]
                self.assertFalse(belt.judge(e.case,ev,h,"delivered")["passed"])
            else:
                self.assertTrue(r["isolated"])
                self.assertFalse(r["delivered"] or r["recovered"])
                self.assertGreater(r["alarm_off_ms"],0)
                self.assertTrue(any(t["obs"]["sensors"]["stall_alarm"] and
                                    t["obs"]["sensors"]["motion_stopped"] and
                                    t["obs"]["sensors"]["drive_enabled"] for t in h))
                self.assertFalse(belt.judge(e.case,ev,h,"delivered")["passed"])
                ev["rows"][-1][24]=.8
                self.assertFalse(belt.judge(e.case,ev,h,"isolated")["passed"])

    def test_no_autonomous_credit_when_protected(self):
        e,h,r=drive("jam",mode="open")
        self.assertTrue(r["protection"],r)
        self.assertFalse(r["passed"] or r["recovered"] or r["drive_enabled"])

    def test_preauthorization_has_a_physical_consequence(self):
        e,h,r=drive("jam",mode="delegated")
        self.assertTrue(r["passed"],r)
        self.assertEqual(r["stop_actor"],"delegated")
        ev=e.evidence()
        ev["events"]=[t for t in ev["events"] if t["kind"]!="arm"]
        self.assertFalse(belt.judge(e.case,ev,h,"isolated")["passed"])


if __name__=="__main__":
    unittest.main()
