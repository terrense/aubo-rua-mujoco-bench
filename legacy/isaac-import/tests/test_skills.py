"""Public policy and physical I/O contract tests. No dynamics integration."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from factorybench import ROOT
from paired_isaac import device
from paired_isaac.plans import condition, manifest
from paired_isaac.public import Policy
from paired_isaac.worker import Logged, Recording


def exercise(task, frames, mode="feedback"):
    fn = Policy(mode)
    receipt = None
    requests = []
    for i,sensors in enumerate(frames):
        request = fn(dict(task=task,sensors=sensors,obs_seq=i,
                          tick=i*125,receipt=receipt))
        requests.append(request)
        receipt = dict(action=request.get("skill",request["op"]),status="completed")
        if request["op"] in ("finish","abort"):
            break
    return requests


def line_sample(x=0, drive=False, stop=True, arrived=False, clear=False):
    return dict(encoder_mm=x,drive_enabled=drive,motion_stopped=stop,
                on_tray=True,optical_latched=arrived,center_in_pick_window=x>253,
                arms_clear=clear)


class PublicPolicy(unittest.TestCase):
    def test_three_branches_same_plan_until_first_observable_difference(self):
        moving = line_sample(21,True,False)
        off = line_sample()
        jam = line_sample(-87,True,True)
        done = line_sample(280,False,True,True)
        prefix = [off]*4
        post = [moving,line_sample(238,True,False,True),done,done]
        normal = exercise("D01",prefix+post)
        short = exercise("D01",prefix+[off]+post)
        stalled = exercise("D01",prefix+[moving]+[jam]*3+[off,off,off,line_sample(clear=True)])
        for rows in (normal,short,stalled):
            self.assertEqual([r["skill"] for r in rows[:4]],["inbound","pick","place","start"])
            self.assertEqual(len(set(r["request_id"] for r in rows)),len(rows))
        self.assertEqual(short[4]["skill"],"start")
        self.assertEqual(normal[4]["op"],"observe")
        self.assertEqual(short[-1]["claim"],"delivered")
        self.assertEqual(normal[-1]["claim"],"delivered")
        self.assertEqual(stalled[-1]["claim"],"isolated")
        self.assertEqual(stalled[7]["skill"],"stop")
        self.assertEqual(stalled[8]["op"],"observe")
        self.assertEqual(stalled[9]["skill"],"withdraw")

    def test_transient_stop_not_misdiagnosed(self):
        samples = [line_sample()]*4+[line_sample(-87,True)]*2+[line_sample(-68,True,False)]
        requests = exercise("D01",samples)
        self.assertEqual([r["op"] for r in requests[-3:]],["observe"]*3)

    def test_open_loop_ignores_all_subsequent_inputs(self):
        for task in ("D01","H02","C04"):
            a = exercise(task,[{}]*48,"open_loop")
            b = exercise(task,[{}]+[dict(scale_g=0,drive_enabled=False)]*47,"open_loop")
            for row in a+b:
                del row["request_id"]
            self.assertEqual(a,b)
            self.assertEqual(a[-1]["op"],"finish")

    def test_scale_changes_the_decision_and_not_the_prefix(self):
        for pair,expected in (([78,151],"pick_left"),([151,78],"pick_right")):
            rows = exercise("H02",[{},dict(scale_g=pair)])
            self.assertEqual([r["skill"] for r in rows],["weigh",expected])
            for mode in ("masked","category"):
                rows = exercise("H02",[{},dict(appearance=["box","box"])],mode)
                self.assertEqual(rows[1]["skill"],"pick_right")
        for mass,expected in ((45,"pick"),(60,"pick"),(60.1,"retain"),(75,"retain")):
            rows = exercise("C04",[{}]*4+[dict(scale_g=mass)])
            self.assertEqual(rows[4]["skill"],expected)


class Stub:
    code = "D01"
    rack = SimpleNamespace(TRAY=-.242)
    m = None
    signal = False
    ticks = 0
    direction = 0
    travel = .4
    spec = {"switches_xyz_m":[[-.354,-.262,.742]]}

    def __init__(self):
        self.d = SimpleNamespace(qpos=np.zeros(31),qvel=np.zeros(30),ctrl=np.zeros(20))
        self.log,self.targets = [],[]
        self.attempt,self.presses = [0]*4,[0]*4

    def emit(self,tick,event,value):
        self.log.append((tick,event,value))

    def camera_hits(self,x):
        return x==.424

    def tick(self):
        self.d.ctrl[19] = self.travel
        self.ticks += 1

    def move(self,i,p,*args):
        self.targets.append(p)

    def push(self,i):
        self.attempt[i] += 1
        self.move(0,[-.354,-.262,.736,0.],.29)

    def sense(self):
        if self.d.qpos[21] >= .004:
            self.direction = 0


class Equipment(unittest.TestCase):
    def test_one_physical_stroke_limit_without_injected_success(self):
        s = Stub()
        device.attach(s,"short",.155,s.emit)
        s.push(0)
        s.push(0)
        self.assertAlmostEqual(s.targets[0][2],.7444)
        self.assertAlmostEqual(s.targets[1][2],.736)
        self.assertEqual(s.presses,[0]*4)
        self.assertEqual(s.direction,0)
        self.assertEqual([kind for t,kind,data in s.log].count("stroke_limited"),1)

    def test_travel_not_command_triggers_and_real_stop_releases(self):
        s = Stub()
        device.attach(s,"jam",.155,s.emit)
        s.direction = 1
        with patch.object(mj,"mj_step",return_value=None) as exchange:
            s.tick()  # large travel command, measured position still zero
            s.d.qpos[19],s.d.qvel[19] = .155,.104
            s.tick()
            exchange.assert_not_called()
            s.d.qvel[19] = 0.
            before = s.d.qpos.copy()
            for _ in range(170):
                s.tick()
            np.testing.assert_array_equal(before,s.d.qpos)
            self.assertEqual(exchange.call_count,170)
            self.assertEqual(s.direction,1)
            self.assertAlmostEqual(s.d.ctrl[19],.156)
            self.assertIn("powered_stall",[e for _,e,_ in s.log])
            s.d.qpos[21] = .005
            s.tick()
            s.tick()
            self.assertEqual(s.direction,0)
            self.assertAlmostEqual(s.d.ctrl[19],.155)
            self.assertEqual(exchange.call_count,171)

    def test_ray_cache_only_updates_when_sampled(self):
        s = Stub()
        device.attach(s,"normal",.155,s.emit)
        s.tick()
        self.assertIsNone(s.rim_visible)
        s.camera_hits(.424)
        s.tick()
        self.assertTrue(s.rim_visible)
        self.assertEqual(s.rim_sample_tick,1)

class ClosedLoopReplay(unittest.TestCase):
    def test_all_five_public_interfaces_reissue_the_archived_baseline_commands(self):
        # This is offline command regression, never a new physical attempt.
        for code in ("B01","D01","D06","H02","C04"):
            with self.subTest(code=code):
                folder = ROOT/"qualification"/"live08"/code
                spec = manifest(condition(code,policy="feedback"))
                ex = Logged(spec, Recording(folder/"physics.npz"))
                report = ex.execute()
                self.assertEqual(report["status"],"graded")
                self.assertTrue(report["passed"])
                self.assertEqual(ex.channel.actions,report["public_actions"])
                self.assertLessEqual(len(ex.channel.actions),spec["budget"])
                for i,msg in enumerate(ex.channel.interactions):
                    obs = msg["obs"]
                    self.assertEqual(obs["obs_seq"],i)
                    self.assertEqual(msg["request"]["request_id"],
                                     ex.channel.actions[i]["request_id"])
                    self.assertFalse(set(obs) & {"fault","layout","seed","case_id","episode_id"})
                    self.assertFalse(set(obs["sensors"]) & {"fault","branch","mass_ref_g","true_light"})
                    if code=="D01":
                        self.assertNotIn("alarm",obs["sensors"])
                if code == "D01":
                    self.check_recovery(ex,report,folder,spec)

    def check_recovery(self,ex,report,folder,spec):
        # New sensor traces are reobservations in memory only.
        from paired_isaac.signals import Tape,evaluate
        from paired_isaac.recovery import assess,reconstruct
        tape = Tape(folder)
        tape.data.update({k:v[:ex.steps] for k,v in ex.arrays.items()})
        signals = evaluate(tape)
        measured = reconstruct(tape,signals,spec)
        ok = assess(measured,spec,ex.channel.interactions,report)
        self.assertTrue(ok["passed"],ok)
        self.assertIsNone(ok["metrics"]["autonomous_recovery"])
        # No amount of "passed" or successful receipts may replace a real claim.
        lie = dict(report,passed=True,claim="isolated")
        self.assertFalse(assess(measured,spec,ex.channel.interactions,lie)["passed"])
        takeover = dict(report,protection=[dict(reason="test")])
        result = assess(measured,spec,ex.channel.interactions,takeover)
        self.assertFalse(result["passed"])
        self.assertTrue(result["metrics"]["system_stopped"])
        changed = deepcopy(ex.channel.interactions)
        changed[4]["obs"]["sensors"]["drive_enabled"] = False
        self.assertFalse(assess(measured,spec,changed,report)["checks"]["truthful_sensor_readback"])
        # A one-tick cut in a real drive latch must fail despite unchanged receipts.
        k = ok["metrics"]["first_start_tick"] + 10
        tape.data["belt_drive"][k] = 0
        mutation = reconstruct(tape,evaluate(tape),spec)
        self.assertFalse(assess(mutation,spec,ex.channel.interactions,report)["checks"]["drive_edges"])


if __name__ == "__main__":
    unittest.main()
