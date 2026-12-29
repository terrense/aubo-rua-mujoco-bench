"""CPU-only regression tests. Synthetic samples are checks, never trials."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import baselines
import control
from evidence import digest, plan, write
from interface import ACTIONS, SKILLS, obs, sha, wire
from phase_guard import Guard
from plant import Disturbance
import replay
import rig
import rolling
from skills import Library, locate
import verify


class Geometry(unittest.TestCase):
    def test_urdf_and_collision_assets(self):
        source = json.loads((rig.DATA/"sources.json").read_bytes())
        with np.load(rig.DATA/"links.npz", allow_pickle=False) as meshes:
            for i,name in enumerate(rig.NAMES):
                filename = f"aubo_{name}.urdf"
                self.assertEqual(source[filename], digest(rig.DATA/filename))
                for link in range(7):
                    points = meshes[f"a{i}l{link}c"]
                    self.assertGreater(points.size, 0)
                    self.assertTrue(np.isfinite(points).all())
                for link in range(9):
                    mass, _, inertia, _ = rig._mass(i,link)
                    self.assertGreater(mass, 0.)
                    self.assertTrue(np.all(inertia > 0))

    def test_reference_against_urdf_frames(self):
        ref = control.Reference(gaps=(.0231,.0126))
        for i in (0,1):
            tcp = control.fk(i,ref.q[:,i].astype(float))
            np.testing.assert_allclose(tcp,ref.cart[:,i],rtol=0,atol=5e-7)
            self.assertTrue(np.all(np.abs(ref.v[:,i]) < rig.params(i)[:,3]))
            for k in (0,980,2860,3880,4080,5580,7160,8293):
                fingers = rig.fk(i,ref.q[k,i])[-2:]
                midpoint = np.mean([p+rot@[0,0,rig.TIP] for p,rot in fingers],axis=0)
                np.testing.assert_allclose(midpoint, ref.cart[k,i,:3],rtol=0,atol=5e-7)

    def test_checked_depth_templates(self):
        calib = json.loads((rig.DATA/"camera.json").read_bytes())
        for name in ("mic","probe"):
            depth = (rig.DATA/(name+"-depth.png")).read_bytes()
            self.assertEqual(locate(name,(None,depth,calib["K"]))["y_m"],0)
            with patch("skills.decode",return_value=np.zeros((480,640))):
                with self.assertRaisesRegex(ValueError,"tray_missing"):
                    locate(name,(None,depth,calib["K"]))

    def test_rolling_cannot_supply_instantaneous_power(self):
        rng = np.random.default_rng(823)
        tf = rng.normal(size=(512,7))
        tf[:,3:] /= np.linalg.norm(tf[:,3:],axis=1)[:,None]
        v = rng.normal(size=(512,6))
        force,tau,_ = rolling.wrench(tf,v,np.ones(512),.002)
        power = np.sum(v*np.c_[force,tau],axis=1)
        self.assertLessEqual(power.max(),1e-9)
        self.assertLess(power.min(),0.)
        f,t,_ = rolling.wrench(tf,v,0.,.002)
        self.assertFalse(f.any() or t.any())


class Interface(unittest.TestCase):
    def test_jsonl_no_privileged_fields(self):
        msg = obs("mic",control.q0,np.zeros((2,8)),np.zeros(4),[],(b"A",b"B",np.eye(3).tolist()))
        self.assertEqual(set(msg),{"request_id","instruction","q","qd","history",
                                  "load_N","rgb_png","depth_mm_png","K"})
        self.assertEqual(len(msg["q"]),16)
        raw = wire(msg)
        response = subprocess.run([sys.executable,"-B",str(HERE/"baselines.py"),"feedback"],
                                  input=raw+b"\n",stdout=subprocess.PIPE,check=True)
        reply = json.loads(response.stdout)
        self.assertEqual(reply["action"],"pick")
        self.assertEqual(reply["evidence"]["input_sha256"],sha(raw))
        self.assertEqual(reply["request_id"],msg["request_id"])

    def test_transport_and_persistent_worker(self):
        from run import serve
        from transport import Process
        with tempfile.TemporaryDirectory(dir=HERE) as tmp, patch("tempfile.tempdir",tmp):
            folder = Path(tmp)
            worker = Process([Path(sys.executable), "-B", "-u", HERE/"baselines.py", "fixed"], 30, folder)
            try:
                for i in (0,1):
                    msg = obs("mic",control.q0,np.zeros((2,8)),np.zeros(4),
                              list(SKILLS[:i]),(b"A",b"B",np.eye(3).tolist()))
                    path = folder/(msg["request_id"]+".input")
                    path.write_bytes(wire(msg))
                    serve(path,worker)
                    result = json.loads(path.with_suffix(".output").read_bytes())
                    self.assertEqual(result["response"], baselines.answer(wire(msg),"fixed"))
            finally:
                worker.close()

    def test_different_actions_after_missed_closure(self):
        self.assertEqual(tuple(ACTIONS),tuple(SKILLS)+("abort",))
        for n,load in ((1,[0.,0.,0.,0.]),(4,[3.,3.,0.,0.])):
            msg = dict(history=list(SKILLS[:n]),load_N=load)
            self.assertEqual(baselines.decide(msg,"fixed"),SKILLS[n])
            self.assertEqual(baselines.decide(msg,"feedback"),SKILLS[n-1])
            msg["history"].append(SKILLS[n-1])
            self.assertEqual(baselines.decide(msg,"feedback"),SKILLS[n])

    def test_plan_bounds(self):
        self.assertEqual(plan("probe","bay2","retry","fixed")["y_mm"],30.)
        with self.assertRaises(ValueError):
            plan("mic","bay1","miss","fixed",float("nan"))
        with self.assertRaises(ValueError):
            plan("mic","bay1","slip","fixed",0.,2.01)


class Faults(unittest.TestCase):
    @staticmethod
    def miss_fixture(side, force=0.):
        k = (980,4080)[side]
        mode = ("retry","miss")[side]
        params = plan("mic","bay1",mode,"feedback")
        lib = Library("mic")
        lib.reference = control.Reference(gaps=(.0231,.0126))
        lib.last = lib.reference.q[k].copy()
        lib.history = list(SKILLS[:(1,4)[side]])
        lib.last[side,6:] = params["settings"]["gap_m"]
        guard = Guard()
        q = lib.last.copy()
        if side:
            q[0,6:] = guard.nominal[0]
        load = np.full((2,2),3.)
        load[side] = force
        stationary = np.zeros_like(q)
        for _ in range(20):
            guard._history.append((q,stationary,lib.last,stationary,load))
        return lib,k,guard

    def test_reclose_requires_unloaded_window(self):
        for side in (0,1):
            lib,k,guard = self.miss_fixture(side,.2)
            action = lib.history[-1]
            self.assertEqual(lib.choose(action,k,None,guard),"retry_requires_confirmed_miss")
            self.assertIsNone(lib.retry_tick)

    def test_missing_retry_is_not_automatic(self):
        for side in (0,1):
            lib,k,guard = self.miss_fixture(side)
            reason = lib.choose(SKILLS[len(lib.history)],k,None,guard)
            self.assertEqual(reason,("empty_giver","empty_receiver")[side])
            self.assertIsNone(lib.retry_tick)

    def test_single_retry_no_extra_motion_budget(self):
        for side in (0,1):
            lib,k,guard = self.miss_fixture(side)
            action = lib.history[-1]
            self.assertEqual(lib.choose(action,k,None,guard),"")
            self.assertEqual((lib.retry_tick,lib.stop),(k,k+120))
            for tick in range(k+1,k+121):
                q,v = lib.sample(tick)
                np.testing.assert_array_equal(q[:,:6],lib.reference.q[tick,:,:6])
                self.assertLess(np.abs(v[:,6:]).max(),.36)
            np.testing.assert_array_equal(q,lib.reference.q[k+120])
            self.assertEqual(lib.choose(action,k+120,None,guard),"retry_exhausted")

    def test_stroke_limited_before_first_retry_only(self):
        for i,fault in enumerate(("retry","miss")):
            cfg = plan("mic","bay1",fault,"feedback")
            injector = Disturbance(cfg)
            cmd = control.q0.copy()
            cmd[i,6:] = (.0231,.0126)[i]
            v = np.zeros_like(cmd)
            v[i,6:] = -.15
            trial = SimpleNamespace(lib=SimpleNamespace(retry_tick=None), stop=None,
                                    targets=lambda k: (cmd.copy(),v.copy()))
            limited,_ = injector.step(100,trial)
            self.assertAlmostEqual(limited[i,6],cfg["settings"]["gap_m"],places=6)
            self.assertEqual(injector.event,100)
            trial.lib.retry_tick = 120
            restored,_ = injector.step(121,trial)
            np.testing.assert_array_equal(cmd,restored)

    def test_slip_counter_resets_without_solo_hold(self):
        cfg = plan("mic","bay1","slip","feedback")
        fault = Disturbance(cfg)
        q = control.q0.copy()
        load = np.array([[0.,0.],[3.,3.]])
        g = SimpleNamespace(phase="carry",_history=[(q,None,None,None,load)])
        trial = SimpleNamespace(guard=g,stop=None,targets=lambda k:(q,q))
        delay = cfg["settings"]["solo_samples"]
        for k in range(delay-1):
            fault.step(k,trial)
        load[1,0] = 1.
        fault.step(delay-1,trial)
        load[1,0] = 3.
        for k in range(delay,2*delay-1):
            fault.step(k,trial)
        self.assertIsNone(fault.event)
        fault.step(2*delay-1,trial)
        self.assertEqual(fault.event,2*delay-1)
        np.testing.assert_allclose(fault.cap(np.full(2,18.)),[.11,.11])

    def test_interlock_latches_after_three_weak_samples(self):
        g = Guard()
        q = control.q0.copy()
        q[1,6:] = g.nominal[1]
        load = np.array([[0.,0.],[1.9,3.]])
        for k in range(2):
            self.assertFalse(g._carrying(k,1,q,load))
        self.assertEqual(g._carrying(2,1,q,load),"tactile_force_loss")
        self.assertEqual(g.step(3,q,q,q,q,np.full((2,2),3.)),"tactile_force_loss")
        self.assertEqual(g.events[-1]["low_steps"],3)


class Evidence(unittest.TestCase):
    @staticmethod
    def sample(phase):
        left = phase in ("give","both")
        right = phase in ("take","both")
        dest = phase == "settle"
        surface = "destination" if dest else "air"
        return verify.Witness({"i10H":(left,left),"i5H":(right,right)},
                              surface,not dest,False,dest)

    def event_run(self, counts):
        judge = verify.ProcessJudge(verify.Binding(),"direct",.002,.18)
        for phase,n in zip(("give","both","take","settle"),counts):
            for _ in range(n):
                judge.observe(self.sample(phase))
        return judge

    def test_every_threshold_is_required(self):
        ticks = [50,40,50,250]
        self.assertTrue(self.event_run(ticks).grade(fixture_ok=True)["success"])
        for i in range(4):
            shortened = ticks[:]
            shortened[i] -= 1
            self.assertFalse(self.event_run(shortened).grade(fixture_ok=True)["success"])

    def test_late_loss_revokes_placement(self):
        judge = self.event_run((50,40,50,250))
        judge.observe(self.sample("lost"))
        self.assertFalse(judge.grade(fixture_ok=True)["milestones"]["placed"])

    def test_incomplete_tape_cannot_pass(self):
        with self.assertRaises(verify.InvalidEvidence):
            verify.grade(dict(tick=np.arange(8383)))

    @patch("replay.announce")
    def test_receipt_rejects_changed_inputs_before_replay(self, announce):
        with tempfile.TemporaryDirectory(dir=HERE) as name:
            folder = Path(name)
            write(folder/"run.json", {"a":"test"})
            with patch.object(replay,"review", return_value=dict(valid=True,success=False,cause="synthetic",
                              policy="fixed",fault="nominal",fault_tick=None,retry_tick=None,recovery=False)):
                saved = replay.seal(folder)
            (folder/"run.json").write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError,"capture evidence changed"):
                replay.replay(folder)
            with self.assertRaisesRegex(ValueError,"receipt digest mismatch"):
                replay.replay(folder,"0"*64)
            self.assertFalse(saved["success"])


if __name__ == "__main__":
    unittest.main()
