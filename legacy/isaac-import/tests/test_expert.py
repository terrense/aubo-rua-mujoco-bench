"""CPU-only expert protocol regression tests. No physics is integrated here."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from factorybench import ROOT
from factorybench.expert import (CODES, Expert, Pipe, ProtocolError, Recording,
                                 State, engine, legacy_camera_enabled, replay, resolve)
from benchmark.mobile import navigation


class FirstCommand(BaseException):
    """Stop immediately at the first request, before returning any state."""


class Head:
    width = 6

    def exchange(self, tick, model, command):
        self.head = command.copy()
        raise FirstCommand


class ExpertInterface(unittest.TestCase):
    def test_all_tasks_request_the_full_first_command(self):
        widths = dict(A=16, B=16, C=20, D=20, E=8, F=16, G=8, H=16)
        self.assertEqual(len(CODES), 48)
        with patch.object(mj, "mj_step", side_effect=AssertionError("integrated")) as step, \
             patch.object(mj, "mj_forward", side_effect=AssertionError("live collision")) as forward:
            for code in CODES:
                with self.subTest(task=code):
                    head = Head()
                    live = Expert((code, 0, 1000), head)
                    with self.assertRaises(FirstCommand):
                        live.run()
                    self.assertIs(mj.mj_step, step)
                    self.assertIs(mj.mj_forward, forward)
                    channels = 16 if code == "G06" else widths[code[0]]
                    self.assertEqual(head.head.shape, (channels,))
                    self.assertEqual(live.model.nu, channels)
                    np.testing.assert_array_equal(live.live.qpos, live.case["start_qpos"])
                    self.assertFalse(live.live.qvel.any())
                    self.assertEqual(live.live.time, 0)
                    self.assertEqual(live.live.ncon, 0)
                    t0 = .002 if code[0] in "BF" else .02 if code[0] in "CD" else 0
                    self.assertEqual(t0, live.case["t0"])
                    if code == "D05":
                        self.assertAlmostEqual(head.head[19], .578)

    def test_reference_speed_is_local_to_selected_microphone_moves(self):
        class Monitor(Head):
            def exchange(self, *args):
                self.settings = (navigation.MAX_ACCEL, navigation.MAX_SPEED)
                return super().exchange(*args)
        normal = (navigation.MAX_ACCEL, navigation.MAX_SPEED)
        for code, seed, enable, active in (
                ("C01",1000,True,True), ("C06",1000,True,True), ("D01",1000,True,True),
                ("C01",1000,False,False), ("C01",1002,True,False), ("C02",1000,True,False),
                ("B01",1000,True,False)):
            with self.subTest(task=code, seed=seed, gentle=enable):
                monitor = Monitor()
                ex = Expert((code,0,seed),monitor,gentle=enable)
                self.assertIs(ex.gentle,active)
                with self.assertRaises(FirstCommand):
                    ex.run()
                self.assertEqual(monitor.settings,(.27,.40) if active else normal)
                self.assertEqual((navigation.MAX_ACCEL,navigation.MAX_SPEED),normal)

    def test_historical_camera_requires_replay_and_explicit_marker(self):
        with self.assertRaisesRegex(ProtocolError,"offline replay"):
            Expert(("B03",0,1000),Head(),legacy_camera=True)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"B03"
            marker = Path(tmp)/"legacy_camera.json"
            self.assertFalse(legacy_camera_enabled(folder))
            marker.write_text("{}",encoding="utf-8")
            with self.assertRaises(ProtocolError):
                legacy_camera_enabled(folder)
            marker.write_text('{"legacy_camera":true}',encoding="utf-8-sig")
            self.assertTrue(legacy_camera_enabled(folder))

    def test_brace_changes_only_left_lever_stance(self):
        for code in ("F01","F02"):
            key = (code,0,1000)
            q = np.asarray(resolve(*key)["start_qpos"])
            class Prefix:
                width = 6
                def __init__(self):
                    self.commands = []
                def exchange(self, tick, model, command):
                    self.commands.append(command.copy())
                    if tick == 300:
                        raise FirstCommand
                    return q,np.zeros(model.nv),np.empty((0,6))
            streams = []
            for enabled in (True, False):
                prefix = Prefix()
                live = Expert(key,prefix,brace=enabled)
                with self.assertRaises(FirstCommand):
                    live.run()
                streams.append(np.asarray(prefix.commands))
            np.testing.assert_allclose(streams[0][-1,6:8],.042)
            np.testing.assert_allclose(streams[1][-1,6:8],.007)
            np.testing.assert_array_equal(streams[0][:,:6],streams[1][:,:6])
            np.testing.assert_array_equal(streams[0][:,8:],streams[1][:,8:])
        for code in ("F03","F04","F05","F06","B01"):
            self.assertFalse(Expert((code,0,1000),Head(),brace=True).brace)

    def test_binary_roundtrip_and_contact_channels(self):
        key = ("B03", 0, 1000)
        m = engine(key[0]).model(*key)
        q = np.asarray(resolve(*key)["start_qpos"], "<f8")
        q[-7] += .04
        v = np.arange(m.nv, dtype="<f8")/50
        a = m.geom("i10H_jaw0_pad").id
        points = np.array([[a,m.ngeom-1,3.125,-.012,.04,.3],
                           [a,m.ngeom-1,1.,-.020,.04,.3]], dtype="<f8")
        packet = q.tobytes()+v.tobytes()+struct.pack("<H",2)+points.tobytes()
        out = io.BytesIO()
        ex = Expert(key, Pipe(io.BytesIO(packet), out))
        d = State(mj.MjData(m))
        ex.forward(m,d)
        d.ctrl[:] = np.arange(m.nu)
        ex.step(m,d)
        self.assertEqual(out.getvalue(), b"S"+np.arange(m.nu,dtype="<f8").tobytes())
        np.testing.assert_array_equal(d.qpos, q)
        np.testing.assert_array_equal(d.qvel, v)
        np.testing.assert_allclose(d.body("payload").xpos, q[-7:-4])
        self.assertEqual(d.time,.002)
        self.assertEqual(d.ncon,2)
        np.testing.assert_array_equal(d.contact.geom,points[:,:2])
        np.testing.assert_array_equal(d.contact.pos,points[:,3:])
        f = np.ones(6)
        ex.contact_force(m,d,0,f)
        np.testing.assert_array_equal(f,[3.125,0,0,0,0,0])
        ex.contact_force(m,d,1,f)
        np.testing.assert_array_equal(f,[1,0,0,0,0,0])

    def test_conveyor_scanner_reads_geometry_from_returned_pose(self):
        key = ("D03", 0, 1000)
        m = engine(key[0]).model(*key)
        q = np.array(resolve(*key)["start_qpos"],dtype="<f8")
        q[-7:-4] = [-.116, 0., .71]
        packet = q.tobytes()+bytes(m.nv*8+2)
        ex = Expert(key, Pipe(io.BytesIO(packet),io.BytesIO()))
        d = State(mj.MjData(m))
        ex.forward(m,d)
        ex.step(m,d)
        hit = np.array([-1],dtype=np.int32)
        dist = ex.scan(m,d,np.array([-.116,0.,.765]),np.array([0.,0.,-1.]),
                       np.array([1,1,0,1,1,1],dtype=np.uint8),1,-1,hit)
        self.assertGreater(dist,0)
        self.assertEqual(m.geom_bodyid[hit[0]],m.body("payload").id)
        self.assertEqual(ex.rays,1)

    def test_overhead_frustum_is_available_before_the_first_pick(self):
        # With a zero camera matrix, baseline.detect rejects the entire image
        # and the original interlock ends the task at tick 215 before pickup.
        for code in ("B03","B04","B05","B06"):
            with self.subTest(task=code):
                key = (code,0,1000)
                q = np.asarray(resolve(*key)["start_qpos"])
                class Prefix:
                    width = 6
                    def exchange(self, tick, model, command):
                        if tick == 215:
                            self.delta = abs(command-self.last).max()
                            raise FirstCommand
                        self.last = command.copy()
                        return q, np.zeros(model.nv), np.empty((0,6))
                prefix = Prefix()
                ex = Expert(key,prefix)
                with self.assertRaises(FirstCommand):
                    ex.run()
                cam = ex.live.camera("overhead")
                np.testing.assert_allclose(cam.xmat.reshape(3,3).T @ cam.xmat.reshape(3,3), np.eye(3))
                self.assertGreater(cam.xpos[2], q[-5])
                self.assertGreater(prefix.delta,0.)

    def test_invalid_points_and_truncation_are_protocol_errors(self):
        key = ("B01", 0, 1000)
        m = engine(key[0]).model(*key)
        header = np.array(resolve(*key)["start_qpos"],"<f8").tobytes() + bytes(8*m.nv)
        for point in (b"",*[struct.pack("<6d",a,b,force,0.,0.,0.) for a,b,force in
                            [(1,m.ngeom,1),(1,1,1),(0,1,-.1),(1,2,float("nan")),(1.5,2,1)]]):
            with self.subTest(point=point):
                ex = Expert(key,Pipe(io.BytesIO(header+b"\x01\x00"+point),io.BytesIO()))
                d = State(mj.MjData(m))
                ex.forward(m,d)
                with self.assertRaises(ProtocolError):
                    ex.step(m,d)
                self.assertEqual(ex.steps,0)
                with self.assertRaises(ProtocolError):
                    ex.step(m,d)


class Reproduction(unittest.TestCase):
    def capture(self, code, folder):
        """Synthetically fixed poses and no contacts. Never a qualifying run."""
        key = (code,0,1000)
        m = engine(code).model(*key)
        q = np.asarray(resolve(*key)["start_qpos"],dtype="<f8")
        v = np.zeros(m.nv,dtype="<f8")
        packet = q.tobytes()+v.tobytes()+b"\x00\x00"
        cmd = [sys.executable,"-B","-u","-m","factorybench.expert","--task",code,
               "--out",str(folder),"--contact-xyz"]
        p = subprocess.run(cmd, cwd=ROOT, input=packet*2500, capture_output=True, timeout=45)
        expected = json.loads((folder/"expert.json").read_bytes())
        self.assertFalse(expected["passed"])
        n = expected["steps"]
        self.assertTrue(0 < n < 2500)
        command = np.dtype([("token","S1"),("ctrl","<f8",(m.nu,))])
        output = np.frombuffer(p.stdout[:-1],dtype=command)
        self.assertEqual(len(output),n)
        self.assertTrue(np.all(output["token"] == b"S"))
        self.assertEqual(p.stdout[-1:],b"E" if code == "B01" else b"F")
        self.assertEqual(p.returncode,0 if code == "B01" else 1)
        tape = dict(q=np.tile(q,(n,1)),v=np.tile(v,(n,1)),
                    ctrl=output["ctrl"].copy(),contacts=np.empty((0,7)))
        np.savez(folder/"physics.npz",**tape)
        return expected, tape

    def test_failed_grasp_is_graded_and_reconstructible(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            report, tape = self.capture("B01",folder)
            self.assertEqual(report["status"],"graded")
            self.assertGreater(report["planning_queries"],0)
            self.assertFalse(all(report["checks"].values()))
            self.assertEqual(replay(folder),report)
            # Even a change to one recorded velocity must change the transcript.
            tape["v"][0,0] += .00001
            np.savez(folder/"physics.npz",**tape)
            with self.assertRaisesRegex(ProtocolError,"replay mismatch"):
                replay(folder)
            tape["ctrl"][0,0] += .00001
            np.savez(folder/"physics.npz",**tape)
            with self.assertRaises(ProtocolError), redirect_stderr(io.StringIO()):
                replay(folder)

    def test_controller_abort_replays_the_same_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            report, tape = self.capture("D03",folder)
            self.assertEqual(report["status"],"expert_error")
            self.assertIn("carrier load",report["error"])
            with redirect_stderr(io.StringIO()):
                self.assertEqual(replay(folder),report)
            tape["contacts"] = np.array([[len(tape["q"]),0,1,0,0,0,0.]])
            np.savez(folder/"physics.npz",**tape)
            with self.assertRaisesRegex(ProtocolError,"contact ticks"):
                Recording(folder/"physics.npz")

    def test_rejects_extra_or_missing_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"physics.npz"
            np.savez(path,q=np.zeros((1,4)),v=np.zeros((1,3)),
                     ctrl=np.zeros((1,1)),contacts=np.empty((0,7)))
            recording = Recording(path)
            with self.assertRaisesRegex(ProtocolError,"surplus"):
                recording.complete(0)
            with self.assertRaisesRegex(ProtocolError,"missing recorded step"):
                recording.exchange(1,None,np.zeros(1))


if __name__ == "__main__":
    unittest.main()
