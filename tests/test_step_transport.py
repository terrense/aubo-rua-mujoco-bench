from types import SimpleNamespace
import unittest
import numpy as np

from paired_isaac.gpu import upload
from paired_isaac.plans import manifest
from paired_isaac.readiness import probe_spec,verify_station
from paired_isaac.transport import TargetCache,verify_targets
from paired_isaac.roll_gate import Approach,MARGIN


class Device(np.ndarray):
    def view(self,shape):
        return self.reshape(shape)


class DriveTest(unittest.TestCase):
    def setUp(self):
        self.calls=[]
        def group(n):
            methods=SimpleNamespace(
                set_dof_position_targets=lambda x,idx:self.calls.append((n,0,x.copy())),
                set_dof_velocity_targets=lambda x,idx:self.calls.append((n,1,x.copy())))
            return SimpleNamespace(view=methods,ix=[0],rows=np.array([[0]]),
                                   col=np.array([[n]]),base=np.array([[2.]]))
        self.groups=[group(0),group(1)]
        self.cmd=np.array([[[3.,4.]],[[1.,1.]]])
        self.torque=np.array([[.01,0.,.02]])
        self.cache=TargetCache()
        self.transfers=0

    def send(self,torque):
        def fake(x):
            self.transfers+=1
            return x.view(Device)
        return upload(self.groups,self.cmd,torque,fake,self.cache)

    def test_first_tick_and_reset_all_writes(self):
        for _ in range(2):
            self.cache=TargetCache()
            self.calls.clear()
            self.send(None)
            self.assertEqual([(i,j) for i,j,_ in self.calls],[(0,0),(0,1),(1,0),(1,1)])
            self.assertEqual(self.calls[0][2].item(),1.)
            self.assertEqual(self.calls[2][2].item(),2.)
            self.assertEqual(self.cache.writes,4)
        self.send(None)
        self.assertEqual(self.transfers,2)
        self.assertEqual(self.cache.reused,4)

    def test_bitwise_after_base_and_single_axis(self):
        self.send(None)
        self.cmd[0,0,0]+=2.**-23
        self.send(None)
        self.assertEqual(len(self.calls),5)
        self.assertEqual(self.calls[-1][:2],(0,0))
        self.assertEqual(self.calls[-1][2].item(),1.+2.**-23)
        self.cmd[1,0,1]=-0.
        self.send(None)
        self.cmd[1,0,1]=0.
        self.send(None)
        self.assertEqual(len(self.calls),7)
        self.assertEqual(self.calls[-1][:2],(1,1))
        self.assertFalse(np.signbit(self.calls[-1][2].item()))

    def test_torques_are_never_cached(self):
        for tau in (self.torque,self.torque,0.*self.torque,-self.torque):
            result=self.send(tau)
            np.testing.assert_array_equal(result,tau.astype("f"))
        self.assertEqual(self.transfers,4)
        self.assertEqual(len(self.calls),4)

    def test_dropped_target_fails_probe(self):
        class Host:
            def cpu(self):return self
            def numpy(self):return np.zeros((1,1))
        self.groups[0].view=SimpleNamespace(get_dof_position_targets=Host,get_dof_velocity_targets=Host)
        with self.assertRaises(RuntimeError):
            verify_targets(self.groups,self.cmd)


class StationTest(unittest.TestCase):
    def test_no_next_control_means_no_recorded_guard_or_torque(self):
        gate=Approach.__new__(Approach)
        gate.frames=[]
        gate.clearances=[]
        gate.rows=np.arange(3)
        gate.offset=np.zeros(3)
        gate.band=np.zeros((1,2,3))
        gate.pad=np.zeros((2,2,3))
        tf=np.zeros((3,7))
        tf[:,6]=1.
        tf[1:,0]=MARGIN
        tau=np.ones(3)
        observation=gate.measure(tf)
        self.assertEqual(len(gate.frames),0)
        np.testing.assert_array_equal(tau,np.ones(3))
        gate.commit(observation,tau)
        self.assertEqual(gate.clearances,[MARGIN])
        np.testing.assert_array_equal(tau,np.zeros(3))
        tf[1:,0]+=1.e-7
        tau[:]=1.
        gate.before_step(tf,tau)
        np.testing.assert_array_equal(tau,np.ones(3))
        self.assertEqual(gate.arrays()["roll_blocked"].tolist(),[True,False])

    def test_reject_different_physics_and_profile_runs(self):
        s=manifest(probe_spec("quarter",5))
        b=dict(probe=0,timing_probe_ticks=0,tasks=["D01"],gpu="device",episode_ids=[s["episode_id"]],
               dt_s=.002,device="cuda:0",pipeline=True,dynamics=True,broadphase="GPU",
               gentle=True,soft_tip=True,compliant=True,shape="round")
        t=dict(samples=[dict(gpu="device")])
        verify_station("quarter",s,b,t)
        for field,value in dict(soft_tip=False,compliant=False,offset=[2,0,0],trigger=.2,delay_ms=23).items():
            with self.assertRaises(ValueError):
                verify_station("quarter",dict(s,**{field:value}),b,t)
        for field,value in dict(device="cpu",probe=32,dt_s=.004,shape="source",pipeline=False,
                                broadphase="MBP",gpu="different",dynamics=False).items():
            with self.assertRaises(ValueError):
                verify_station("quarter",s,dict(b,**{field:value}),t)
