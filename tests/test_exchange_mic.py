"""Offline pulse, sign, quaternion, fixture and ablation regressions."""
import unittest
import numpy as np
from paired_isaac.mic import work, gate, fixture, contrasts, sample_pose, _longest


class MicrophoneTest(unittest.TestCase):
    def setUp(self):
        self.identity = np.array([1.,0.,0.,0.])
        self.q = np.tile(self.identity,(4,1))
        self.omega = np.tile([1.,0.,0.],(4,1))
        self.load = np.array([1.,0.,0.])
        self.roll = np.column_stack([self.load,np.zeros((3,3)),self.omega[1:]])
        self.roll[1,1] = -.0025

    def audit(self):
        return work(self.q,self.omega,self.roll,self.load,.0025,.0001)

    def test_correct_previous_tick_and_mutations(self):
        valid = self.audit()
        self.assertEqual(valid["torque_ticks"],1)
        self.assertEqual(valid["carryover_after_unloading_ticks"],1)
        self.assertEqual(valid["sample_positive_count"],0)
        ref = self.roll.copy()
        for dt in (1,-1):
            self.roll[:,1] = np.roll(ref[:,1],dt)
            with self.assertRaises(ValueError):
                self.audit()
        self.roll = ref.copy()
        self.roll[:,1] *= -1
        with self.assertRaises(ValueError):
            self.audit()
        self.roll = ref.copy()
        self.roll[2,0] = 1.
        with self.assertRaises(ValueError):
            self.audit()

    def test_sign_alias_and_positive_pose_work(self):
        self.q[2] = [np.cos(.002),-np.sin(.002),0.,0.]
        self.assertGreater(self.audit()["pose"]["net_J"],0)
        self.assertEqual(self.audit()["sample_positive_count"],0)
        self.assertEqual(self.audit()["pose"]["positive_intervals"],1)
        self.q[2] *= -1.
        self.assertAlmostEqual(self.audit()["pose"]["net_J"],1e-5)

    def test_contact_gate(self):
        scene = dict(bodies=[dict(name=n,geoms=[dict(id=i,name=g)]) for i,(n,g) in enumerate(
            (("payload","part"),("world","table_B"),("jaw","i10H_jaw0_pad"),("jaw","i10H_jaw1_pad")))])
        c = np.array([[0,0,1,2,0,0,0],[1,0,1,5,0,0,0],[1,2,0,1,0,0,0],[1,0,3,2,0,0,0],
                      [2,1,0,4,0,0,0]],float)
        d = np.zeros((5,6))
        d[:,2] = [1,-1,0,0,.94]
        load,held,masks = gate(scene,3,c,d)
        np.testing.assert_allclose(load,[2,0,0])
        self.assertEqual(held.tolist(),[False,True,False])
        self.assertEqual(_longest(masks["i10H"]),(1,2))
        self.assertEqual(_longest(masks["table_B"]),(0,1))
        c[0,2] = 255
        with self.assertRaises(ValueError):
            gate(scene,3,c,d)

    def test_sample_and_segments(self):
        p = np.arange(12).reshape(4,3)
        x = sample_pose(p,self.q,p[0],self.identity,self.omega,3)
        self.assertEqual(x["time_s"],.006)
        self.assertEqual(x["xyz_m"],[9,10,11])
        self.assertFalse(sample_pose(p,self.q,p[0],self.identity,self.omega,4)["available"])
        self.assertEqual(_longest([True,False,True,True]),(2,4))

    def test_fixture_readback(self):
        scene = dict(code="F02",bodies=[dict(name="spring_lid",
                    joints=[dict(q_index=0,kind="angular")],geoms=[dict(name="lever",id=1)])])
        q = np.array([[0.],[.2],[.01]])
        c = np.array([[0,1,2,4,0,0,0],[0,3,1,2,0,0,0],[1,4,3,1000,0,0,0]])
        measured = fixture(scene,q,c)["spring_lid"]
        self.assertEqual(measured["max_abs_change"],.2)
        self.assertEqual(measured["peak_sum_normal_magnitudes_N"],6)
        self.assertEqual(measured["sampled_contact_ticks"],1)

    def test_confounding_not_hidden(self):
        def rec(variant,pos,lever):
            return dict(state="verified_trace",stations=2,offset_m=pos,run="test",batch="batch",
                        physics_sha256="7"*64,spec=dict(code="B01",source_case_id="B01/L0-1000",
                        shape=variant,lever_m=lever,episode_id=variant))
        a,b,c = rec("source",[0,0,0],0),rec("round",[8,0,0],0),rec("round",[8,0,0],.0025)
        pairs = contrasts([a,b,c])
        self.assertEqual([r["factor"] for r in pairs],["shape","lever_m"])
        self.assertEqual([r["same_station_position_and_count"] for r in pairs],[False,True])
