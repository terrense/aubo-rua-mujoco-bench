"""Post hoc controls exercise the exclusion predicate, never earn an episode."""
import unittest
from copy import deepcopy
from types import SimpleNamespace
import numpy as np

from factorybench.microphone import refine
from paired_isaac import ROOT
from paired_isaac.mic import gate, work
from paired_isaac.roll_gate import Approach, VERSION, active_names, bounds, clearance, MARGIN
from paired_isaac.roll_review import fk, review_gate
from paired_isaac.signals.core import Tape,scene_for


def replay(scene,qpos,shape,offset):
    calibrated=deepcopy(scene)
    assert refine(calibrated,shape)
    names=active_names(calibrated)
    t=SimpleNamespace(scene=calibrated,offset=np.array(offset),
                      rigid={b["id"]:b["id"] for b in calibrated["bodies"]})
    tool=Approach(t)
    jaws=fk(scene,qpos[:-1],names)
    tf=np.zeros((len(scene["bodies"]),7))
    for payload,fingers in zip(qpos[:-1,-7:],jaws,strict=True):
        frames=np.vstack([payload,fingers])
        frames[:,:3]+=offset
        tf[tool.rows]=frames[:,[0,1,2,4,5,6,3]]
        dummy=np.ones(3)
        tool.before_step(tf,dummy)
        assert dummy.sum()==(0. if tool.clearances[-1]<=.001010 else 3.)
    return tool.arrays()


class Reaction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t=Tape(ROOT/"qualification/live08/B01")
        load,pad,_=gate(t.scene,t.n,t.contacts,t.detail)
        ix=int(np.flatnonzero(pad)[0])
        cls.scene=t.scene
        cls.pre=t.q[ix-121:ix+10].copy()
        cls.touch=pad[ix-120:ix+10]
        cls.raw=t.data["roll"][ix-120:ix+10].copy()
        cls.case={"shape":"round"}
        data=replay(t.scene,cls.pre,"round",[16.,-6.,0.])
        data["roll"]=cls.raw.copy()
        data["roll"][data["roll_blocked"],1:4]=0.
        cls.z=data

    def review(self,z):
        return review_gate(self.scene,self.case,z,self.pre,self.touch,VERSION)

    def test_existing_first_contact_and_prediction(self):
        ix=int(np.flatnonzero(self.touch)[0])
        self.assertGreater(np.linalg.norm(self.raw[ix,1:4]),0.)
        blocked,rec=self.review(self.z)
        self.assertTrue(blocked[ix])
        self.assertFalse(blocked[0])
        self.assertEqual(rec["first_pad_tick"],ix)
        self.assertEqual(rec["torque_at_onset_ticks"],0)
        self.assertTrue(np.array_equal(self.raw[:,0],self.z["roll"][:,0]))

    def test_source_and_translation(self):
        a=replay(self.scene,self.pre,"source",[0.,0.,0.])
        b=replay(self.scene,self.pre,"source",[-16.,18.,0.])
        np.testing.assert_allclose(a["roll_clearance_m"],b["roll_clearance_m"],atol=1e-12,rtol=0.)
        self.assertTrue(np.array_equal(a["roll_blocked"],b["roll_blocked"]))
        self.assertTrue(a["roll_blocked"][self.touch].all())

    def test_old_record_does_not_claim_new_gate(self):
        blocked,report=review_gate(self.scene,self.case,{"roll":self.raw},self.pre,self.touch,None)
        self.assertIsNone(blocked)
        self.assertFalse(report["prestep_verified"])
        with self.assertRaises(ValueError):
            review_gate(self.scene,self.case,self.z,self.pre,self.touch,None)

    def test_missing_forged_and_delayed_channels(self):
        for name in ("roll_clearance_m","roll_jaws","roll_blocked","roll"):
            z=deepcopy(self.z)
            if name=="roll":
                z[name]=self.raw
            elif name=="roll_blocked":
                z[name]=np.roll(z[name],1)
            elif name=="roll_jaws":
                z[name][0,0,0]+=.001
            else:
                z[name][0]+=1.e-5
            with self.subTest(name=name),self.assertRaises(ValueError):
                self.review(z)
        with self.assertRaises(ValueError):
            self.review({"roll":self.raw})

    def test_no_future_load_and_zero_inside_gate(self):
        q=np.tile([1.,0.,0.,0.],(4,1))
        omega=np.tile([1.,0.,0.],(4,1))
        load=np.array([.6,.4,0.])
        tau=np.zeros((3,3))
        tau[1,0]=-.0015
        r=np.column_stack([load,tau,omega[1:]])
        blocked=np.array([False,False,True])
        a=work(q,omega,r,load,.0025,.001,blocked)
        self.assertEqual(a["inhibited_nonzero_ticks"],1)
        r[2,1]=1.e-14
        with self.assertRaises(ValueError):
            work(q,omega,r,load,.0025,.001,blocked)
        r[2,1]=0.
        r[1,1]=-.001
        with self.assertRaises(ValueError):
            work(q,omega,r,load,.0025,.001,blocked)

    def test_all_collider_vertices_covered(self):
        from factorybench.compile import build
        from factorybench.drift_review import rotate
        for code in ("B01","C01","C06","D01","D06"):
            scene,meshes=build((code,0,1000))
            for shape in ("source","round"):
                self.assertTrue(refine(scene,shape))
                boxes,_=bounds(scene)
                body=next(b for b in scene["bodies"] if b["name"]=="payload")
                shell=[g for g in body["geoms"] if any(g["mask"])]
                for geom,(center,half) in zip(shell,boxes,strict=True):
                    np.testing.assert_array_equal(center,geom["xyz"])
                    if geom["kind"]=="mesh":
                        v=meshes[geom["mesh"]][0]
                        payload_local=rotate(np.asarray(geom["quat"]),v)
                        self.assertLess(float((abs(payload_local)-half).max()),1e-8)
                    else:
                        np.testing.assert_allclose(half,geom["size"][0])

    def test_inclination_and_separating_axis(self):
        # Rotate both bodies 90 degrees about Y. The jaw sits 1 micrometre
        # either side of the specified pair margin along payload X.
        for turn in ([1.,0.,0.,0.],[2**-.5,0.,2**-.5,0.]):
            from factorybench.drift_review import rotate
            bands=np.array([[[0.,0.,0.],[.07,.022,.022]]])
            pad=np.array([[[0.,0.,0.],[.0125,.005,.0115]]])
            xyz=np.array([-8.,6.,.88])
            for sign in (-1,1):
                relative=np.array([.07+.0125+MARGIN+sign*1e-6,0.,0.])
                jaw_center=xyz+rotate(np.array(turn),relative)
                distance=clearance(np.r_[xyz,turn],np.r_[jaw_center,turn][None,:],bands,pad)
                self.assertEqual(distance<=MARGIN,sign<0)

    def test_inactive_fingers(self):
        scene=scene_for(("C01",0,1000))[0]
        self.assertEqual(active_names(scene),("i10H_jaw0","i10H_jaw1"))
        pose=np.array([scene["qpos"]]*3)
        self.assertEqual(replay(scene,pose,"round",[0.,0.,0.])["roll_jaws"].shape,(2,2,7))


if __name__=="__main__":
    unittest.main()
