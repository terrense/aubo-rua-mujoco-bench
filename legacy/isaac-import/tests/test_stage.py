import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from factorybench import ROOT
from factorybench.compile import build, convert
from factorybench.passive import resist, cart_lever
from factorybench.reference import mark, invalidate
from factorybench.reset import read
from factorybench.review import summarize


class PortTests(unittest.TestCase):
    def test_compiler_never_integrates(self):
        with patch("mujoco.mj_step",side_effect=AssertionError("unexpected dynamics")):
            s,meshes=build(("B01",0,1000))
        self.assertAlmostEqual(s["bodies"][-1]["mass"],.062)
        self.assertEqual(s["bodies"][-1]["joints"][0]["kind"],"free")
        self.assertAlmostEqual(cart_lever(s),.0025)
        self.assertGreater(len(meshes),14)

    def test_distinct_bases(self):
        a,_=build(("B01",0,1000))
        b,_=build(("B01",1,1010))
        self.assertNotEqual(a["bodies"][1]["xyz"],b["bodies"][1]["xyz"])

    def test_state_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"meshes").mkdir()
            data=convert((("D01",0,1000),root))
            info=dict(format="rua-factorybench/paired-0.2",audit_only=False,starts=[data])
            (root/"manifest.json").write_text(json.dumps(info))
            s,=read(root)
            s["qpos"][0]+=.01
            (root/"D01-L0-1000.json").write_text(json.dumps(s))
            with self.assertRaisesRegex(ValueError,"digest"):
                list(read(root))

    def test_no_unauthorized_energy(self):
        w=np.random.default_rng(2).normal(size=(100,3))
        f=np.linspace(-2,1,100)
        cap=np.maximum(f,0.)*.0025
        torque=resist(w,f,.0025,8.7e-6,.002)
        self.assertTrue(np.all((w*torque).sum(1)<=0))
        self.assertTrue(np.all(np.linalg.norm(torque,axis=1)<=cap+1e-12))
        self.assertFalse(torque[f<=0].any())
        self.assertFalse(torque[:,2].any())

    def test_reject_fake_torque(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            original=ROOT/"evidence/resets/L0"
            shutil.copyfile(original/"backend.json",folder/"backend.json")
            with np.load(original/"trace.npz") as z:
                data=dict(z)
            data["torque"][3,1,0]=.1
            np.savez(folder/"trace.npz",**data)
            with self.assertRaisesRegex(ValueError,"torque"):
                summarize(folder)

    def test_reject_unobserved_release(self):
        import gzip
        row=next(r for r in json.loads(gzip.decompress((ROOT/"evidence/source.json.gz").read_bytes()))
                 if r["code"]=="B01")
        e=row["evidence"]
        self.assertTrue(all(mark("B01",e).values()))
        invalidate("B01",e)
        self.assertFalse(all(mark("B01",e).values()))

    def test_never_assign_success_to_settling(self):
        self.assertIsNone(summarize(ROOT/"evidence/resets/L0")["task_grade"])

