"""CPU-only FK, provenance, camera and RGB-pipe checks. No Kit or GPU."""
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from factorybench import film
from factorybench.compile import build, convert
from factorybench.reference import engine


class OfflineFilm(unittest.TestCase):
    def test_sampling(self):
        self.assertEqual(film.sample_indices(101,10), [0,50,100])
        for fps in (1, 10, 24, 30, 59, 120, 500):
            ticks = np.asarray(film.sample_indices(12345,fps))
            self.assertTrue(np.all(np.diff(ticks) > 0))
            self.assertLess(ticks[-1],12345)
            self.assertLessEqual(abs((ticks+1)*.002 - np.arange(len(ticks))/fps).max(),.0020001)
        for n, fps in ((0,10),(100,0),(100,501)):
            with self.assertRaises(ValueError):
                film.sample_indices(n,fps)

    def test_body_frames_and_single_arm(self):
        with patch("mujoco.mj_step",side_effect=AssertionError("unexpected simulation")):
            for code in ("B01","D01","E01","G01"):
                scene,_ = build((code,0,1000))
                model = engine(code).model(code,0,1000)
                q = np.tile(scene["qpos"],(36,1))
                q[1:,0] += .1
                pose = film.sample_poses(model,q,[0,1,2])
                np.testing.assert_allclose(pose[0,:,:3],[b["xyz"] for b in scene["bodies"]])
                np.testing.assert_allclose(pose[0,:,3:],[b["quat"] for b in scene["bodies"]])
                self.assertGreater(abs(pose[1]-pose[0]).max(),.005)
                np.testing.assert_array_equal(pose[2],pose[1])
                shots = film.camera_plan(scene,pose,10)
                for view in film.VIEWS:
                    self.assertEqual(shots[view].shape,(3,7))
                    self.assertTrue(np.isfinite(shots[view]).all())

    def test_bad_trajectory(self):
        s,_ = build(("B01",0,1000))
        model = engine("B01").model("B01",0,1000)
        q = np.array([s["qpos"]])
        with self.assertRaisesRegex(ValueError,"invalid q"):
            film.sample_poses(model,q[:,:4],[0])
        q[0,-4:] = 0
        with self.assertRaisesRegex(ValueError,"quaternion"):
            film.sample_poses(model,q,[0])
        q[0,0] = np.nan
        with self.assertRaisesRegex(ValueError,"invalid q"):
            film.sample_poses(model,q,[0])

    def test_link_mesh_groups(self):
        s,_=build(("B01",0,1000))
        with np.load(film.LINKS,allow_pickle=False) as z:
            keys = [film.arm_mesh(g) for b in s["bodies"] for g in b["geoms"] if film.arm_mesh(g)]
            self.assertEqual(len(set(keys)),14)
            for k in keys:
                self.assertEqual(z[k+"v0"].shape[1],6)

    def test_pipeline_and_bad_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            pack=root/"pack"
            (pack/"meshes").mkdir(parents=True)
            item=convert((("B01",0,1000),pack))
            film.save(pack/"manifest.json",dict(format="rua-factorybench/paired-0.2",
                                                audit_only=False,starts=[item]))
            work=root/"run/B01"
            work.mkdir(parents=True)
            init=film.read(pack/"B01-L0-1000.json")
            q=np.tile(init["qpos"],(124,1))
            np.savez(work/"physics.npz",q=q)
            film.save(work/"input.json",dict(case_id=item["case_id"],sha256=item["sha256"]))
            a=SimpleNamespace(pack=pack,run=work.parent,out=root/"out",tasks=["B01"],
                              width=640,fps=10,views=["cut"])
            a.out.mkdir()
            film.prepare(a)
            dest=a.out/"B01"
            with np.load(dest/"poses.npz",allow_pickle=False) as z:
                np.testing.assert_array_equal(z["indices"],[0,50,100])
            info = film.read(dest/"source.json")
            self.assertEqual(info["physics_sha256"],film.digest(work/"physics.npz"))
            self.assertIsNone(info["task_grade"])
            # Exercise only the encoder with trivial color bars at known timestamps.
            data=np.zeros((3,360,640,3),dtype=np.uint8)
            data[:,60:240,160:480,1]=170
            with patch.object(sys,"stdin",SimpleNamespace(buffer=io.BytesIO(data.tobytes()))):
                film.encoder(dest,"cut")
            self.assertGreater((dest/"film.mp4").stat().st_size,500)
            self.assertGreater((dest/"frame.png").stat().st_size,500)
            (work/"input.json").write_bytes(json.dumps(
                dict(case_id="D01/L0-1000",sha256=item["sha256"])).encode())
            with self.assertRaisesRegex(ValueError,"mismatched simulation input"):
                film.prepare(a)


if __name__=="__main__":
    unittest.main()
