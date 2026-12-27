"""Offline identity, geometry and independent MuJoCo checks for the 100 payloads."""
from hashlib import sha256
import json
import unittest

import mujoco
import numpy as np

from benchmark.factory.assets import ROOT, catalog, mesh, surface_mesh


class AssetTests(unittest.TestCase):
    def test_integrity(self):
        manifest = json.loads((ROOT / "provenance.json").read_bytes())["objects"]
        rows = catalog()
        self.assertEqual(100, len(rows))
        self.assertIn("018_microphone", {r["id"] for r in rows})
        for field in ("id", "shape_sha256", "source_glb", "glb_sha256"):
            self.assertEqual(100, len({r[field] for r in manifest}), field)
        self.assertEqual(100, len({r["id"].split("_", 1)[0] for r in manifest}))
        shapes = set()
        for row, source in zip(rows, manifest):
            key = source["id"]
            with self.subTest(object_id=key):
                self.assertEqual(row, {k: source[k] for k in row})
                self.assertTrue(.025 <= row["mass_kg"] <= .095)
                with np.load(ROOT / "shapes" / f"{key}.npz", allow_pickle=False) as arrays:
                    self.assertEqual({"collision_v", "collision_f", "surface_v", "surface_f"}, set(arrays))
                    data = b"".join(arrays[k].tobytes() for k in sorted(arrays))
                    self.assertEqual(source["shape_sha256"], sha256(data).hexdigest())
                for getter in (surface_mesh, mesh):
                    v, f = getter(key)
                    self.assertEqual(3, v.shape[1])
                    self.assertEqual(3, f.shape[1])
                    self.assertTrue(np.isfinite(v).all())
                    self.assertTrue(np.issubdtype(f.dtype, np.integer))
                    self.assertTrue(f.min() >= 0 and f.max() < len(v))
                    np.testing.assert_allclose(v.max(0), -v.min(0), atol=1e-8)
                    np.testing.assert_allclose(np.ptp(v, axis=0), source["bounds_m"], atol=1e-8)
                    self.assertAlmostEqual(.068, np.ptp(v, axis=0).max(), places=7)
                    a, b, c = v[f].transpose(1, 0, 2)
                    cross = np.cross(b - a, c - a)
                    self.assertGreater(np.linalg.norm(cross, axis=1).min(), 0)
                # Convex proxy only. The decimated surface need not be closed.
                self.assertGreater(np.sum(cross * a) / 6., 0)
                self.assertAlmostEqual(source["convex_volume_m3"], np.sum(cross * a) / 6., places=10)
                edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
                self.assertTrue(np.all(np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)[1] == 2))
                shapes.add(sha256(v[np.lexsort(v.T)].tobytes()).hexdigest())
        self.assertEqual(len(shapes), 100)

    def test_independent_copies(self):
        item = catalog()[0]
        key = item["id"]
        item["mass_kg"] = -1
        self.assertGreater(catalog()[0]["mass_kg"], 0)
        for getter in (mesh, surface_mesh):
            v, f = getter(key)
            v[:] = 0
            f[:] = 0
            self.assertTrue(all(np.any(a) for a in getter(key)))
            with self.assertRaises(KeyError):
                getter("not_a_payload")

    def test_mujoco_drop(self):
        for row in catalog():
            key = row["id"]
            with self.subTest(object_id=key):
                xml = "<mujoco><asset>"
                for name, getter in (("solid", mesh), ("visual", surface_mesh)):
                    v, f = getter(key)
                    xml += (f'<mesh name="{name}" inertia="convex" '
                            f'vertex="{" ".join(map(str, v.flat))}" face="{" ".join(map(str, f.flat))}"/>')
                xml += f"""
                </asset><worldbody>
                  <body pos="0 0 .10"><freejoint/>
                    <geom type="mesh" mesh="solid" mass="{row['mass_kg']}"/>
                    <geom type="mesh" mesh="visual" contype="0" conaffinity="0" mass="0"/>
                  </body>
                  <geom type="plane" size="1 1 .1"/>
                </worldbody></mujoco>"""
                model = mujoco.MjModel.from_xml_string(xml)
                data = mujoco.MjData(model)
                mujoco.mj_step(model, data, nstep=500)
                self.assertGreater(data.ncon, 0)
                self.assertTrue(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
                self.assertAlmostEqual(row["mass_kg"], model.body_mass[1], places=8)
                self.assertTrue((model.body_inertia[1] > 0).all())
                self.assertAlmostEqual(data.time, model.opt.timestep * 500, places=7)
                self.assertEqual(0, sum(w.number for w in data.warning))


if __name__ == "__main__":
    unittest.main()
