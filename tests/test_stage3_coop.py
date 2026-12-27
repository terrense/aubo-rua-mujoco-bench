"""Check the actual MuJoCo geometry of the B and F cells, independently of scores."""
import unittest

import mujoco as mj
import numpy as np

from benchmark.stage3 import coop


class CoopGeometryTest(unittest.TestCase):
    def check_free(self, model, name):
        body = model.body(name)
        self.assertEqual(model.neq, 0)
        self.assertEqual(model.nu, 16)
        self.assertEqual(body.jntnum[0], 1)
        self.assertEqual(model.jnt_type[body.jntadr[0]], mj.mjtJoint.mjJNT_FREE)
        self.assertGreater(body.mass[0], 0)
        return body

    def test_mounts_and_cover_clearance(self):
        """Sweep the physical spring lever through its entire commanded arc."""
        poses = set()
        for layout in range(5):
            with self.subTest(layout=layout):
                spec = coop.layout_spec(layout, "F01")
                m = coop.model("F01", layout, 1000 + 10 * layout)
                self.check_free(m, "payload")
                for arm in ("i10H", "i5H"):
                    np.testing.assert_allclose(m.body(arm + "_base_link").pos,
                                               spec[arm + "_base_m"])
                self.assertAlmostEqual(m.geom("cart").pos[0], spec["supply_bin_x_m"])
                self.assertAlmostEqual(m.geom("table_B").pos[0], spec["receiving_table_x_m"])
                poses.add((m.body("i10H_base_link").pos[0], m.body("i5H_base_link").pos[1],
                           m.geom("cart").pos[0], m.geom("table_B").pos[0]))
                d = mj.MjData(m)
                rail, lever = m.geom("bin_x1").id, m.geom("lever").id
                # Entire swept volume, including between tested angles. The
                # lever is a local box rotating about Y through the lid origin.
                np.testing.assert_allclose(m.joint("hinge").axis, [0., -1., 0.])
                np.testing.assert_allclose(m.geom_quat[lever], [1., 0., 0., 0.])
                radius = np.linalg.norm((np.abs(m.geom_pos[lever]) + m.geom_size[lever])[[0, 2]])
                rail_right = m.geom_pos[rail, 0] + m.geom_size[rail, 0]
                self.assertGreater(m.body("spring_lid").pos[0] - radius, rail_right)
                for angle in np.linspace(0, coop.assist.ANGLE, 25):
                    d.joint("hinge").qpos[0] = angle
                    mj.mj_forward(m, d)
                    self.assertFalse(any({a, b} == {rail, lever} for a, b in d.contact.geom))
        self.assertEqual(len(poses), 5)

    def test_real_packaging_shells(self):
        """Inspect both independently moving bodies for each of the five products."""
        observed = set()
        for code, seed in (("F03", 1000), ("F03", 1002), ("F05", 1004)):
            m = coop.model(code, 0, seed)
            for i, item in enumerate(coop.pair(code, seed)):
                with self.subTest(task=code, item=item):
                    observed.add(item)
                    spec = coop.part(item)
                    body = self.check_free(m, ("payload", "second")[i])
                    self.assertAlmostEqual(body.mass[0], spec["mass_kg"], places=6)
                    attached = np.flatnonzero(m.geom_bodyid == body.id)
                    bands = attached[m.geom_contype[attached] != 0]
                    self.assertEqual(len(bands), 5)
                    self.assertTrue(np.all(m.geom_type[bands] == mj.mjtGeom.mjGEOM_BOX))
                    lo = (m.geom_pos[bands] - m.geom_size[bands]).min(axis=0)
                    hi = (m.geom_pos[bands] + m.geom_size[bands]).max(axis=0)
                    np.testing.assert_allclose(hi - lo, spec["size"], atol=1e-6)
                    visible = attached[m.geom_type[attached] == mj.mjtGeom.mjGEOM_MESH]
                    self.assertEqual(len(visible), 1)
                    self.assertEqual(m.geom_contype[visible[0]], 0)
                    self.assertEqual(m.geom_conaffinity[visible[0]], 0)
        self.assertEqual(observed, set(coop.POOL))

    def test_handoff_and_legacy_state_restored(self):
        before = (coop.cell.BASE, coop.cell.PICK, coop.cell.GOAL, coop.world.build_model,
                  coop.packing.PACK, coop.packing.Packers, coop.packing._pack_model)
        for i, code in enumerate(("B01", "B03")):
            m = coop.model(code, i, 1000 + 10 * i)
            self.check_free(m, "payload")
            self.assertAlmostEqual(m.geom("cart").pos[0], coop.layout_spec(i, code)["supply_bin_x_m"])
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with coop.calibration(coop.layout_spec(0), "F03", 1000):
                raise RuntimeError("abort")
        after = (coop.cell.BASE, coop.cell.PICK, coop.cell.GOAL, coop.world.build_model,
                 coop.packing.PACK, coop.packing.Packers, coop.packing._pack_model)
        for old, new in zip(before, after):
            self.assertIs(old, new)
