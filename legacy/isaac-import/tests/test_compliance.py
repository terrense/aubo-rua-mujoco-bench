"""Optional H04 feedback. CPU dynamics here are tests, never PhysX evidence."""
import json
from pathlib import Path
import tempfile
import unittest

import mujoco as mj
import numpy as np

from factorybench.compliance import Press
from factorybench.expert import Contacts, Expert, ProtocolError, evaluate, replay, resolve
from factorybench.reference import engine


class CpuPlant:
    """A separate MuJoCo instance exercises the actual force feedback loop."""
    width = 6

    def __init__(self, key):
        self.model = m = engine(key[0]).model(*key)
        self.state = d = mj.MjData(m)
        d.qpos[:] = resolve(*key)["start_qpos"]
        mj.mj_forward(m, d)
        self.step, self.force = mj.mj_step, mj.mj_contactForce
        self.samples, self.points = [], []

    def exchange(self, tick, model, command):
        m, d = self.model, self.state
        d.ctrl[:] = command
        self.step(m, d)
        points = np.empty((d.ncon, 6))
        f = np.empty(6)
        for j, c in enumerate(d.contact):
            self.force(m, d, j, f)
            points[j] = [*c.geom, f[0], *c.pos]
            self.points.append([tick, *points[j]])
        self.samples.append((command.copy(), d.qpos.copy(), d.qvel.copy()))
        return d.qpos, d.qvel, points

    def complete(self, steps):
        if steps != len(self.samples):
            raise ValueError("step count")


class Compliance(unittest.TestCase):
    def test_only_h04_when_requested(self):
        for code, flag, active in [("H04", True, True), ("H04", False, False),
                                   ("H05", True, False), ("A04", True, False)]:
            self.assertIs(Expert((code, 0, 1000), None, compliant=flag).compliant, active)

    def test_equal_force_equal_offset_and_no_other_motion(self):
        key = ("H04", 0, 1000)
        m = engine(key[0]).model(*key)
        d = mj.MjData(m)
        nominal = np.array(resolve(*key)["start_qpos"][:16])
        expected = nominal.copy()
        empty = Contacts(np.empty((0, 3)))

        def tool(q):
            d.qpos[:16] = q
            mj.mj_kinematics(m, d)
            hand = d.body("i10H_tool")
            return hand.xpos.copy(), hand.xmat.copy()

        p, r = tool(nominal)
        last = None
        for key_id in (0, 1):
            press = Press(m)
            cap = m.geom(f"switch{key_id}").id
            rows = [[m.geom("i10H_jaw0_pad").id, cap, 3.],
                    [cap, m.geom("i10H_jaw1_pad").id, 5.],
                    [m.geom("i5H_jaw1_pad").id, cap, 50.]]
            contact = Contacts(np.asarray(rows))
            np.testing.assert_array_equal(press.command(nominal, empty), nominal)
            for _ in range(170):
                corrected = press.command(nominal, contact)
            self.assertAlmostEqual(press.dz, .002, places=8)
            self.assertEqual(press.samples[-1][1], 8.)
            np.testing.assert_array_equal(nominal, expected)
            np.testing.assert_array_equal(corrected[4:], nominal[4:])
            point, rotation = tool(corrected)
            np.testing.assert_allclose(point - p, [0., 0., press.dz], atol=1e-9)
            np.testing.assert_allclose(rotation, r, atol=1e-9)
            if last is not None:
                np.testing.assert_array_equal(corrected, last)
            last = corrected
            for _ in range(200):
                press.command(nominal, empty)
            self.assertEqual(press.dz, 0.)

    def test_both_key_orders_and_replay(self):
        for layout in (0, 1):
            key = ("H04", layout, 1000 + layout * 10)
            plant = CpuPlant(key)
            report = evaluate(key, plant, compliant=True)
            self.assertTrue(report["passed"], report)
            self.assertEqual(report["evidence"]["hard"], 1 - layout)
            audit = report["compliance"]
            samples = np.array(audit["samples"])
            self.assertEqual(samples.shape, (report["steps"], 6))
            ctrl, q, v = map(np.asarray, zip(*plant.samples))
            contacts = np.array(plant.points)
            force = np.bincount(contacts[:, 0].astype(int), weights=contacts[:, 3],
                                minlength=len(q))
            np.testing.assert_allclose(samples[:, 1], np.r_[0, force[:-1]])
            self.assertGreater(samples[:, 2].max(), 0.)
            self.assertLessEqual(samples[:, 2].max(), audit["max_offset_m"])
            self.assertLessEqual(np.abs(np.diff(samples[:, 2])).max(),
                                 audit["max_correction_speed_m_s"] * report["dt"] + 1e-14)
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                np.savez(folder / "physics.npz", q=q, v=v, ctrl=ctrl, contacts=contacts)
                path = folder / "expert.json"
                path.write_text(json.dumps(report), encoding="utf-8")
                self.assertEqual(replay(folder), report)
                audit["samples"][0][1] += 1
                path.write_text(json.dumps(report), encoding="utf-8")
                with self.assertRaisesRegex(ProtocolError, "replay mismatch"):
                    replay(folder)


if __name__ == "__main__":
    unittest.main()
