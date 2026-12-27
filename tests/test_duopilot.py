"""Physical qualification for the two-arm pilot. No rendering or network required."""
import unittest
import tempfile
from pathlib import Path

import mujoco as mj
import numpy as np
from benchmark.duopilot.episode import Run, replay
from benchmark.duopilot.station import NAMES, model_for, geometry, info
from benchmark.duopilot.plan import proposals, solve
from benchmark.duopilot.judge import grade


class TestDualPilot(unittest.TestCase):
    def test_two_arms_and_free_geometry(self):
        for short in NAMES:
            m = model_for(short)
            self.assertEqual(m.neq, 0)
            self.assertEqual(m.nu, 16)
            self.assertEqual((m.jnt_type == mj.mjtJoint.mjJNT_HINGE).sum(), 12)
            self.assertEqual(m.jnt_type[-1], mj.mjtJoint.mjJNT_FREE)
            self.assertAlmostEqual(float(m.body("payload").mass[0]), info(short)["mass_kg"])
            self.assertTrue(
                all(
                    m.geom(i).name.startswith("band") or m.geom(i).name == "render_item"
                    for i in range(m.ngeom)
                    if m.geom_bodyid[i] == m.body("payload").id
                )
            )
            self.assertGreater(np.ptp(geometry(short)[0][:, 0]), 0.1)

    def test_plan_tracks_a_different_start_and_shape(self):
        def initialise(short, seed):
            r = Run(short, "direct", seed)
            r.begin("settle")
            r.wait(0.45)
            pair = proposals(short, r.m, r.d, r.route)[0]
            place, _, n = solve(short, r.m, r.d, r.route, pair)
            self.assertGreater(n, 1)
            self.assertGreater(pair[1].x - pair[0].x, 0.05)
            return place, pair

        p, g = initialise("018", 11)
        b, j = initialise("038", 11)
        q, _ = initialise("018", 19)
        self.assertGreater(abs(j[0].width - g[0].width), 0.02)
        self.assertGreater(np.linalg.norm(p - q), 0.001)
        self.assertGreater(np.linalg.norm(p - b), 0.001)

    def test_microphone_pair_with_physics_reintegration(self):
        initial = []
        with tempfile.TemporaryDirectory() as tmp:
            for route, other in [("direct", "relay"), ("relay", "direct")]:
                r = Run("018", route)
                initial.append(r.initial)
                meta = r.execute()
                self.assertTrue(meta["grade"]["passed"], meta)
                self.assertFalse(grade(other, np.asarray(r.signals))["passed"])
                self.assertFalse(meta["collisions"])
                self.assertFalse(meta.get("stop"))
                forces = np.asarray(r.forces).reshape(-1, 2, 2)
                self.assertTrue(np.all((forces.min(axis=2) > 0.10) == np.asarray(r.signals)[:, :2]))
                path = Path(tmp) / (route + ".npz")
                r.save(path)
                self.assertEqual(replay(path), meta["grade"])
        np.testing.assert_array_equal(*initial)
