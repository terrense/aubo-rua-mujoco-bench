"""Optical calibration only. No OpenGL context, renderer, Kit, or GPU needed."""
import unittest

import mujoco as mj
import numpy as np

from benchmark.stage3 import bench
from benchmark.adapters.mujoco.overhead import WIDTH, HEIGHT, _calibration, _scene


class CalibrationTests(unittest.TestCase):
    def test_pinhole_axes_and_fixed_frames(self):
        m = bench.model("A01", 0, 1000)
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        K, T, public = _calibration(m, d)
        np.testing.assert_allclose(T[:3, 3], [-.22, 0., 1.97], atol=1.e-10)
        np.testing.assert_allclose(T[:3, :3], np.diag([1., -1., -1.]), atol=1.e-10)
        np.testing.assert_allclose(public["world_T_base"]["i10H_base_link"],
                                   [[1,0,0,-.89], [0,1,0,.37], [0,0,1,.70], [0,0,0,1]])
        self.assertAlmostEqual(public["table_z_m"], .70)
        self.assertAlmostEqual(K[0, 0], HEIGHT / (2 * np.tan(np.deg2rad(27.5))))
        centre = np.array([(WIDTH-1)/2, (HEIGHT-1)/2])
        for u, v in (centre, centre + [64, 32], centre - [64, 32]):
            ray = T[:3, :3] @ np.linalg.solve(K, [u, v, 1.])
            xyz = T[:3, 3] + (public["table_z_m"]-T[2, 3]) / ray[2] * ray
            np.testing.assert_allclose(xyz, [-.22 + (u-centre[0])*1.27/K[0,0],
                                             -(v-centre[1])*1.27/K[1,1], .70])

    def test_calibration_contains_no_episode_state(self):
        rows = []
        for layout, seed in [(0, 1000), (1, 1010), (2, 1020)]:
            m = bench.model("A01", layout, seed)
            d = mj.MjData(m)
            scene, state = _scene(d.qpos, layout, seed)
            rows.append(_calibration(scene, state)[2])
        self.assertEqual(rows[0], rows[1])
        self.assertEqual(rows[1], rows[2])
        self.assertEqual(set(rows[0]), {"profile", "source", "renderer", "camera_id", "width",
                         "height", "format", "projection", "distortion", "pixels", "frame",
                         "units", "K", "world_T_camera", "table_z_m", "world_T_base"})
