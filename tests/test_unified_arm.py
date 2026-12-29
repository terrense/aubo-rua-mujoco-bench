"""Synthetic motion tests. No episodes, catalogs, simulator or images."""
import unittest
import numpy as np

from benchmark.adapters import aubo_ik as L
from benchmark.adapters.arm import _upright_tcp, motion
from benchmark.adapters.aubo import DT, PHASES, profile


class OpenLoopMotion(unittest.TestCase):
    def setUp(self):
        self.start = np.array([-.375, -.021, .957, .08])
        self.joints = np.r_[L.ik(0, self.start[:3], self.start[3]), .053, .053,
                            L.ik(1, [.271, -.031, .903]), .050, .050]
        self.part = dict(center_m=[-.396, .009, .690], size_m=[.093, .041], yaw_rad=-.17)
        self.zone = dict(center_m=[-.194, -.108, .690], size_m=[.178, .153], yaw_rad=.04)

    def test_public_ik_and_phases(self):
        np.testing.assert_allclose(_upright_tcp(self.joints), self.start, atol=1e-10)
        ctrl = motion(self.joints, self.part, self.zone, .69)
        self.assertEqual(ctrl.shape, (2926, 16))
        np.testing.assert_array_equal(ctrl[:, 8:], np.tile(self.joints[8:], (2926, 1)))
        ends = np.cumsum(list(PHASES.values())) - 1
        np.testing.assert_allclose(_upright_tcp(ctrl[ends[0]]), [-.396, .009, .702, -.17], atol=1e-8)
        np.testing.assert_allclose(_upright_tcp(ctrl[ends[4]]), [-.194, -.108, .7034, .04], atol=1e-8)
        self.assertAlmostEqual(ctrl[ends[1], 6], .021)
        self.assertAlmostEqual(ctrl[-1, 6], L.OPEN)
        speed = np.abs(np.diff(ctrl[:, :6], axis=0, prepend=self.joints[None, :6])) / DT
        self.assertTrue((speed <= [p[3] for p in profile()[:6]]).all())
        # A larger RGB width must change the actual jaw command.
        wide = motion(self.joints, dict(self.part, size_m=[.093, .061]), self.zone, .69)
        self.assertAlmostEqual(wide[ends[1], 6] - ctrl[ends[1], 6], .01)

    def test_decline_nonphysical_requests(self):
        for patch in (dict(size_m=[.2, .12]), dict(center_m=[20., 3., 0.]),
                      dict(yaw_rad=None), dict(center_m=[np.nan, 0., 0.])):
            with self.assertRaises(ValueError):
                motion(self.joints, dict(self.part, **patch), self.zone, .69)
        with self.assertRaises(ValueError):
            motion(np.zeros(37), self.part, self.zone, .69)
        with self.assertRaises(ValueError):
            motion(self.joints, self.part, self.zone, .93)

    def test_compact_silhouette_uses_alternate_axis_and_width(self):
        item = dict(self.part, size_m=[.070, .057], yaw_rad=-np.pi/2)
        ctrl = motion(self.joints, item, self.zone, .69)
        end = PHASES["approach"]+PHASES["grasp"]-1
        self.assertAlmostEqual(_upright_tcp(ctrl[end])[3], 0.)
        self.assertAlmostEqual(ctrl[end, 6], .0355)
        self.assertEqual(ctrl.shape, (2926, 16))

    def test_over_budget_fast_turn(self):
        # The fixed approach interval cannot accommodate this wrist rotation.
        with self.assertRaisesRegex(ValueError, "drive rate limit"):
            motion(self.joints, dict(self.part, center_m=[-.68, -.21, .69], yaw_rad=1.56),
                   self.zone, .69)
