"""CPU tests of the A01 oracle's vertical lift and its encoder gate."""
from collections import deque
import unittest
from unittest.mock import patch

import numpy as np
from numpy.polynomial import Polynomial

from benchmark.adapters.mujoco.oracle import CONTACT_N, DT, LoadedPlacement, _lift_fraction
from benchmark.stage3 import bench


def derivative(p, q):
    return p.deriv() * q - p * q.deriv(), q * q


def extrema(p, q):
    roots = derivative(p, q)[0].roots()
    t = np.array([0., 1., *(x.real for x in roots if np.isreal(x) and 0 < x < 1)])
    return p(t) / q(t)


class LiftTests(unittest.TestCase):
    def test_loaded_profile_is_monotone_and_bounded(self):
        # Compare speed and acceleration at all stationary points in [0, 1].
        u = Polynomial([0., 1.])
        base = u**3 * (10 - 15*u + 6*u*u)
        response = (1800/70000) / .7
        q = u + response
        p = base*q + 2.5*u**3*(1-u)**4
        ticks = np.linspace(0., 1., 351)
        values = _lift_fraction(ticks, response)
        np.testing.assert_allclose(values, p(ticks)/q(ticks), atol=1e-13, rtol=0.)
        self.assertEqual((values[0], values[-1]), (0., 1.))
        self.assertTrue(np.all(np.diff(values) > 0))
        for n in (1, 2):
            p, q = derivative(p, q)
            np.testing.assert_allclose([p(0)/q(0), p(1)/q(1)], [0., 0.], atol=1e-12)
            limits = extrema(p, q)
            if n == 1:
                self.assertGreaterEqual(limits.min(), -1e-12)
            self.assertLess(abs(limits).max(), abs(extrema(base.deriv(n), Polynomial([1.]))).max())

    def test_only_a_steady_bilateral_window_allows_an_earlier_lift(self):
        sim = object.__new__(LoadedPlacement)
        sim._rail_load = deque([[1., 1.]]*12, maxlen=13)
        self.assertFalse(sim._steady_rails())
        sim._rail_load.append([1., 1.])
        self.assertTrue(sim._steady_rails())
        for invalid in ([1., 0.], [0., 1.], [1. + 2*CONTACT_N, 1.], [1., 1. - 2*CONTACT_N]):
            sim._rail_load = deque([[1., 1.]]*12 + [invalid], maxlen=13)
            self.assertFalse(sim._steady_rails())

    def test_tick_budget_and_unmodified_fallback(self):
        sim = object.__new__(LoadedPlacement)
        sim.p = np.array([[0., 0., .712, 0., .03]])
        sim.kv = np.full(6, 1800/70000)
        sim._rail_load = deque([[1., 1.]]*13, maxlen=13)
        with patch.object(bench.Bench, "move") as drive:
            sim.move(.7, l=[None, None, .881])
            self.assertEqual(drive.call_count, 350)
            self.assertTrue(all(c.args == (DT,) for c in drive.call_args_list))
            z = [c.kwargs["l"][2] for c in drive.call_args_list]
            self.assertTrue(np.all(np.diff(z) > 0))
            self.assertAlmostEqual(z[-1], .881)
            for move in ([None, None, .708], [.21, .02, .881], [None]*4 + [bench.L.OPEN]):
                drive.reset_mock()
                sim.move(.7, l=move)
                drive.assert_called_once_with(.7, l=move)
            for rail, loads in ((bench.L.OPEN, [1., 1.]), (.03, [1., .9])):
                drive.reset_mock()
                sim.p[0, 4] = rail
                sim._rail_load.append(loads)
                sim.move(.7, l=[None, None, .881])
                drive.assert_called_once_with(.7, l=[None, None, .881])


if __name__ == "__main__":
    unittest.main()
