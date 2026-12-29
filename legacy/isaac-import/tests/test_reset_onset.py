"""Synthetic threshold and frame checks, with no simulation."""
import unittest
import numpy as np
from paired_isaac.reset_onset import aligned, compare, delta, first_run, outcomes


class Held(unittest.TestCase):
    def test_strict_continuity(self):
        for threshold in (1.,10.):
            edge = np.nextafter(threshold, np.inf)
            a = first_run([edge,edge,threshold,edge,edge,edge], threshold)
            self.assertEqual((a["first_tick"],a["onset_tick"],a["confirmed_tick"]),(1,4,6))
            self.assertEqual(a["confirmed_ms"],12)
            self.assertIsNone(first_run([edge,edge], threshold)["confirmed_tick"])
            self.assertIsNone(first_run([threshold]*3, threshold)["first_tick"])
        with self.assertRaises(ValueError):
            first_run([1.,np.nan,1.],1.)

    def test_offset(self):
        q = np.array([1.,0.,0.,0.])
        np.testing.assert_equal(aligned(11,[43.,14.,0.],q,[1.,0.,0.],-q),[42.,14.,0.])
        with self.assertRaises(ValueError):
            aligned(10,[43.,14.,0.],q,[1.,0.,0.],q)

    def test_dynamic_versus_initial(self):
        p = np.zeros((5,3))
        p[:,0] = np.arange(5)*.0006
        q = np.tile([1.,0.,0.,0.],(5,1))
        z = np.zeros_like(p)
        d = compare(p+.01,q,z,-q)
        self.assertGreater(d["simultaneous"]["position_mm"][0],10)
        self.assertEqual(outcomes(d["from_initial"])["events"]["position_1mm"]["confirmed_tick"],4)
        np.testing.assert_allclose(d["one_step"]["position_mm"],.6)
        np.testing.assert_equal(d["simultaneous"]["angle_deg"],np.zeros(4))

    def test_world_rotation_increments(self):
        a = np.sqrt(.5)
        q = np.array([[1.,0.,0.,0.],[a,0.,a,0.]])
        r = delta(q,np.array([a,-a,0.,0.]))
        p = np.zeros((2,3))
        d = compare(p,q,p,r)
        self.assertAlmostEqual(d["simultaneous"]["angle_deg"][0],90.)
        self.assertAlmostEqual(d["from_initial"]["angle_deg"][0],0.)
        d = compare(p,q,p,q[::-1])
        self.assertAlmostEqual(d["from_initial"]["angle_deg"][0],180.)


if __name__=="__main__":
    unittest.main()
