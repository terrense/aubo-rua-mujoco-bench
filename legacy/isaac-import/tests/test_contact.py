"""Jaw surface attribution tests. Coordinates are local, in metres."""
import unittest
from factorybench.contact import jaw_mapper


STEM = dict(id=114, kind="box", name="", xyz=[0., 0., .129],
            size=[.009, .004, .027], quat=[1., 0., 0., 0.])
PAD = dict(id=115, kind="box", name="i10H_jaw0_pad", xyz=[0., 0., .1675],
           size=[.0125, .005, .0115], quat=[1., 0., 0., 0.])


class JawContact(unittest.TestCase):
    def test_separated_convex_pair(self):
        # Measured E02/L0-1000 first contact, coordinates reconstructed from
        # step-start FK. The unprojected point is 23 mm beyond the stem.
        classify = jaw_mapper([STEM, PAD])
        point = (-.01250255627, .00550750853, .17900732551)
        normal = (.00621208, -.99985965, -.01555664)
        gap = .00050703436
        self.assertEqual(classify(point), 114)
        self.assertEqual(classify.sensor(point, normal, gap), 115)
        self.assertEqual(classify.sensor(point, tuple(-x for x in normal), gap), 114)
        for bad in (0., -gap, .0011, float("nan")):
            self.assertEqual(classify.sensor(point, normal, bad), 114)
        self.assertEqual(classify.sensor(point, (0., -2., 0.), gap), 114)

    def test_real_stem_and_ambiguous_seam_fail_closed(self):
        classify = jaw_mapper([PAD, STEM])
        for point in [(0., .004, .129), (0., 0., .156), (0., 0., .1554),
                      (0., .008, .170), (0., 0., .1675)]:
            self.assertEqual(classify(point), 114)
            self.assertEqual(classify.sensor(point, (0., 0., 1.), .0006), 114)
        self.assertEqual(classify((0., -.005, .168)), 115)
        self.assertEqual(classify.sensor((0., .00525, .168), (0., -1., 0.), .0005), 115)
        self.assertEqual(classify.sensor((0., .0056, .168), (0., -1., 0.), .00005), 114)

    def test_wrong_shape_rejected(self):
        for geoms in ([PAD], [PAD, PAD], [PAD, dict(STEM, name="other_pad")],
                      [STEM, dict(PAD, kind="mesh")],
                      [PAD, dict(STEM, quat=[0., 1., 0., 0.])]):
            with self.assertRaises(ValueError):
                jaw_mapper(geoms)


if __name__ == "__main__":
    unittest.main()
