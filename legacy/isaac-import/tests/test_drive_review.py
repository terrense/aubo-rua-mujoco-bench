"""Read-only CPU audits and deliberately inconsistent, in-memory samples."""
import unittest

import numpy as np

from factorybench import DT, ROOT
from factorybench.compile import build
from factorybench.drive_review import _drives, _roll, _support, verify


class DriveReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s, _ = build(("D01", 0, 1000))
        cls.payload = next(b for b in cls.s["bodies"] if b["name"] == "payload")

    def test_first_command_feedback_and_belt(self):
        u = np.tile(self.s["qpos"][:20], (4, 1))
        u[:, 19] += np.arange(4) * .0002
        drive = np.zeros((4, 2, 24))
        drive[:, 0, :20] = u
        _drives(self.s, u, drive)
        for channel in [(0, 0, 0), (2, 0, 16), (1, 1, 19), (3, 1, 20)]:
            bad = drive.copy()
            bad[channel] += 1e-9
            with self.assertRaises(ValueError):
                _drives(self.s, u, bad)

    def test_historical_simultaneous_pad_and_support(self):
        surfaces = {g["name"]: (g["id"], b["id"]) for b in self.s["bodies"]
                    for g in b["geoms"]}
        part = next(g["id"] for g in self.payload["geoms"] if any(g["mask"]))
        rows, detail = [], []
        for step, surface, force, norm in [(0, "cart", 2., (0., 0., 1.)),
                                           (1, "cart", 3., (0., 0., 1.)),
                                           (1, "i10H_jaw1_pad", 5., (0., 1., 0.)),
                                           (2, "tray", 4., (.6, 0., .8))]:
            g, b = surfaces[surface]
            rows.append([step, g, part, force, 0., 0., 0.])
            detail.append([*norm, 0., b, self.payload["id"]])
        for historical in (True, False):
            load, overlap = _support(self.s, 4, np.array(rows), np.array(detail),
                                     self.payload, historical)
            np.testing.assert_array_equal(load, [2., 3. if historical else 0., 0., 0.])
            self.assertEqual(overlap, 1)
        detail[0][4] += 1
        with self.assertRaisesRegex(ValueError, "sensor body"):
            _support(self.s, 4, np.array(rows), np.array(detail), self.payload, False)

    def test_torque_limits_and_delay(self):
        q = np.tile(self.s["qpos"], (4, 1))
        q[:, -4:] = (1., 0., 0., 0.)
        v = np.zeros((4, q.shape[1]-1))
        v[:, -3:] = [[4., 0., 3.], [0., -.125, 2.], [2., 0., 0.], [0., 0., 0.]]
        load = np.array([1., 1., 0., 1.])
        tape = np.zeros((4, 7))
        tape[:, 0] = load
        tape[:, 4:] = v[:, -3:]
        tape[1, 1] = -.0025
        tape[2, 2] = .125 * .5 * min(self.payload["inertia"]) / DT
        r = _roll(self.payload, load, tape, q, v)
        self.assertLess(r["sampled_work_J"], 0.)
        self.assertEqual(r["torque_nonzero_steps"], 2)
        for row, col, value in [(0, 1, 1e-5), (1, 1, .0025), (1, 1, -.0026),
                                (2, 2, 0.), (2, 3, 1e-5), (3, 4, .125), (0, 0, 9.)]:
            bad = tape.copy()
            bad[row, col] = value
            with self.assertRaises(ValueError):
                _roll(self.payload, load, bad, q, v)
        bad = tape.copy()
        bad[:, 1:4] = np.roll(tape[:, 1:4], -1, axis=0)
        with self.assertRaises(ValueError):
            _roll(self.payload, load, bad, q, v)
        with self.assertRaises(ValueError):
            _roll(self.payload, load, np.empty(0), q, v)
        with self.assertRaises(ValueError):
            _roll(None, None, tape, q, v)

    @unittest.skipUnless((ROOT/"qualification/live03/D01/physics.npz").is_file(),
                         "requires optional qualification recordings")
    def test_archived_profiles(self):
        for batch, code, steps in [("live03", "D01", 10342), ("live03", "B02", 0),
                                   ("live04", "H04", 0), ("live05", "D04", 8492)]:
            result = verify(ROOT/"qualification"/batch/code)
            self.assertEqual(result["roll_steps"], steps)
            self.assertLessEqual(result["sampled_work_J"], 0.)


if __name__ == "__main__":
    unittest.main()
