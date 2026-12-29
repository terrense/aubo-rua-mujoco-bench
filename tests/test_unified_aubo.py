"""CPU conformance. No Kit, GPU, model, hardware or remote credentials."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from benchmark.adapters.aubo import (RESET_STEPS, collision, profile,
                                     replay_controls, smoke_path, stopped)


class DriveTests(unittest.TestCase):
    def test_urdf_and_drive_bounds(self):
        j = profile()
        self.assertEqual(len(j), 16)
        self.assertEqual(j[0][0], "i10H_shoulder_joint")
        self.assertEqual(j[8][0], "i5H_shoulder_joint")
        self.assertEqual(j[6], ("i10H_jaw0", .004, .060, None))
        limits = j[0][1:3]
        path = smoke_path(0., .02, 120, limits)
        np.testing.assert_array_equal(path[59:], np.full(61, .02))
        self.assertTrue((np.diff(path) >= 0.).all())
        for target, n in ((.1, 120), (np.nan, 120), (.02, 121), (.05, 10), (.01, 0)):
            with self.assertRaises(ValueError):
                smoke_path(0., target, n, limits)
        with self.assertRaises(ValueError):
            smoke_path(limits[1], limits[1] + .01, 120, limits)

    def test_stop_and_collision(self):
        self.assertTrue(stopped(np.full((5, 16), -.01)))
        self.assertFalse(stopped([]))
        self.assertFalse(stopped([.009] * 5))
        self.assertFalse(stopped(np.zeros((4, 16))))
        self.assertFalse(stopped(np.zeros((5, 15))))
        for axis in range(16):
            for value in (.01001, -.01001, np.nan, np.inf):
                samples = np.zeros((5, 16))
                samples[0, axis] = value
                self.assertFalse(stopped(samples))
        arms = {0: "i10H", 1: "i10H", 2: "i5H"}
        self.assertTrue(collision(arms, [(0, 2, .1)]))
        self.assertTrue(collision(arms, [(3, 1, .1)]))
        self.assertFalse(collision(arms, [(1, 0, 1.), (3, 4, .1), (0, 2, 0.)]))

    def test_both_native_stop_receipts_require_all_axes_at_rest(self):
        from collections import deque
        from types import SimpleNamespace
        from benchmark.adapters.isaac import _World
        from benchmark.adapters.mujoco import Native
        # Validate the two actual stop paths without constructing either engine.
        for axis in (1, 6, 10, 15):
            samples = deque(np.zeros((5, 16)), maxlen=5)
            samples[0][axis] = -.011
            mj = SimpleNamespace(last=samples)
            ix = SimpleNamespace(_stopped=False, cells=[SimpleNamespace(tail=samples)],
                                 world=SimpleNamespace(pause=lambda: None, is_playing=lambda: False))
            self.assertFalse(Native.stop(mj))
            self.assertEqual(_World.stop(ix), [False])
            samples.append(np.zeros(16))
            self.assertTrue(Native.stop(mj))
            self.assertEqual(_World.stop(ix), [True])


class NativeTests(unittest.TestCase):
    def test_motion_once_and_cancel(self):
        from benchmark.adapters.mujoco import Native
        with TemporaryDirectory() as tmp:
            env = Native("B01", 0, 1000, Path(tmp))
            self.addCleanup(env.close)
            before = env.observe()
            self.assertEqual(before["steps"], RESET_STEPS)
            with self.assertRaises(ValueError):
                env.move(20., 120)
            self.assertEqual(before, env.observe())
            goal = before["joint_rad"] + .02
            env.move(goal, 120)
            self.assertTrue(env.stop())
            after = env.observe()
            self.assertFalse(after["collision"])
            self.assertAlmostEqual(after["joint_rad"], goal, delta=.001)
            self.assertEqual(after["steps"], RESET_STEPS + 120)
            rows = json.loads((Path(tmp) / "mujoco_steps.json").read_text())
            self.assertEqual(len(rows), 120)
            self.assertEqual(rows[-1]["joint_rad"], after["joint_rad"])
            with self.assertRaises(RuntimeError):
                env.move(goal, 120)
            cancelled = Native("A01", 0, 1000, Path(tmp))
            self.addCleanup(cancelled.close)
            self.assertTrue(cancelled.stop())
            with self.assertRaises(RuntimeError):
                cancelled.move(cancelled.observe()["joint_rad"] + .02, 120)

    def test_a01_measured_outcome_and_counterexamples(self):
        from benchmark.adapters.mujoco import Native
        from benchmark.adapters.mujoco.oracle import plan
        from benchmark.verifiers.a01 import grade
        key = ("A01", 0, 1000)
        payload = plan(*key)
        with self.assertRaises(ValueError):
            replay_controls(payload, "A01", 0, 1001)
        with self.assertRaises(ValueError):
            replay_controls(dict(payload, ctrl=payload["ctrl"][:-1]), *key)
        with TemporaryDirectory() as tmp:
            env = Native(*key, Path(tmp))
            self.addCleanup(env.close)
            raw = env.replay(payload)
            self.assertTrue(env.stop())
            current = grade(*key, payload, raw)
            self.assertTrue(current["passed"])
            self.assertEqual(current["version"], "A01-oracle-v2")
            with self.assertRaises(ValueError):
                grade(*key, payload, raw, version="unknown")
            lift = current["phases"]["lift"]
            self.assertIsNone(lift["first_lost_grip_tick"])
            self.assertIsNone(lift["first_recontact_tick"])
            self.assertIsNotNone(lift["first_unsupported_tick"])
            points = raw["contacts"]
            air_tick = lift["first_unsupported_tick"] + 10
            left = env.m.geom("i10H_jaw0_pad").id
            left_contact = np.any(points[:, 1:3] == left, axis=1)
            lost = points[~((points[:, 0] == air_tick) & left_contact)]
            no_final = points[points[:, 0] < len(raw["qpos"]) - 1]
            # Reinsert a support sample into the airborne segment.
            support = points[(points[:, 0] == 0) & (points[:, 3] > .001)]
            part = env.m.body("part").id
            involved = env.m.geom_bodyid[support[:, 1:3].astype(int)]
            extra = support[np.any(involved == part, axis=1)][0].copy()
            extra[0] = air_tick
            back = np.insert(points, np.searchsorted(points[:, 0], air_tick), extra, axis=0)
            for changed, stage, field in [(no_final, "settle", None),
                                          (lost, "lift", "first_lost_grip_tick"),
                                          (back, "lift", "first_recontact_tick")]:
                probe = dict(raw, contacts=changed)
                old = grade(*key, payload, probe, version="A01-oracle-v1")
                self.assertTrue(old["passed"])
                self.assertNotIn("first_unsupported_tick", old["phases"]["lift"])
                new = grade(*key, payload, probe)
                self.assertFalse(new["passed"])
                self.assertEqual(new["first_failure"], stage)
                if field:
                    self.assertEqual(new["phases"]["lift"][field], air_tick)
            zero = np.empty((0, 7))
            empty = grade(*key, payload, dict(raw, contacts=zero))
            self.assertFalse(empty["checks"]["grasp"])
            self.assertFalse(empty["checks"]["settle"])
            displaced = raw["qpos"].copy()
            displaced[-1, 16] += .1
            failed = grade(*key, payload, dict(raw, qpos=displaced))
            self.assertEqual(failed["first_failure"], "settle")
            invalid = raw["qvel"].copy()
            invalid[-1, 0] = np.nan
            with self.assertRaises(ValueError):
                grade(*key, payload, dict(raw, qvel=invalid))
            contact = [0., env.m.geom("i10H_jaw0_pad").id, env.m.geom("neighbor1").id,
                       1., 0., 0., 0.]
            unsafe = dict(raw, contacts=np.vstack([contact, raw["contacts"]]))
            self.assertFalse(grade(*key, payload, unsafe)["checks"]["collision_free"])


if __name__ == "__main__":
    unittest.main()
