"""Offline map, localization, sensor and ROS interchange checks (no ROS installation needed)."""
import json
import math
import os
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from benchmark import ROOT
from benchmark.mobile import (
    APPROACH,
    DOOR,
    GOAL,
    START,
    WALL_HEIGHT,
    clearance,
    control,
    parking_margin,
    plan_path,
    prior_points,
)
from benchmark.mobile.follow import nav2_route
from benchmark.mobile.navigation import MAX_ACCEL, MAX_SPEED
from benchmark.mobile.ros import require_isolation
from benchmark.mobile.sensors import (
    OPTICAL_TO_BASE,
    OPTICAL_XYZW,
    MOUNT,
    backproject,
    clip_twist,
    horizontal_scan,
    inertial,
    intrinsics,
    kinematics,
)

DATA = ROOT / "benchmark_release" / "v1_1" / "mobile"


class TestNavigation(TestCase):
    def test_blocked_direct_route_and_feedback(self):
        self.assertLess(min(map(clearance, np.linspace(START, GOAL, 110))), 0.0)
        r = plan_path()
        self.assertEqual(r.waypoints[-2:], [APPROACH, GOAL])
        self.assertGreater(len(r.waypoints), 3)
        x = np.array(START)
        v = np.zeros(3)
        for i in range(1200):
            if i == 48:
                x += np.array([-0.015, 0.007, 0.02])
            nxt = np.array(control(x, v, r, dt=0.02))
            self.assertLessEqual(np.linalg.norm(nxt[:2]), MAX_SPEED + 1e-7)
            self.assertLessEqual(np.linalg.norm(nxt[:2] - v[:2]), MAX_ACCEL * 0.02 + 1e-7)
            v = nxt
            x += v * 0.02
            self.assertGreater(clearance(x), 0.0)
            if r.done:
                break
        self.assertTrue(r.done)
        self.assertGreater(parking_margin(x), 0.04)

    def test_invalid_cloud_and_blocked_lane(self):
        p = prior_points()
        with self.assertRaises(ValueError):
            plan_path(cloud=p[:, :2])
        with self.assertRaises(ValueError):
            plan_path(cloud=np.vstack([p, [-1.08, GOAL[1], 0.22]]))
        with self.assertRaises(ValueError):
            control(START, [0.0, np.nan, 0.0], plan_path())
        with self.assertRaises(ValueError):
            control(START, [0.0] * 3, plan_path(), dt=0)

    def test_corner_and_command_guards(self):
        self.assertAlmostEqual(parking_margin(GOAL), 0.046)
        self.assertLess(parking_margin((*GOAL[:2], math.pi / 4)), 0.0)
        self.assertLess(parking_margin((GOAL[0] - 0.06, *GOAL[1:])), 0.0)
        np.testing.assert_allclose(
            clip_twist([4.0, 0.0, 0.7], math.pi / 2), [0.0, 0.64, 0.5], atol=1.0e-10
        )
        with self.assertRaises(ValueError):
            clip_twist([0.0, 0.0, np.nan], 0.0)
        with patch.dict(os.environ, {"ROS_LOCALHOST_ONLY": "1", "ROS_DOMAIN_ID": "0"}):
            with self.assertRaises(RuntimeError):
                require_isolation()

    def test_prior_is_structural_and_door_open(self):
        data = (DATA / "structure.pcd").read_bytes().split(b"DATA binary\n", 1)[1]
        p = np.frombuffer(data, "<f4").reshape(-1, 3)
        np.testing.assert_array_equal(p, prior_points())
        self.assertAlmostEqual(p[:, 2].max(), WALL_HEIGHT)
        door = p[(p[:, 0] == -4.0) & (abs(p[:, 1] - DOOR[0]) < DOOR[1] * 0.49)]
        self.assertAlmostEqual(door[:, 2].min(), DOOR[2])

    def test_humble_export_and_invalid_nav2_path(self):
        data = json.loads((DATA / "ros2_humble.json").read_bytes())
        self.assertEqual(len(data["verified_topics"]), 12)
        self.assertTrue(data["byte_exact_image"] and data["byte_exact_depth"])
        self.assertFalse(data["stale_command_held"])
        plan = data["nav2"]
        self.assertGreater(plan["min_margin_m"], 0.0)
        self.assertEqual(nav2_route(plan).waypoints[-2:], [APPROACH, GOAL])
        with self.assertRaises(ValueError):
            nav2_route(dict(plan, path_m=[START[:2], APPROACH[:2]]))
        with self.assertRaises(ValueError):
            nav2_route(dict(plan, frame="odom"))
        result = json.loads((DATA / "nav2_docking.json").read_bytes())
        self.assertTrue(result["parked"] and result["payload_on_cart"])
        self.assertFalse(result["errors"])
        self.assertGreater(result["parking_margin_m"], 0.04)


class TestSensors(TestCase):
    def test_horizontal_rgbd_scan_and_partial_mapping(self):
        from benchmark.mobile.camera import PITCH

        # For a frontoparallel plane, reconstructed forward distance should be constant.
        limit, dist = horizontal_scan(np.ones((180, 320)) * math.cos(PITCH), intrinsics())
        self.assertEqual(len(dist), 241)
        np.testing.assert_allclose(
            dist * np.cos(np.linspace(-limit, limit, len(dist))), 1.0, atol=1.0e-6
        )
        result = json.loads((DATA / "slam" / "result.json").read_bytes())
        self.assertFalse(result["prior"])
        self.assertEqual(result["depth_frames_sent"], 64)
        cells = (DATA / "slam" / "local.pgm").read_bytes().split(b"255\n", 1)[1]
        self.assertEqual(len(cells), np.prod(result["size_wh"]))
        self.assertEqual(cells.count(0), result["occupied"])
        self.assertEqual(cells.count(254), result["free"])
        self.assertEqual(cells.count(205), result["unknown"])

    def test_optical_tf_and_backprojection(self):
        x, y, z, w = OPTICAL_XYZW
        skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        R = np.eye(3) + 2 * w * skew + 2 * skew @ skew
        np.testing.assert_allclose(R, OPTICAL_TO_BASE, atol=1e-12)
        points = backproject(np.array([[1.0, np.nan], [np.inf, 2.0]]), np.eye(3))
        np.testing.assert_allclose(points, [[0.0, 0.0, 1.0], [2.0, 2.0, 2.0]])

    def test_imu_and_body_motion(self):
        a, w = inertial(0.0, [0.0, 0.0, 2.0], [0.0, 0.0, 0.5])
        np.testing.assert_allclose(a, [-4 * MOUNT[0], 0.5 * MOUNT[0], 9.81])
        np.testing.assert_allclose(w, [0.0, 0.0, 2.0])
        reading = kinematics([0.0, 0.0, math.pi / 2], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        np.testing.assert_allclose(reading["twist"], [0.0, -1.0, 0.0], atol=1.0e-12)

    def test_public_sensor_frames_synchronized(self):
        summary = json.loads((DATA / "sensors.json").read_bytes())
        with np.load(DATA / "odometry_imu.npz") as series:
            self.assertEqual(len(series["time_s"]), summary["imu_frames"])
            self.assertTrue(np.all(np.diff(series["time_s"]) > 0))
            for j, f in enumerate(summary["frames"]):
                with np.load(DATA / f"frame_{j:02}.npz") as data:
                    self.assertEqual(
                        set(data.files),
                        {"rgb", "depth_m", "K", "time_s", "odom", "twist", "accel_m_s2", "gyro_rad_s"},
                    )
                    for key in series.files:
                        np.testing.assert_array_equal(data[key], series[key][f["index"]])
                    self.assertEqual(data["rgb"].shape, (180, 320, 3))
                    self.assertEqual(data["depth_m"].shape, (180, 320))
                    np.testing.assert_allclose(data["K"], intrinsics())
                    p = backproject(data["depth_m"], data["K"], 2)
                    self.assertEqual(len(p), f["valid_subsampled_points"])
                    self.assertGreater(len(p), 5000)
                    self.assertGreaterEqual(p[:, 2].min(), 0.2)
                    self.assertLessEqual(p[:, 2].max(), 3.0)
