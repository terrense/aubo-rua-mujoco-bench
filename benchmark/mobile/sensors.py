"""Calibrated ideal RGB-D and strapdown inertial observations from current or recorded poses."""
import math
import numpy as np
from .camera import FOV_Y, MOUNT, PITCH, CAMERA

# Camera optical frame +x right, +y down, +z forward in base_link (X forward, Y left).
_s, _c = math.sin(PITCH), math.cos(PITCH)
OPTICAL_TO_BASE = np.array([[0.0, -_s, _c], [-1.0, 0.0, 0.0], [0.0, -_c, -_s]])
_q, _r = math.cos(PITCH / 2), math.sin(PITCH / 2)
OPTICAL_XYZW = (-(_q + _r) / 2, (_q + _r) / 2, (-_q + _r) / 2, (_q - _r) / 2)


def intrinsics(width=320, height=180):
    f = height / (2 * math.tan(math.radians(FOV_Y) / 2))
    return np.array([[f, 0.0, 0.5 * (width - 1)], [0.0, f, 0.5 * (height - 1)], [0.0, 0.0, 1.0]])


def backproject(depth, K, stride=1):
    """Unorganized optical-frame cloud, metres. Omit invalid depths."""
    if stride < 1:
        raise ValueError("stride must be positive")
    v, u = np.indices(depth.shape)[:, ::stride, ::stride]
    z = depth[::stride, ::stride]
    valid = (z > 0.0) & np.isfinite(z)
    z = z[valid]
    x = (u[valid] - K[0, 2]) * z / K[0, 0]
    y = (v[valid] - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], axis=1).astype("<f4")


def horizontal_scan(depth, K, rays=241):
    """Sample horizontal rays in the level IMU frame from the downward-facing RGB-D camera."""
    height, width = depth.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    row = round(cy - fy * math.tan(PITCH))
    if rays < 2 or not 0 <= row < height:
        raise ValueError("level scan outside image")
    limit = math.atan(min(cx, width - 1 - cx) * _c / fx)
    theta = np.linspace(-limit, limit, rays)
    u = np.rint(cx - fx * np.tan(theta) / _c).astype(int)
    ranges = depth[row, u] / (_c * np.cos(theta))
    ranges[~np.isfinite(ranges) | (ranges < 0.2) | (ranges > 3.0)] = np.nan
    return limit, ranges.astype("f4")


def inertial(yaw, vel, acc):
    """Ideal proper acceleration including gravity, tangential and centripetal terms, body axes."""
    c, s = math.cos(yaw), math.sin(yaw)
    wx, wy, alpha = acc
    omega = vel[2]
    accel = np.array(
        [c * wx + s * wy - omega ** 2 * MOUNT[0], -s * wx + c * wy + alpha * MOUNT[0], 9.81]
    )
    return accel, np.array([0.0, 0.0, omega])


def kinematics(q, v, a):
    # The MJCF joint offsets use the doorway as zero. Publish ideal odometry, not the target's pose.
    yaw = q[2]
    c, s = math.cos(yaw), math.sin(yaw)
    linear, gyro = inertial(yaw, v, a)
    return dict(
        odom=np.array(q),
        twist=np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]]),
        accel_m_s2=linear,
        gyro_rad_s=gyro,
    )


class Camera:
    """Separate scene data prevents camera rendering from changing the live integration state."""

    def __init__(self, model, width=320, height=180):
        import mujoco as mj
        import copy

        if (
            width <= 0
            or height <= 0
            or width > model.vis.global_.offwidth
            or height > model.vis.global_.offheight
        ):
            raise ValueError("invalid framebuffer dimensions")
        self.m = copy.copy(model)
        self.d = mj.MjData(self.m)
        self.K = intrinsics(width, height)
        self.renderer = mj.Renderer(self.m, height=height, width=width)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.renderer.close()

    def observe(self, time, qpos, qvel, accel, drive=False, blink=False):
        import mujoco as mj

        d = self.d
        d.time = float(time)
        d.qpos[:], d.qvel[:] = qpos, qvel
        mj.mj_forward(self.m, d)
        for i in (0, 1):
            self.m.geom("lamp" + str(i)).rgba[:] = (0.06, 1, 0.18, 1) if drive else (1, 0.78, 0.015, 1)
            self.m.geom("alert" + str(i)).rgba[:] = (
                (1.0, 0.01, 0.02, 1) if blink else (0.30, 0.04, 0.045, 1)
            )
        r = self.renderer
        r.update_scene(d, camera=CAMERA)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        try:
            depth = r.render().copy()
        finally:
            r.disable_depth_rendering()
        depth[(depth < 0.20) | (depth > 3.0)] = np.nan
        return dict(
            time_s=d.time,
            rgb=rgb,
            depth_m=depth,
            K=self.K.copy(),
            **kinematics(qpos[16:19], qvel[16:19], accel)
        )


def clip_twist(body, yaw):
    """Bound simulated body-frame velocity, then rotate to workshop world coordinates."""
    vals = np.asarray(body, float)
    if vals.shape != (3,) or not np.all(np.isfinite(vals)):
        raise ValueError("cmd_vel must be finite")
    x, y, w = vals
    m = max(1.0, math.hypot(x, y) / 0.64)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([(c * x - s * y) / m, (s * x + c * y) / m, np.clip(w, -0.5, 0.5)])
