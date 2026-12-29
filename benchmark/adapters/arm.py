"""Compile public RGB measurements into one bounded, open-loop AUBO motion.

This CPU compiler uses only the fixed robot calibration, a stationary encoder
sample and the two measured silhouettes. No physical contact or collision
outcome is inferred here. Both backends must verify those independently.
"""
import numpy as np

from benchmark.adapters import aubo_ik as L
from benchmark.adapters.aubo import DT, PAD_HALF_M, PHASES, profile


# Simulated i10H drives from llm/sim/oldcell.py, model_for, blob 3747e5d6.
# Rail speed is a bound on this simulated command, not an OEM hardware limit.
_KD_KP = np.array([1550., 1800., 760., 130., 100., 70., 17., 17.]) / np.array(
    [62000., 70000., 48000., 9700., 8800., 7700., 2500., 2500.])
_MAX_RAIL_M_S = .33
_PAD_BELOW_TCP_M = .0115 - .0085
_MIN_CLEARANCE_M = .002
_GRASP_TCP_M = .012


def _upright_tcp(q):
    """Invert the i10H top-down IK branch using only measured arm joints."""
    base_angle, shoulder, elbow, _, _, wrist = q[:6]
    yaw = base_angle - np.pi / 2 - wrist
    radial = .647 * np.sin(shoulder) + .6005 * np.sin(shoulder-elbow) + .1025
    rise = .647 * np.cos(shoulder) + .6005 * np.cos(shoulder-elbow)
    c, s = np.cos(base_angle-np.pi), np.sin(base_angle-np.pi)
    tcp = np.array(L.BASE[0]) + np.array([
        radial*c - .2013*s + L.SHIFT*np.cos(yaw),
        radial*s + .2013*c + L.SHIFT*np.sin(yaw),
        rise - L.REACH - .094 + .1632,
    ])
    if not np.allclose(L.ik(0, tcp, yaw), q[:6], atol=.001, rtol=0.):
        raise ValueError("expected an upright i10H starting pose")
    return np.r_[tcp, yaw]


def _rectangle(row):
    center = np.asarray(row["center_m"], dtype=float)
    size = np.asarray(row["size_m"], dtype=float)
    yaw = row["yaw_rad"]
    if (center.shape != (3,) or size.shape != (2,) or not np.isfinite(center).all()
            or not np.isfinite(size).all() or not size[0] >= size[1] > 0.):
        raise ValueError("invalid projected dimensions")
    if yaw is None:
        if size[0] / size[1] >= 1.1:
            raise ValueError("missing major axis")
        yaw = 0.  # No preferred axis for a near-square silhouette.
    if not np.isfinite(yaw) or abs(yaw) > np.pi / 2:
        raise ValueError("invalid projected angle")
    return center[:2], size, float(yaw)


def _check(rows, q0, desc):
    if rows.shape != (sum(PHASES.values()), 16) or not np.isfinite(rows).all():
        raise ValueError("invalid control schedule")
    bounds = np.asarray([joint[1:3] for joint in desc])
    if ((rows < bounds[:, 0]) | (rows > bounds[:, 1])).any():
        raise ValueError("joint or rail range")
    speed = np.abs(np.diff(rows, axis=0, prepend=q0[None])) / DT
    limits = np.array([j[3] if j[3] is not None else _MAX_RAIL_M_S for j in desc])
    if (speed > limits).any():
        raise ValueError("drive rate limit")


def motion(joints, part, zone, table_z_m):
    """Return [2926,16] compensated position drives in native actuator order.

    The active arm starts above the table. Inactive joints hold the measured
    initial positions. The contour width is a single-view estimate. Preload
    is applied symmetrically to the two rails and may fail on irregular parts.
    """
    q0 = np.asarray(joints, dtype=float)
    if q0.shape != (16,) or not np.isfinite(q0).all() or not np.isfinite(table_z_m):
        raise ValueError("invalid encoders or work plane")
    desc = profile()
    if any(not lo <= x <= hi for x, (_, lo, hi, _) in zip(q0, desc, strict=True)):
        raise ValueError("starting position outside limits")
    xy, size, yaw = _rectangle(part)
    target, zone_size, zone_yaw = _rectangle(zone)
    if size[1] >= 2 * (L.OPEN - PAD_HALF_M) or (size > zone_size).any():
        raise ValueError("estimated part does not fit opening or destination")
    # Resolve pi symmetry before interpolation, avoiding a half-turn in transit.
    zone_yaw = yaw + (zone_yaw - yaw + np.pi/2) % np.pi - np.pi/2
    closed = max(.006, size[1] / 2 + PAD_HALF_M - .0045)
    z = float(table_z_m)
    top = _upright_tcp(q0)
    if top[2] < z + .10:
        raise ValueError("insufficient approach clearance")
    # A compact contour can be held across either pair of faces. Prefer the
    # smaller wrist rotation if the wider span fits and the destination still
    # accommodates both dimensions. The same rate checks apply to either path.
    cross = yaw - np.copysign(np.pi/2, yaw)
    if (size[0] < 2*(L.OPEN-PAD_HALF_M) and size[0] <= zone_size[1]
            and size[0]/size[1] <= 1.4 and abs(cross-top[3]) < abs(yaw-top[3])):
        yaw = cross
        zone_yaw = yaw + (zone_yaw - yaw + np.pi/2) % np.pi - np.pi/2
        closed = max(.006, size[0] / 2 + PAD_HALF_M - .0045)
    pose = np.r_[top, q0[6:8]]
    heights = []
    blocks = []
    initial_bias = q0[:6] - L.ik(0, top[:3], top[3])

    def move(n, xy, height, angle, rail):
        nonlocal pose
        goal = np.r_[xy, z + height, angle, rail, rail]
        t = np.arange(1, n+1, dtype=float)[:, None] / n
        mix = t**3 * (10. - 15.*t + 6.*t*t)
        path = pose + mix * (goal - pose)
        heights.append(float(path[:, 2].min()))
        rows = np.tile(q0, (n, 1))
        rows[:, :6] = L.ik(0, path[:, :3], path[:, 3])
        if not blocks:
            rows[:, :6] += (1.-mix) * initial_bias
        rows[:, 6:8] = path[:, 4:6]
        blocks.append(rows)
        pose = goal

    def hold(n):
        blocks.append(np.repeat(blocks[-1][-1:], n, axis=0))

    try:
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            move(360, xy, .180, yaw, L.OPEN)
            move(315, xy, _GRASP_TCP_M, yaw, L.OPEN)
            hold(28)
            move(170, xy, _GRASP_TCP_M, yaw, closed)
            hold(75)
            move(350, xy, .181, yaw, closed)
            hold(50)
            move(430, target, .177, zone_yaw, closed)
            hold(30)
            move(360, target, _GRASP_TCP_M + .0014, zone_yaw, closed)
            hold(38)
            move(145, target, _GRASP_TCP_M + .0014, zone_yaw, L.OPEN)
            move(265, target, .190, zone_yaw, L.OPEN)
            hold(310)
    except FloatingPointError as exc:
        raise ValueError("unreachable or nonfinite path") from exc
    if min(heights) - _PAD_BELOW_TCP_M < z + _MIN_CLEARANCE_M:
        raise ValueError("unsafe nominal finger height")
    rows = np.vstack(blocks)
    _check(rows, q0, desc)
    ctrl = rows.copy()
    ctrl[:, :8] += np.diff(rows[:, :8], axis=0, prepend=q0[None, :8]) * (_KD_KP / DT)
    _check(ctrl, q0, desc)
    return ctrl
