"""Geometric top grasps and common workspace search. All lengths in metres."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import math
import numpy as np
import mujoco as mj
from .station import geometry, clip, cell, Z


def rz(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def sense(d):
    # Quantised pose. No access to future states or stored command tapes.
    p = np.round(d.qpos[-7:-4], 4)
    mat = np.empty(9)
    mj.mju_quat2Mat(mat, d.qpos[-4:])
    R = mat.reshape(3, 3)
    yaw = math.atan2(R[1, 0], R[0, 0])
    return p, R, yaw


@dataclass(frozen=True)
class Grip:
    x: float
    y: float
    z: float
    width: float
    quality_cost: float

    def offset(self):
        return np.array([self.x, self.y, self.z])

    def json(self):
        return {k: round(float(v), 7) for k, v in asdict(self).items()}


def grasps(short, m, d):
    v, f, edges = geometry(short)
    p, R, yaw = sense(d)
    local = rz(-yaw) @ R
    cloud = v @ local.T
    com = local @ m.body("payload").ipos
    low = cloud[:, 2].min()
    x0, x1 = cloud[:, 0].min(), cloud[:, 0].max()
    # The OEM arm carries a parallel jaw with a 25 mm long pad. Slice
    # triangles at both sides of the pad rather than sampling one vertex.
    choices = []
    for x in np.linspace(x0 + 0.015, x1 - 0.015, 37):
        b = clip(cloud, edges, x - 0.0125, x + 0.0125)
        if len(b) < 4:
            continue
        left, right = b[:, 1].min(), b[:, 1].max()
        width = right - left
        if not 0.011 < width < 0.090:
            continue
        sides = [b[b[:, 1] < left + 0.0017], b[b[:, 1] > right - 0.0017]]
        edge_z = [(e[:, 2].min() + e[:, 2].max()) * 0.5 for e in sides]
        central_height = np.mean(edge_z)
        z = max(low + 0.0058, central_height - 0.0085)
        if not all(np.any((s[:, 2] > z - 0.0025) & (s[:, 2] < z + 0.0195)) for s in sides):
            continue
        # Low taper means the pads can develop opposing normal forces.
        # Prefer long supporting patches and low lever arms about the COM.
        span = sum(np.ptp(s[:, 0]) for s in sides)
        eccentric = abs(x - com[0]) + 0.50 * abs(0.5 * (left + right) - com[1])
        mismatch = abs(edge_z[0] - edge_z[1])
        cost = 0.55 * eccentric + 0.9 * (0.05 - span) + 0.8 * mismatch
        cost += 0.18 * abs(width - 0.042)
        choices.append(Grip(float(x), float((left + right) * 0.5), float(z), float(width), float(cost)))
    if not choices:
        raise ValueError("no feasible station across payload")
    return sorted(choices, key=lambda a: a.quality_cost)


def proposals(short, m, d, route):
    g = grasps(short, m, d)
    if route == "direct":
        # Separate pad/palm volumes. Include the second grasp in planning the first.
        candidates = [(a, b) for a in g for b in g if b.x - a.x > 0.050]
        return sorted(
            candidates,
            key=lambda pair: sum(c.quality_cost for c in pair)
            + 0.18 * abs(pair[1].x + pair[0].x)
            + 0.05 * abs(pair[0].y - pair[1].y),
        )
    return [(a, a) for a in g]


def solve(short, m, d, route, pair):
    pos, R, yaw = sense(d)
    v, _, _ = geometry(short)
    low = (v @ R.T)[:, 2].min()
    # A flat middle table has its own 404 x 360 mm support. Search both
    # the region over it and an object-scaled height for an air exchange.
    candidates = []
    for turn in (yaw * 0.45, 0.0, -0.14, 0.14):
        # Centre the pair's opposed tool positions on the balanced carry point.
        midpoint = (pos[:2] + [cell.GOAL, 0.0]) * 0.5
        reach_center = midpoint - (rz(turn) @ (pair[0].offset() + pair[1].offset()) * 0.5)[:2]
        envelope = v @ R.T @ rz(turn - yaw).T
        lo, hi = envelope[:, :2].min(0), envelope[:, :2].max(0)
        for x in reach_center[0] + np.array([-0.06, -0.03, 0.0, 0.03, 0.06]):
            for y in reach_center[1] + np.array([-0.045, 0.0, 0.045]):
                if route == "relay" and (
                    np.any(hi + [x, y] > [0.191, 0.166]) or np.any(lo + [x, y] < [-0.191, -0.166])
                ):
                    continue
                if abs(x) > 0.105 or abs(y) > 0.10:
                    continue
                levels = (
                    (Z - low + 0.0015,)
                    if route == "relay"
                    else (Z - low + 0.105, Z - low + 0.145, Z - low + 0.180)
                )
                for z in levels:
                    dest = np.array([x, y, z])
                    a, b = (dest + rz(turn) @ g.offset() for g in pair)
                    try:
                        q = np.r_[cell.ik(0, a, turn), cell.ik(1, b, turn)]
                    except ValueError:
                        continue
                    margin = np.min(
                        np.minimum(
                            q - m.jnt_range[[0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13], 0],
                            m.jnt_range[[0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13], 1] - q,
                        )
                    )
                    if margin < 0.04:
                        continue
                    # Prefer configurations with elbow margin, a short joint path
                    # and approximately balanced first and last transfer distances.
                    current = d.qpos[:16].reshape(2, 8)[:, :6].ravel()
                    cost = (
                        0.115 * np.linalg.norm(q - current)
                        + 0.3
                        * abs(np.linalg.norm(dest - pos) - np.linalg.norm(dest - [cell.GOAL, 0, pos[2]]))
                        + 0.09 * abs(turn - yaw)
                    )
                    cost += (
                        0.2 * np.linalg.norm(dest[:2] - reach_center)
                        + 0.15 * abs(y - pos[1])
                        + 0.06 * abs(turn)
                        + 0.02 * (abs(q[2] + 1.65) + abs(q[8] + 1.65))
                    )
                    candidates.append((float(cost), dest, turn, q))
    if not candidates:
        raise ValueError("no common workspace")
    test = mj.MjData(m)
    for cost, dest, turn, q in sorted(candidates, key=lambda p: p[0]):
        # Check the two arm meshes against each other and fixtures at the proposed
        # transfer. The actual simulation independently checks the full motion.
        feasible = True
        # Separate approaches on A. A direct handover must fit both arms at once.
        for active in [(0, 1)] if route == "direct" else [(0,), (1,)]:
            test.qpos[:] = d.qpos
            test.qpos[-7:-4] = dest
            mj.mju_mat2Quat(test.qpos[-4:], (rz(turn - yaw) @ R).ravel())
            for arm in active:
                test.qpos[8 * arm : 8 * arm + 6] = q[6 * arm : 6 * arm + 6]
                test.qpos[8 * arm + 6 : 8 * arm + 8] = cell.OPEN
            mj.mj_forward(m, test)
            # At pre-close the jaws must already clear the physical geometry.
            if test.ncon:
                feasible = False
        if feasible:
            return dest, turn, len(candidates)
    raise ValueError("no collision-free exchange")
