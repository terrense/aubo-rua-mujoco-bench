"""Mobile task interface and a deterministic holonomic baseline, independent of ROS."""
from dataclasses import dataclass
from functools import lru_cache
from heapq import heappop, heappush
from math import ceil, cos, sin, hypot, atan2, sqrt, isfinite
import numpy as np

START = (-3.88, -1.65, 0.0)
GOAL = (-0.82, -0.135, 0.0)
APPROACH = (-1.45, -0.135, 0.0)
HALF_EXTENTS = (0.24, 0.212)
WALLS = (-4.0, 3.0, -3.0, 3.0)
WALL_HEIGHT = 5.0
DOOR = (-1.65, 1.60, 2.50)
CABINET = (-2.42, -1.18, 0.36, 0.54, 1.12)
PEDESTAL = (-0.91, 0.40, 0.165, 0.165, 0.535)
KEEP_OUT_X = -0.46
RADIUS = hypot(*HALF_EXTENTS)
GRID = 0.05
ORIGIN = (-4.525, -3.075)
SHAPE = (123, 152)
MAX_SPEED = 0.64
MAX_ACCEL = 0.66
PADDING = 0.028


def pose_twist(data):
    return np.asarray(START) + data.qpos[16:19], data.qvel[16:19].copy()


def parking_margin(pose):
    """Signed minimum clearance of the oriented body box to the painted inner edges."""
    x, y, yaw = pose
    a, b = HALF_EXTENTS
    c, s = abs(cos(yaw)), abs(sin(yaw))
    return float(min(0.291 - abs(x - GOAL[0]) - a * c - b * s, 0.258 - abs(y - GOAL[1]) - b * c - a * s))


def clearance(pose):
    """Conservative swept-disc margin to the walls, fixtures and eastern equipment boundary."""
    x, y = pose[:2]
    left, right, bottom, top = WALLS
    y0, w, _ = DOOR
    margin = min(y - bottom, top - y, KEEP_OUT_X - x, hypot(x - left, max(0.0, w / 2 - abs(y - y0))))
    for bx, by, sx, sy, _ in (CABINET, PEDESTAL):
        margin = min(margin, hypot(max(abs(x - bx) - sx, 0.0), max(abs(y - by) - sy, 0.0)))
    return float(margin - RADIUS)


def _edge(x0, y0, x1, y1, zlow, zhigh):
    n = ceil(hypot(x1 - x0, y1 - y0) / GRID)
    zs = np.linspace(zlow, zhigh, ceil((zhigh - zlow) / 0.10) + 1)
    return np.column_stack(
        (
            np.tile(np.linspace(x0, x1, n + 1), len(zs)),
            np.tile(np.linspace(y0, y1, n + 1), len(zs)),
            np.repeat(zs, n + 1),
        )
    )


@lru_cache(maxsize=1)
def prior_points():
    """Static structural prior, no dynamic robots or payloads. Map frame +Z up."""
    left, right, bottom, top = WALLS
    y, w, h = DOOR
    low, high = y - w / 2, y + w / 2
    chunks = [
        _edge(left, bottom, left, low, 0, WALL_HEIGHT),
        _edge(left, high, left, top, 0, WALL_HEIGHT),
        _edge(left, low, left, high, h, WALL_HEIGHT),
        _edge(right, bottom, right, top, 0, WALL_HEIGHT),
        _edge(left, bottom, right, bottom, 0, WALL_HEIGHT),
        _edge(left, top, right, top, 0, WALL_HEIGHT),
    ]
    for x, y, a, b, h in (CABINET, PEDESTAL):
        for sign in (-1, 1):
            chunks.append(_edge(x + sign * a, y - b, x + sign * a, y + b, 0, h))
            chunks.append(_edge(x - a, y + sign * b, x + a, y + sign * b, 0, h))
    p = np.unique(np.vstack(chunks).astype("<f4"), axis=0)
    p.setflags(write=False)
    return p


def _index(x, y):
    return round((y - ORIGIN[1]) / GRID - 0.5), round((x - ORIGIN[0]) / GRID - 0.5)


def _xy(i, j):
    return (ORIGIN[0] + (j + 0.5) * GRID, ORIGIN[1] + (i + 0.5) * GRID)


def occupancy(points):
    """Project relevant obstacle heights. Mark restricted equipment zone as non-traversable."""
    p = np.asarray(points)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError("expected XYZ prior")
    grid = np.zeros(SHAPE, dtype=bool)
    for x, y in np.unique(p[(p[:, 2] > 0.035) & (p[:, 2] < 0.55), :2], axis=0):
        i, j = _index(float(x), float(y))
        if 0 <= i < SHAPE[0] and 0 <= j < SHAPE[1]:
            grid[i, j] = True
    y, x = np.indices(SHAPE)
    x0, y0 = _xy(y, x)
    grid |= (x0 >= KEEP_OUT_X) | (y0 <= WALLS[2]) | (y0 >= WALLS[3])
    for cx, cy, a, b, _ in (CABINET, PEDESTAL):
        grid |= (abs(x0 - cx) <= a) & (abs(y0 - cy) <= b)
    return grid


def inflate(grid, *, padding=PADDING):
    blocked = grid.copy()
    if not isfinite(padding) or padding < 0:
        raise ValueError("invalid obstacle padding")
    r = RADIUS + padding
    pad = ceil(r / GRID)
    padded = np.pad(grid, pad, constant_values=False)
    rows, cols = grid.shape
    for i in range(-pad, pad + 1):
        for j in range(-pad, pad + 1):
            if hypot(i, j) * GRID <= r:
                blocked |= padded[pad + i : pad + i + rows, pad + j : pad + j + cols]
    blocked[:, : _index(WALLS[0], 0)[1]] = True
    return blocked


def _visible(a, b, grid):
    n = max(1, ceil(hypot(a[0] - b[0], a[1] - b[1]) / (GRID * 0.25)))
    for k in range(n + 1):
        q = tuple(a[d] + (b[d] - a[d]) * k / n for d in (0, 1))
        i, j = _index(*q)
        if not (0 <= i < SHAPE[0] and 0 <= j < SHAPE[1]) or grid[i, j] or clearance(q) < 0.010:
            return False
    return True


def _path(start, goal, grid):
    src, dst = _index(*start), _index(*goal)
    for a in (start, goal):
        if not _visible(a, a, grid):
            raise ValueError("endpoint blocked or outside map")
    if _visible(start, goal, grid):
        return [start, goal]
    costs = {src: 0.0}
    prev = {}
    heap = [(0.0, 0.0, src)]
    while heap:
        _, cost, p = heappop(heap)
        if cost > costs[p]:
            continue
        if p == dst:
            break
        i, j = p
        for di, dj in ((-1, 0), (0, 1), (1, 0), (0, -1), (-1, -1), (-1, 1), (1, 1), (1, -1)):
            q = (i + di, j + dj)
            if not (0 <= q[0] < SHAPE[0] and 0 <= q[1] < SHAPE[1]) or grid[q]:
                continue
            if grid[i, q[1]] or grid[q[0], j]:
                continue
            new = cost + hypot(di, dj)
            if new < costs.get(q, float("inf")):
                prev[q] = p
                costs[q] = new
                heappush(heap, (new + hypot(q[0] - dst[0], q[1] - dst[1]), new, q))
    if dst not in costs:
        raise ValueError("no collision-free path")
    points = [goal]
    p = dst
    while p != src:
        p = prev[p]
        if p != src:
            points.append(_xy(*p))
    out = [start]
    while points:
        for i, p in enumerate(points):
            if _visible(out[-1], p, grid):
                out.append(p)
                points = points[:i]
                break
        else:
            raise ValueError("no safe shortcut")
    return out


@dataclass
class Route:
    waypoints: list
    index: int = 1
    done: bool = False


def plan_path(start=START, goal=GOAL, *, cloud=None):
    """Inflate the point-cloud-derived prior, then route to a mandatory straight final approach."""
    if not all(isfinite(x) for x in (*start, *goal)):
        raise ValueError("invalid pose")
    grid = inflate(occupancy(prior_points() if cloud is None else cloud))
    s, g = tuple(start[:2]), tuple(goal[:2])
    if g[0] > APPROACH[0] and s[0] < APPROACH[0] and abs(g[1] - GOAL[1]) < 0.01:
        path = _path(s, APPROACH[:2], grid)
        if not _visible(APPROACH, g, grid):
            raise ValueError("parking lane blocked")
        path.append(g)
    else:
        path = _path(s, g, grid)
    return Route([(x, y, float(goal[2])) for x, y in path])


def control(pose, twist, route, dt=0.02):
    """Velocity command in map frame; saturate acceleration, brake before each waypoint."""
    if not (0 < dt <= 0.1) or not all(isfinite(v) for v in (*pose, *twist)):
        raise ValueError("invalid controller input")
    x, y, yaw = pose
    vx, vy, w = twist
    if route.done:
        return (0.0, 0.0, 0.0)
    if clearance(pose) < 0:
        raise ValueError("footprint encroaches on exclusion zone")
    tx, ty, theta = route.waypoints[route.index]
    dist = hypot(tx - x, ty - y)
    err = atan2(sin(theta - yaw), cos(theta - yaw))
    final = route.index == len(route.waypoints) - 1
    if not final and dist < 0.008 and hypot(vx, vy) < 0.06:
        route.index += 1
        return control(pose, twist, route, dt)
    if final and dist < 0.0015 and abs(err) < 0.003 and hypot(vx, vy) < 0.004 and abs(w) < 0.004:
        route.done = True
        return (0.0, 0.0, 0.0)
    speed = min(MAX_SPEED, 4.0 * dist, sqrt(1.45 * MAX_ACCEL * dist))
    ratio = speed / max(dist, 1e-9)
    dx, dy = (tx - x) * ratio - vx, (ty - y) * ratio - vy
    alpha = min(1.0, MAX_ACCEL * dt / max(hypot(dx, dy), 1e-9))
    return (float(vx + dx * alpha), float(vy + dy * alpha), float(max(-0.50, min(0.50, 3.0 * err))))
