"""Build a MuJoCo station with archived AUBO/RoboTwin assets and a public adapter.

The scene describes physical equipment, poses and controller calibration. Episode
splits, faults, policy selection and scoring belong outside this module.
"""
import copy
import math
import sys
from functools import lru_cache
from pathlib import Path
from types import FunctionType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "llm", ROOT / "llm" / "sim"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import baseline
import line_cell
import line_run
import oldcell
from base_adapter import BaseAdapter
from line_adapter import LineAdapter

from .schema import SCENES

ITEMS = {item["object_id"]: item for item in oldcell.ITEMS}
NEST_YAW = 22.0
NEST_RISE = 0.020
PORTAL_TOP = 0.844
LINE_SPEED = 0.082
WINDOW_TOP = 0.775
INSTRUCTIONS = {
    "nest": "中转台 A 安装了抬高 20 毫米的定位夹具，沿标记的 22 度方向放稳后再换臂。中转技能已适配夹具。",
    "portal": "中间有防护隔板，共持时物体底部必须高于 0.844 米，空中交接技能已适配高度。",
    "slow_line": "本工位经低净空检测通道输送，额定速度为每秒 82 毫米。使用到位信号与实际带速确认状态。",
}


def _bind(fn, **dependencies):
    """Reuse archived Python factories without mutating any shared module globals."""
    namespace = {**fn.__globals__, **dependencies}
    return FunctionType(fn.__code__, namespace, fn.__name__, fn.__defaults__, fn.__closure__)


def _bench_fixture(root, layout):
    oldcell.fixture(root)
    world = root.find("worldbody")

    def solid(name, pos, size, colour):
        return oldcell.box(world, pos, size, colour, name=name, contype=1, conaffinity=31)

    if layout == "portal":
        # Collidable cross-bar forces a higher handoff than the standard table pose.
        height = PORTAL_TOP - oldcell.Z
        solid(
            "portal_shield",
            (0, 0, oldcell.Z + height / 2),
            (0.041, 0.219, height / 2),
            ".31 .71 .83 .65",
        )
        for sign in (-1, 1):
            solid(f"portal_post{sign}", (0, sign * 0.234, 0.489), (0.048, 0.015, 0.489), oldcell.STEEL)
            oldcell.decor(world, (0, sign * 0.234, 0.98), (0.05, 0.017, 0.003), oldcell.GOLD)
        oldcell.decor(world, (0, 0, PORTAL_TOP), (0.042, 0.22, 0.0005), oldcell.GOLD)
    elif layout == "nest":
        # Replace the flat centre with a higher support face and four hard corner stops.
        table = world.find("geom[@name='table_A']")
        table.set("size", oldcell.vec([0.202, 0.18, 0.018 + NEST_RISE / 2]))
        table.set("pos", oldcell.vec([0, 0, oldcell.Z - 0.018 + NEST_RISE / 2]))
        table.set("rgba", ".36 .51 .62 1")
        yaw = math.radians(NEST_YAW)
        c, s = math.cos(yaw), math.sin(yaw)
        for i in (-1, 1):
            for j in (-1, 1):
                x, y = 0.171 * i, 0.064 * j
                stop = solid(
                    f"nest_stop{i}_{j}",
                    (x * c - y * s, x * s + y * c, 0.733),
                    (0.007, 0.014, 0.013),
                    oldcell.GOLD,
                )
                stop.set("euler", oldcell.vec([0, 0, yaw]))
            stripe = oldcell.decor(
                world, (-0.053 * i * s, 0.053 * i * c, 0.72015), (0.158, 0.0015, 0.00015), ".91 .97 1 1"
            )
            stripe.set("euler", oldcell.vec([0, 0, yaw]))


def _slow_fixture(root):
    line_cell.fixture(root)
    world = root.find("worldbody")
    # A second solid lintel below the original aperture reduces clear height to 110 mm.
    h = (0.825 - WINDOW_TOP) / 2
    oldcell.box(
        world,
        (line_cell.WALL, 0, WINDOW_TOP + h),
        (0.035, 0.188, h),
        ".86 .38 .10 1",
        name="gauge_lintel",
        contype=1,
        conaffinity=7,
    )
    for side in (-1, 1):
        oldcell.box(
            world,
            (line_cell.WALL, side * 0.158, 0.669),
            (0.035, 0.018, 0.106),
            ".20 .39 .52 1",
            name=f"gauge_guide{side}",
            contype=1,
            conaffinity=7,
        )


class _BenchEpisode(baseline.Episode):
    """Change transfer motions only. Keep the same IK, dynamics, sensing and gripper."""

    def execute(self, act):
        k = act["skill"]
        if k not in ("stage", "present"):
            return super().execute(act)
        self.up(0, 0.204)
        if k == "stage":
            theta = math.radians(NEST_YAW)
            c, s = math.cos(theta), math.sin(theta)
            x = c * self.dx[0] - s * self.cy[0]
            y = s * self.dx[0] + c * self.cy[0]
            self.move(0, [x, y, oldcell.Z + 0.204], angle=theta)
            self.move(0, [x, y, self.center_z + NEST_RISE], 1.0)
            self.wait(0.12)
            self.open(0)
            self.up(0)
            self.move(0, self.start[0], angle=0.0)
        else:
            self.move(0, [self.dx[0], self.cy[0], oldcell.Z + 0.204], angle=0.0)
            self.move(0, [self.dx[0], self.cy[0], self.center_z + 0.166], 0.5)
            self.wait(0.22)
        return dict(status="completed", skill=k, arm=act["arm"])


class _SlowLine(line_run.Line):
    tick = _bind(line_run.Line.tick, SPEED=LINE_SPEED)


@lru_cache(maxsize=5)
def _template(layout, object_id):
    """Compile once per process and adjacent case group. Never run the template itself."""
    item = ITEMS[object_id]
    if layout == "conveyor":
        return line_cell.model_for(item)
    if layout == "slow_line":
        return _bind(line_cell.model_for, fixture=_slow_fixture)(item)
    if layout == "bench":
        return oldcell.model_for(item)
    return _bind(oldcell.model_for, fixture=lambda root: _bench_fixture(root, layout))(item)


def build_model(scene_id, item):
    """Return an independent MjModel, also suitable for replay and rendering."""
    if scene_id not in SCENES:
        raise ValueError(f"Unknown station: {scene_id}")
    key = item["object_id"] if isinstance(item, dict) else str(item)
    object_id = next((obj for obj in ITEMS if obj == key or obj.split("_")[0] == key), None)
    if object_id is None:
        raise ValueError(f"Unknown item: {key}")
    return copy.copy(_template(scene_id, object_id))


def build_scene(scene_id, route, item, seed, condition="clean"):
    """Reset one scene. The returned object follows the original MuJoCo adapter contract."""
    if route not in SCENES.get(scene_id, ()):
        raise ValueError(f"Unsupported station and route: {scene_id} / {route}")
    key = item["object_id"] if isinstance(item, dict) else str(item)
    model = build_model(scene_id, key)
    asset = copy.deepcopy(next(v for k, v in ITEMS.items() if k == key or k.split("_")[0] == key))
    if route == "conveyor":
        env = LineAdapter.__new__(LineAdapter)
        init = _bind(
            LineAdapter.__init__,
            model_for=lambda _: model,
            Line=_SlowLine if scene_id == "slow_line" else line_run.Line,
        )
    else:
        env = BaseAdapter.__new__(BaseAdapter)
        local = SimpleNamespace(
            model_for=lambda _: model, Episode=baseline.Episode if scene_id == "bench" else _BenchEpisode
        )
        init = _bind(BaseAdapter.__init__, baseline=local)
    init(env, route, asset, seed, condition)
    env.scene_id = scene_id
    env.task += INSTRUCTIONS.get(scene_id, "")
    return env


def fixture_check(env):
    """Read physical evidence at the scene-specific milestone, never a policy label."""
    sim = env.sim
    if env.scene_id == "portal":
        frames = [
            q
            for _, q, _, _, flags in sim.hist
            if flags[0] and flags[1] and abs(q[-7]) < 0.035 and abs(q[-6]) < 0.030
        ]
        bottom = min((float(q[-5]) - sim.height / 2 for q in frames), default=None)
        return dict(
            ok=bottom is not None and bottom > PORTAL_TOP,
            minimum_bottom_m=bottom,
            shield_top_m=PORTAL_TOP,
            samples=len(frames),
        )
    if env.scene_id == "nest":
        if "on_A" not in sim.events:
            return dict(ok=False, yaw_deg=None)
        t = sim.events["on_A"]
        _, q, _, _, flags = min(sim.hist, key=lambda row: abs(row[0] - t))
        yaw = baseline.yaw_deg(q[-4:])
        bottom = float(q[-5]) - sim.height / 2
        ok = (
            flags[2] == 2
            and not any(flags[:2])
            and abs(yaw - NEST_YAW) < 3
            and abs(bottom - 0.720) < 0.006
        )
        return dict(ok=bool(ok), yaw_deg=yaw, target_deg=NEST_YAW, bottom_m=bottom)
    if env.scene_id == "slow_line":
        top = max(
            (
                float(q[-5]) + sim.h
                for _, q, _, _, flags in sim.hist
                if flags[2] == 2 and abs(q[-7] - line_cell.WALL) < 0.035
            ),
            default=None,
        )
        return dict(
            ok=top is not None and top < WINDOW_TOP, maximum_top_m=top, aperture_top_m=WINDOW_TOP
        )
    return dict(ok=True)
