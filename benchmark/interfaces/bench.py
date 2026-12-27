"""RUA skill and VLA action-chunk adapters over the same fixed-step MuJoCo workcell."""
from dataclasses import dataclass
import hashlib
import math
import tempfile
from pathlib import Path
import numpy as np
import mujoco as mj

from ..scenes import SCENES, build_scene, fixture_check
from ..visual import _Camera
from .roles import aubo, requirements
from .process import ProcessJudge, Witness
from bridge import play, Decide, Finish
from compare import Reference

# This calibration belongs to this backend, never the portable task or the policy.
from oldcell import Z, GOAL

SURFACE = {"cart": "source", "table_A": "intermediate", "table_B": "destination", "air": "air"}
APPEARANCE = ("nominal", "reduced_light", "shifted_camera", "blue_table", "combined")


def appearance(m, camera, variant):
    """One visual factor per reset, with no change to dynamics or the evaluator."""
    if variant not in APPEARANCE:
        raise ValueError(f"unknown visual factor {variant}")
    if variant in ("reduced_light", "combined"):
        m.light_diffuse[:] *= 0.32
        m.vis.headlight.diffuse[:] *= 0.32
        m.vis.headlight.ambient[:] *= 0.32
    if variant in ("shifted_camera", "combined"):
        m.cam(camera).pos[0] += 0.14
    if variant in ("blue_table", "combined"):
        m.geom("table_A").rgba[:3] = [0.13, 0.30, 0.56]


@dataclass(frozen=True)
class Task:
    scene: str = "bench"
    route: str = "direct"
    item: str = "018_microphone"
    seed: int = 47
    wording: str = "original"

    def build(self):
        if self.route not in SCENES.get(self.scene, ()) or self.route not in ("direct", "relay"):
            raise ValueError("shared physical track currently accepts tabletop direct and relay only")
        world = build_scene(self.scene, self.route, self.item, self.seed, "clean")
        if self.wording == "original":
            return world
        if self.wording != "conditional" or self.scene != "bench":
            raise ValueError("conditional phrases are calibrated for bench only")
        item = world.sim.item["label"]
        gate = (
            "只有右臂在空中稳稳接住以后，左臂才可以松手。过程中别碰桌面。"
            if self.route == "direct"
            else "先把它在桌面 A 放稳。两臂不能同时抓住它，左臂松开后再让右臂接手。"
        )
        world.task = f"从车筐取出{item}，由左臂递给右臂。{gate}最后放到桌面 B 并核验。"
        return world


def extract_witness(sim, actors=("i10h", "i5h"), *, goal_x=GOAL, surfaces=SURFACE):
    """This adapter reads actual contacts and velocities. No phase or policy labels."""
    x, y, z = sim.d.qpos[-7:-4]
    v = sim.d.qvel
    quiet = v[-6:-3] @ v[-6:-3] < 0.015 ** 2 and v[-3:] @ v[-3:] < 0.13 ** 2
    pose_ok = abs(x - goal_x) < 0.026 and abs(y) < 0.022 and abs(z - sim.center_z) < 0.006
    aligned = abs(sim.d.qpos[-4]) > math.cos(math.radians(1.5))
    return Witness(
        contact={key: (bool(sim.touch[i]), bool(sim.grip[i])) for i, key in enumerate(actors)},
        support=surfaces.get(sim.surf, "other"),
        lifted=bool(z > sim.center_z + 0.035),
        settled_intermediate=bool(quiet and abs(x) < 0.034 and abs(y) < 0.024),
        settled_destination=bool(quiet and pose_ok and aligned),
        errors=tuple(sim.errors),
    )


class Audit:
    """Private evidence stream shared by both tracks. The packet is never returned to the policy."""

    def __init__(self, world):
        s = world.sim
        self.world = world
        self.binding = aubo(world.caps)
        self.binding.bind(requirements(s.route), world.caps)
        self.judge = ProcessJudge(self.binding, s.route, s.m.opt.timestep, s.d.time)
        self.spec = mj.mjtState.mjSTATE_INTEGRATION
        self.buf = np.empty(mj.mj_stateSize(s.m, self.spec))
        mj.mj_getState(s.m, s.d, self.buf, self.spec)
        self.start = hashlib.sha256(self.buf.tobytes()).hexdigest()
        self.history = hashlib.sha256()
        self.controls = hashlib.sha256()

    def tick(self):
        s = self.world.sim
        self.judge.observe(extract_witness(s))
        mj.mj_getState(s.m, s.d, self.buf, self.spec)
        self.history.update(self.buf)
        self.controls.update(s.d.ctrl)

    def evidence(self):
        s = self.world.sim
        fixture = fixture_check(self.world)
        grade = self.judge.grade(fixture_ok=fixture["ok"])
        return dict(
            embodiment=self.binding.embodiment,
            start_state_sha256=self.start,
            integration_history_sha256=self.history.hexdigest(),
            reset_time_s=self.judge.start,
            controls_sha256=self.controls.hexdigest(),
            physics_ticks=self.judge.ticks,
            fixture=fixture,
            grade=grade,
            native_events=s.events.copy(),
        )


class LogicalPolicy:
    """Host-side adapter for a callback choosing a role.skill or declaring completion."""

    name = "role_skills"

    def __init__(self, task, world, callback):
        self.binding = aubo(world.caps)
        self.allowed = self.binding.bind(requirements(task.route), world.caps)
        self.callback = callback

    def reset(self):
        self.calls = 0

    def tokens_used(self):
        return 0

    def consume(self, receipt):
        pass

    def decide(self, view):
        public = self.binding.public_frame(view["payload"])
        # This adapter also canonicalizes actor names in this backend's free-text instruction.
        public["task"] = public["task"].replace("i10H", "giver").replace("i5H", "receiver")
        self.calls += 1
        choice = self.callback(public, tuple(sorted(self.allowed)))
        if type(choice) is bool:
            return Finish(choice)
        if not isinstance(choice, str) or choice not in self.allowed:
            return Finish(False, "unsupported logical action")
        return Decide(self.allowed[choice], {})


def skill_track(task, policy=None, *, choose=None):
    """Record actual servo commands at every RUA-driven physics tick, after the common reset."""
    world = task.build()
    monitor = Audit(world)
    s = world.sim
    sensor = s.sensor
    commands = []

    def sampled():
        sensor()
        monitor.tick()
        commands.append(s.d.ctrl.copy())

    s.sensor = sampled
    try:
        if choose is not None and policy is not None:
            raise ValueError("choose either a logical callback or a native policy")
        if choose is not None:
            agent = LogicalPolicy(task, world, choose)
        else:
            agent = Reference(task.route, s.objname) if policy is None else policy
        with tempfile.TemporaryDirectory() as folder:
            rt, verdict = play(world, agent, Path(folder))
    finally:
        del s.sensor
    evidence = monitor.evidence()
    evidence.update(
        track="rua_skills",
        actions=[step["capability"] for step in rt.turns],
        claim=verdict.claimed_success,
        framework=verdict.outcome.success,
        termination=verdict.failure,
    )
    return evidence, np.asarray(commands, dtype=np.float64).reshape((-1, s.m.nu))


class ChunkEnv:
    """500 Hz servo interface. Return only the public observation to an external actor.

    Each step accepts K rows of absolute targets and returns the next visual observation
    plus a public stopped flag. An agent ends the episode by returning None in rollout().
    No part of a chunk is committed if validation fails. This is an API for simulation.
    """

    max_chunk = 128

    def __init__(
        self, task=Task(), *, camera="wide", width=320, height=180, variant="nominal", horizon=30.0
    ):
        if not math.isfinite(horizon) or not 0.002 <= horizon <= 120.0:
            raise ValueError("invalid simulation budget")
        self.task = task
        self._settings = (camera, width, height)
        self.variant = variant
        self.horizon = horizon
        self._cam = None
        self._world = None
        self._stopped = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if self._cam is not None:
            self._cam.close()
        self._cam = self._world = None
        self._stopped = True

    def reset(self):
        self.close()
        self._world = self.task.build()
        s = self._world.sim
        appearance(s.m, self._settings[0], self.variant)
        self._cam = _Camera(s.m, *self._settings)
        self._monitor = Audit(self._world)
        self._ticks = int(round(self.horizon / s.m.opt.timestep))
        self._stopped = False
        # Per 2 ms simulation tick. Limits apply to setpoints, not measured velocities.
        self._delta = np.tile([0.008] * 6 + [0.0012, 0.0012], 2)
        self._limits = s.m.jnt_range[:16].copy()
        return self._observation()

    def _observation(self):
        s = self._world.sim
        obs = self._cam.observe(s.d.time, s.d.qpos, s.d.qvel, False)
        obs["instruction"] = self._world.task
        return obs

    @property
    def current_time(self):
        return float(self._world.sim.d.time)

    def calibration(self):
        if self._cam is None:
            raise RuntimeError("reset first")
        from copy import deepcopy

        s = self._world.sim
        return dict(
            camera=deepcopy(self._cam.calibration),
            period_s=float(s.m.opt.timestep),
            joints=[s.m.actuator(i).name for i in range(16)],
            units=(["rad"] * 6 + ["m", "m"]) * 2,
            range=self._limits.tolist(),
            max_change=self._delta.tolist(),
            max_chunk=self.max_chunk,
        )

    def step(self, chunk):
        if self._stopped:
            raise RuntimeError("reset before issuing more actions")
        s = self._world.sim
        u = np.array(chunk, dtype=np.float64, copy=True)
        if (
            u.ndim != 2
            or u.shape[1] != 16
            or not 1 <= len(u) <= self.max_chunk
            or not np.isfinite(u).all()
        ):
            raise ValueError("expected 1..128 rows of 16 finite target positions")
        if np.any(u < self._limits[:, 0]) or np.any(u > self._limits[:, 1]):
            raise ValueError("setpoint outside joint range")
        speed = np.abs(np.diff(u, axis=0, prepend=s.d.ctrl[None, :]))
        if np.any(speed > self._delta):
            raise ValueError("abrupt setpoint change")
        for target in u:
            s.d.ctrl[:] = target
            mj.mj_step(s.m, s.d)
            s.steps += 1
            s.sensor()
            self._monitor.tick()
            self._ticks -= 1
            if s.errors or self._ticks <= 0:
                self._stopped = True
                break
        return self._observation(), self._stopped

    def finish(self):
        """Privileged host method. The policy receives no score during its episode."""
        if self._world is None:
            raise RuntimeError("no active episode")
        self._stopped = True
        evidence = self._monitor.evidence()
        evidence.update(
            track="action_chunk",
            termination="constraint"
            if self._world.sim.errors
            else "budget"
            if not self._ticks
            else "actor_stop",
        )
        return evidence


def rollout(policy, task=Task(), **kwargs):
    """policy(obs) selects the next action chunk or returns None to end."""
    with ChunkEnv(task, **kwargs) as env:
        obs = env.reset()
        n = 0
        while True:
            action = policy(obs)
            if action is None:
                break
            obs, stopped = env.step(action)
            n += 1
            if stopped:
                break
        return dict(env.finish(), chunks=n)
