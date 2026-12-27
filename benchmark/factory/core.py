"""Common experiment identity, contact evidence and offline reference validation."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import mujoco as mj
from .assets import catalog, mesh

SEEDS = (11, 19, 31, 47, 61, 83, 97, 113, 127, 139)
SPLITS = ("train",) * 6 + ("dev",) * 2 + ("test",) * 2
RATES = {"offline": 0.0, "low": 0.125, "medium": 0.25, "realtime": 1.0}
DT = 0.002
SIM_SECONDS = 40
DECISIONS = 32
RELEASE = Path(__file__).resolve().parents[2] / "benchmark_release" / "factory_v1"


def clean(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)


def compact(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=clean, ensure_ascii=False, allow_nan=False
    )


def H(value):
    return sha256(compact(value).encode("utf8")).hexdigest()


def family(task_id):
    from importlib import import_module

    suffix = {"A": "transfer", "L": "line", "M": "machine"}[task_id[0]]
    return import_module("." + suffix, __package__)


def tasks():
    return {k: v for group in "ALM" for k, v in family(group).TASKS.items()}


@dataclass(frozen=True)
class Case:
    task: str
    seed: int
    split: str
    asset: str | None = None

    @property
    def key(self):
        return f"{self.task}-{self.asset or 'fixture'}-{self.seed:04d}"

    def spec(self):
        return dict(id=self.key, **asdict(self))


def cases(group="ALM"):
    objects = sorted((a["id"] for a in catalog()), key=lambda s: H(["asset-split-2026-01", s]))
    assert len(objects) == len(set(objects)) == 100
    for f in group:
        for t in sorted(family(f).TASKS):
            if f == "A":
                for i, oid in enumerate(objects):
                    yield Case(t, 2000 + i, SPLITS[i // 10], oid)
            else:
                for seed, split in zip(SEEDS, SPLITS):
                    yield Case(t, seed, split)


def make(case, visual=False):
    mod = family(case.task)
    if case.task.startswith("A"):
        return mod.make(case.task, case.seed, case.asset, visual)
    return mod.make(case.task, case.seed)


def digest_env(env):
    m, d = env.m, env.d
    if abs(m.opt.timestep - DT) > 1e-12:
        raise ValueError("Expected 500 Hz model")
    out = sha256()
    for data in (
        m.geom_pos,
        m.geom_quat,
        m.geom_size,
        m.geom_type,
        m.geom_friction,
        m.body_mass,
        m.body_inertia,
        m.body_pos,
        m.body_quat,
        m.jnt_range,
        m.jnt_stiffness,
        m.mesh_vert,
        m.mesh_face,
        m.actuator_gainprm,
        m.eq_data,
        d.qpos,
        d.qvel,
        d.act,
        d.ctrl,
        d.eq_active,
        d.mocap_pos,
        d.mocap_quat,
    ):
        out.update(np.asarray(data).tobytes())
    # Do not hash the case ID or seed as a substitute for a physically different reset.
    return out.hexdigest()


def reset_record(env):
    return dict(
        physics=digest_env(env),
        initial_qpos=env.d.qpos.tolist(),
        initial_qvel=env.d.qvel.tolist(),
        initial_ctrl=env.d.ctrl.tolist(),
        initial_time=float(env.d.time),
        instruction=env.instruction,
        skills=env.skills,
        obs=env.observe(),
    )


class Evidence:
    """Capture every physics tick and its controls. A new integration can verify the digest."""

    def __init__(self, env):
        self.env = env
        self.n = 0
        self.t0 = env.d.time
        self.hash = sha256()
        self.contacts = 0

    def advance(self):
        d = self.env.d
        self.env.tick()
        self.n += 1
        self.contacts += int(d.ncon)
        self.hash.update(d.ctrl.tobytes())
        self.hash.update(d.eq_active.tobytes())
        self.hash.update(d.qpos.tobytes())
        self.hash.update(d.qvel.tobytes())

    def check(self):
        if abs(self.env.d.time - self.t0 - self.n * DT) > 1e-6:
            raise ValueError("unrecorded clock step")
        if not np.isfinite(self.env.d.qpos).all():
            raise ValueError("nonfinite state")

    def finish(self):
        self.check()
        return dict(
            ticks=self.n,
            contacts=self.contacts,
            trace_sha256=self.hash.hexdigest(),
            final_qpos=self.env.d.qpos.tolist(),
            grade=self.env.grade(),
        )


def simulate(case, tape=None, wait_ticks=0, stop_at=None):
    """When tape is supplied the controller is never consulted."""
    env = make(case)
    reset = reset_record(env)
    capture = Evidence(env)
    rows = []
    ended = False
    for i in range(DECISIONS):
        if stop_at is not None and i >= stop_at:
            break
        obs = env.observe()
        if tape is None:
            action = env.expert(json.loads(compact(obs)))
            nwait = wait_ticks
        else:
            if i >= len(tape):
                break
            action = tape[i]["action"]
            nwait = tape[i]["wait_ticks"]
        if action != "finish" and action not in env.skills:
            raise ValueError((case, action))
        row = dict(start=capture.n, action=action, obs=obs, wait_ticks=nwait)
        for _ in range(nwait):
            capture.advance()
        if action == "finish":
            ended = True
            row["receipt"] = {}
        else:
            row["receipt"] = env.step(action, capture.advance)
        row["end"] = capture.n
        capture.check()
        rows.append(json.loads(compact(row)))
        if ended or capture.n > SIM_SECONDS / DT:
            break
    final = capture.finish()
    ok = bool(ended and final["grade"]["passed"] and capture.n <= SIM_SECONDS / DT)
    return dict(spec=case.spec(), reset=reset, steps=rows, solved=ok, **final)


def validate_one(case):
    witness = simulate(case)
    if not witness["solved"]:
        return dict(spec=case.spec(), failure="reference", detail=witness)
    replay = simulate(case, tape=witness["steps"])
    if compact(witness) != compact(replay):
        return dict(spec=case.spec(), failure="replay")
    if not witness["grade"]["events"] or witness["grade"]["violations"]:
        return dict(spec=case.spec(), failure="insufficient evidence")
    # A no-op policy must fail from that exact reset. Do not count it as a second case.
    negative = simulate(case, tape=[dict(action="finish", wait_ticks=0)])
    if negative["solved"] or negative["reset"]["physics"] != witness["reset"]["physics"]:
        return dict(spec=case.spec(), failure="reset already satisfies task")
    return witness
