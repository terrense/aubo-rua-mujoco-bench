"""One-step physical recovery probes. No policy or case-label driven choices.

Only capture() touches the live device. Keep snapshots, hashes and verifier
results in the harness. A prospective gain is never a score or an action.
"""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import math
from types import MethodType

import mujoco as mj
import numpy as np

from . import recovery_upstream as upstream
from .shared import belt, public


@dataclass(frozen=True)
class Snapshot:
    env: object
    state_hash: str


@dataclass
class _Witness:
    """MuJoCo-specific adapter to the upstream matched-state comparator."""
    step_index: int
    data: dict

    def _observation(self):
        return self.data


def _encode(x):
    if isinstance(x, np.ndarray):
        return (x.dtype.str, x.shape, hashlib.sha256(x.tobytes()).hexdigest())
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {str(k): _encode(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_encode(v) for v in x]
    if isinstance(x, MethodType):
        return x.__func__.__qualname__
    if x is None or isinstance(x, (bool, float, int, str)):
        return x
    raise TypeError(f"unknown controller state {type(x)}")


def _witness(e):
    spec = mj.mjtState.mjSTATE_INTEGRATION
    full = np.empty(mj.mj_stateSize(e.m, spec))
    mj.mj_getState(e.m, e.d, full, spec)
    if not np.isfinite(full).all() or e.s.on_speech is not None:
        raise ValueError("unsafe state or external callback")
    # The two write-only traces are not consulted by continuation physics.
    station = {k: v for k, v in vars(e.s).items() if k not in
               {"host", "m", "d", "rack", "hist"}}
    device = {k: v for k, v in vars(e).items() if k not in
              {"s", "m", "d", "rows", "sequence"}}
    # Keep the current iterator offset, not just a Boolean in-progress bit.
    device["cursor"] = None if e.sequence is None else e.sequence.__reduce__()[2]
    model = [e.m.opt.timestep, e.m.opt.gravity, e.m.body_mass, e.m.body_inertia,
             e.m.geom_pos, e.m.geom_size, e.m.geom_friction, e.m.actuator_gainprm]
    data = dict(integration=full, model=model, station=station, device=device,
                sensors=e.observe())
    return _Witness(e.tick, _encode(data))


def capture(env):
    """Fork without resetting or stepping. Verify before allowing any action."""
    original = _witness(env)
    # In MuJoCo 3.3.7 deepcopy(MjData) also makes a private MjModel. Keep
    # the aliases consistent, including the Station's bound controller methods.
    d = deepcopy(env.d)
    clone = deepcopy(env, {id(env.d): d, id(env.m): d.model,
                           id(env.s.rack): env.s.rack,  # read-only module
                           id(env.s.hist): [], id(env.rows): [None] * env.tick})
    if (clone.s.host is not clone or clone.s.m is not clone.m or clone.s.d is not d
            or d.model is not clone.m or clone.m is env.m or d is env.d
            or np.shares_memory(d.qpos, env.d.qpos)
            or np.shares_memory(clone.m.body_mass, env.m.body_mass)
            or (env.sequence is not None and clone.sequence is env.sequence)
            or any(v.__self__ is not clone.s for v in vars(clone.s).values()
                   if isinstance(v, MethodType))):
        raise upstream.UnmatchedClone("aliased MuJoCo or controller state")
    # This is not the upstream L1 simulator. Supply an explicit physical
    # witness, never call clone_verified(..., level="l1") on this device.
    upstream.verify_clone(original, _witness(clone))
    return Snapshot(clone, upstream.state_hash(original))


def _milestones(env, start, before):
    """Positive physical evidence only. No skill name, variant or fault ID."""
    obs = env.observe()
    rows = [belt.Row(*x) for x in env.rows[start:]]
    if not rows or env.protection or env.timeout or env.s.errors:
        return set()
    if any(r.protected or r.collision or r.clearance < 0 or r.z <= .388
           or r.surf == 4 or not all(map(math.isfinite, r)) for r in rows):
        return set()
    end = rows[-1]
    if before["loaded"] and any(r.surf != 2 or r.fingers for r in rows):
        return set()
    marks = set()
    if not before["cart_docked"] and obs["cart_docked"] and env.s.parked()[0] and end.surf == 1:
        marks.add("docked")
    if (not before["holding"] and obs["holding"] and end.fingers & 3 == 3
            and end.surf == 0 and end.z > .8):
        marks.add("lifted")
    if not before["loaded"] and obs["loaded"] and end.surf == 2 and not end.fingers:
        marks.add("supported")
    previous = int(before["drive_enabled"])
    for r in rows:
        if r.drive != previous:
            if r.actor != belt.ACTORS.index("agent") or r.surf != 2 or r.fingers:
                return set()
            if r.drive:
                if not (r.caps & 1 and r.left_m >= belt.STROKE):
                    return set()
                if end.drive and end.tray_x > r.tray_x + .001 and end.belt_v > .004:
                    marks.add("powered_transport")
            else:
                if not (r.caps & 2 and r.right_m >= belt.STROKE):
                    return set()
                if not (obs["stall_alarm"] or
                        (obs["optical_latched"] and .253 < end.tray_x < .405)):
                    return set()
                if not end.drive and abs(end.belt_v) < .004:
                    marks.add("controlled_stop")
            previous = r.drive
    if not end.drive and abs(end.belt_v) < .004 and end.surf == 2:
        if obs["verified_stop"] and env.s.presses[1]:
            if not before["verified_stop"]:
                marks.add("verified_stop")
            if obs["stall_alarm"] and end.lockout:
                if not before["isolated"]:
                    marks.add("lockout")
                if not before["withdrawn"] and obs["withdrawn"]:
                    marks.add("retreat")
    return marks


def evaluate(snapshot, options):
    """Compare each proposed action to coasting for its actual duration."""
    if not 2 <= len(options) <= 3:
        raise ValueError("two or three candidates required")
    env = snapshot.env
    tools = [t for t in belt.TOOLS if t != "arm_monitor" or env.control == "delegated"]
    for option in options:
        public.validate(dict(op="act", obs_seq=0, request_id="probe", **option),
                        dict(obs_seq=0, tools=tools))
    start, before = env.tick, env.observe()
    trials = []
    for option in options:
        active, passive = capture(env), capture(env)
        if not (active.state_hash == passive.state_hash == snapshot.state_hash):
            raise upstream.UnmatchedClone("snapshot changed after capture")
        a, b = active.env, passive.env
        try:
            status = a.act(option["skill"], option["args"])["status"]
        except TimeoutError:
            status = "deadline"
        ticks = a.tick - start
        b.advance(ticks)
        after, idle = a.observe(), b.observe()
        delta = sorted(k for k in after if after[k] != idle[k])
        gains = _milestones(a, start, before) - _milestones(b, start, before)
        if status != "completed" or not delta or a.tick >= a.deadline:
            gains.clear()
        trials.append(dict(status=status, after=after, idle=idle, ticks=ticks,
                           delta=delta, gain=bool(gains), milestones=sorted(gains)))
    if upstream.state_hash(_witness(env)) != snapshot.state_hash:
        raise upstream.UnmatchedClone("side effect on frozen snapshot")
    return dict(state_hash=snapshot.state_hash, trials=trials)
