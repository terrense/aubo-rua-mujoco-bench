"""Privileged instrumentation. No policy, reference action sequence or summary verdict is an input."""
import numpy as np
from .scenes import fixture_check
from .episodes import sha

SUPPORTS = ("air", "cart", "tray", "table_B", "floor")


def snapshot(env, route):
    s = env.sim
    line = route == "conveyor"
    d = s.d
    count = s.count[3] if line else s.counts["placed"]
    state = dict(
        time=round(d.time, 4),
        xyz_m=np.round(d.qpos[-7:-4], 7).tolist(),
        quat_wxyz=np.round(d.qpos[-4:], 9).tolist(),
        surface=SUPPORTS[s.surf] if line else s.surf,
        two_fingers=list(map(bool, s.grip)),
        touching=bool(s.touch if line else any(s.touch)),
        stable_s=round(count * float(s.m.opt.timestep), 5),
        events=s.events.copy(),
        errors=list(s.errors),
    )
    if line:
        state.update(
            park_margin_m=s.parked()[1],
            cart_mps=round(float(d.qvel[16]), 7),
            tray_x_m=s.mm(),
            belt_mps=round(float(d.qvel[17]), 7),
            running=bool(s.running),
            presses=list(s.presses),
            load_stable_s=round(s.count[2] * float(s.m.opt.timestep), 5),
            jammed=s.block_start is not None,
            optical=bool(env.was_seen),
        )
    return state


class Oracle:
    """Wrap a backend, not the agent. The backend's public() stays delegated and unchanged."""

    def __init__(self, env, ep):
        self.env, self.ep = env, ep
        self.initial = self.state()
        self.initial["reset_sha256"] = sha(env.sim.d.qpos.tobytes() + env.sim.d.qvel.tobytes())
        self.initial["pose_xy_yaw_deg"] = env.sim.initial_pose
        self.samples = []
        self.observations = []

    def state(self):
        return snapshot(self.env, self.ep.route)

    def __getattr__(self, name):
        return getattr(self.env, name)

    def apply(self, name):
        before = len(self.env.triggered)
        self.observations.append(self.env.public())
        try:
            return self.env.apply(name)
        finally:
            self.samples.append(dict(truth=self.state(), triggered=self.env.triggered[before:]))

    def fixture(self):
        return fixture_check(self.env)
