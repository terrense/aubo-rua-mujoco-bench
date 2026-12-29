"""Pose-conditioned pick and place for the archived bidirectional workshop."""
import math

import numpy as np

from ..duopilot.plan import grasps as pilot_grasps, rz, sense
from ..scenes import _bind
from ..workshop.cell import Workcell as Workshop, L
from .geometry import asset, geometry, key, make_model


# Score contact bands in the same rest frame as the simulation and renderer.
grasps = _bind(pilot_grasps, geometry=geometry)


class Workcell(Workshop):
    """The policy requests a skill. Only the servo layer knows mesh geometry."""

    def __init__(self, item, seed, condition, on_speech=None):
        self.short = key(item)
        self.grasp_log = []
        init = _bind(Workshop.__init__, ITEMS={self.short: asset(self.short)}, model=make_model)
        init(self, self.short, seed, condition, on_speech)

    def perform(self, a):
        kind, arm = a["skill"], a["arm"]
        if kind not in ("observe", "pick", "load", "deliver"):
            return super().perform(a)
        i = L.ARMS.index(arm)
        result = dict(arm=arm, skill=kind, status="completed")
        if kind == "observe":
            if not (self.safe if i else self.ready):
                raise ValueError("interlock")
            self.wait(0.18)
            pos, _, yaw = sense(self.d)
            options = grasps(self.short, self.m, self.d)
            g = options[0]
            tcp = pos + rz(yaw) @ g.offset()
            self.contact = np.r_[tcp, yaw]
            self.gap = max(0.0045, g.width * 0.5 + L.FINGER - 0.0048)
            result.update(estimated_xyz_m=pos.tolist(), yaw_deg=round(math.degrees(yaw), 2),
                          grasp_xyz_m=tcp.round(6).tolist(), width_mm=round(g.width * 1000, 2))
            self.grasp_log.append(dict(**result, time_s=round(self.d.time, 4),
                                       resting_roll_deg=self.item["resting_roll_deg"],
                                       candidates=len(options), grip=g.json()))
        elif kind == "pick":
            if i:
                self.open(i)
            self.move(i, [*self.contact[:2], 0.878 if i else 0.662, self.contact[3]])
            self.move(i, self.contact, 0.82)
            self.wait(0.086)
            self.ramp(i, 0.34, gap=self.gap)
            self.wait(0.20)
            result.update(command_gap_mm=round(2000 * (self.gap - L.FINGER), 1))
        else:
            destx, surface = (L.GOAL, L.Z) if i else (self.mm(), L.TZ)
            self.up(i, 0.883)
            self.wait(0.10)
            pos, _, yaw = sense(self.d)
            offset = rz(-yaw) @ (self.p[i][:3] - pos)
            self.move(i, [destx + offset[0], offset[1], 0.883, self.p[i][3] - yaw])
            self.wait(0.10)
            # Correct slip and use the rotated mesh's lowest point to set release height.
            pos, R, yaw = sense(self.d)
            low = (geometry(self.short)[0] @ R.T)[:, 2].min()
            goal = np.array([destx, 0.0, surface + 0.0015 - low])
            target = self.p[i][:3] + goal - pos
            self.move(i, [*target, self.p[i][3] - yaw], 0.90)
            self.wait(0.136)
            self.open(i)
            self.up(i, 0.89)
            self.wait(0.18)
            self.grasp_log[-1].update(destination_m=goal.round(6).tolist(),
                                      released_m=self.d.qpos[-7:-4].round(6).tolist())
        return result
