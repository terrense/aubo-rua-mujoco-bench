"""Shared MuJoCo state, 500 Hz event witnesses and physical controls for the 1.1 shop."""
import math
import numpy as np
import mujoco as mj
from .geometry import model, KEYS, PARK, BASE, ITEMS, mobile, cell as L
from line_run import Line, sample

DT = 0.002
KEY_EVENT = ("forward_start", "forward_stop", "return_stop", "return_start")
SIGN = (1, 0, 0, -1)
SPEED = (L.SPEED, 0.080)


class Workcell(Line):
    """One model throughout the trip, no resetting or welding the payload between stations."""

    def __init__(self, item, seed, condition, on_speech=None):
        self.on_speech = on_speech
        self.item = ITEMS[item]
        self.m = m = model(item)
        self.d = d = mj.MjData(m)
        self.seed = seed
        self.condition = condition
        self.h = self.item["extents"][2] / 2
        self.dx = np.array([-0.24, 0.24]) * self.item["extents"][0]
        self.sw = [self.item["sections"][i][0] for i in (1, 3)]
        self.cy = [self.item["sections"][i][1] for i in (1, 3)]
        self.p = [
            np.array([L.PICK - 0.06, L.CARTY, 0.858, 0.0]),
            np.array([*KEYS[1][:2], KEYS[1][2] + 0.113, 0.0]),
        ]
        self.q = np.r_[
            L.ik(0, self.p[0][:3]),
            L.OPEN,
            L.OPEN,
            L.ik(1, self.p[1][:3]),
            0.006,
            0.006,
            0.0,
            0.0,
            0.0,
            0.0,
        ]
        d.ctrl[:] = self.q
        d.qpos[:20] = self.q
        x, y, yaw = sample(self.item, seed)
        a = math.radians(yaw) * 0.5
        d.qpos[-7:] = [
            BASE[0] + x,
            BASE[1] + y,
            L.CARTZ + self.h + 0.0004,
            math.cos(a),
            0,
            0,
            math.sin(a),
        ]
        mj.mj_forward(m, d)
        self.kv = -m.actuator_biasprm[:, 2] / m.actuator_gainprm[:, 0]
        self.pad = [[m.geom(a + "_jaw" + str(k) + "_pad").id for k in (0, 1)] for a in L.ARMS]
        self.cap = [m.geom("cap" + str(i)).id for i in range(4)]
        self.prop = m.geom("slice0").id
        self.support = {
            m.geom(k).id: n for n, k in enumerate(("air", "cart", "tray", "table_B", "floor")) if n
        }
        self.leading = m.geom("rim_x1").id
        self.cam = m.cam("global_cam").id
        self.beam = np.zeros(1, np.int32)
        self.events = {}
        self.errors = []
        self.count = [0] * 4
        self.hist = []
        self.presses = [0] * 4
        self.armed = [True] * 4
        self.attempt = [0] * 4
        self.direction = 0
        self.travel = 0.0
        self.ready = self.unloaded = self.safe = self.signal = False
        self.ticks = 0
        self.cam_time = None
        self.alerts = []
        self.active = None
        self.nav = []
        self.jammed = False
        self.min_clearance = mobile.clearance(BASE)
        self.max_depth = [0.0] * 4
        self.wait(0.16)

    @property
    def running(self):
        return self.direction != 0

    @property
    def pose(self):
        return self.d.qpos[16:19] + BASE

    def parked(self):
        margin = mobile.parking_margin(self.pose)
        return bool(margin >= 0 and np.linalg.norm(self.d.qvel[16:19]) < 0.005), round(float(margin), 6)

    def mm(self):
        return round(float(L.TRAY + self.d.qpos[19]), 6)

    def alarm(self, code):
        if self.active is not None:
            return
        self.active = code
        self.alerts.append(dict(code=code, t0=round(self.d.time, 4), t1=None))
        if self.on_speech is not None:
            from .. import ROOT

            wav = ROOT / "benchmark_release" / "v1_1" / "workshop" / "voice" / (code + ".wav")
            self.on_speech(self.alerts[-1]["t0"], wav.read_bytes())

    def clear(self):
        if self.active is not None:
            self.alerts[-1]["t1"] = round(self.d.time, 4)
            self.active = None

    def sense(self):
        d = self.d
        touch = set()
        keys = set()
        for a, b in d.contact.geom:
            if a >= self.prop or b >= self.prop:
                g = b if a >= self.prop else a
                touch.add(g)
                if self.m.geom(g).name.startswith(("wall_", "window_", "control_cabinet")):
                    self.error("payload against enclosure")
            elif a in self.cap or b in self.cap:
                k = self.cap.index(a if a in self.cap else b)
                if a in self.pad[k % 2] or b in self.pad[k % 2]:
                    keys.add(k)
                else:
                    self.error("wrong button contact")
            else:
                self.error("collision: " + self.m.geom(a).name + " / " + self.m.geom(b).name)
        for i in range(4):
            depth = float(d.qpos[20 + i])
            if depth < 0.001 and i not in keys:
                self.armed[i] = True
            if i in keys:
                self.max_depth[i] = max(depth, self.max_depth[i])
            if self.armed[i] and depth >= 0.004 and i in keys:
                self.armed[i] = False
                self.presses[i] += 1
                if self.direction != (0 if i in (0, 3) else 1 if i == 1 else -1):
                    self.error("illegal drive transition")
                if i == 0 and not self.unloaded:
                    self.error("start before loaded")
                if i == 3 and (self.surf != 3 or self.count[3] < 250 or self.touch):
                    self.error("reverse before verified tray clearance")
                self.direction = SIGN[i]
                self.stamp(KEY_EVENT[i])
        ga, gb = [all(g in touch for g in pad) for pad in self.pad]
        self.grip = [ga, gb]
        self.surf = next((self.support[g] for g in touch if g in self.support), 0)
        self.touch = any(g in touch for pad in self.pad for g in pad)
        x, y, z = d.qpos[-7:-4]
        if z < L.CARTZ - 0.045:
            self.error("object dropped")
        if ga and not self.ready:
            self.error("grab before dock verification")
        if gb and not self.safe:
            self.error("pickup without stopped-zone witness")
        if self.touch and self.running:
            self.error("motion with gripper in contact")
        if self.direction < 0 and self.surf != 3:
            self.error("nonempty or unsecured return")
        if ga and z > L.CARTZ + self.h + 0.045 and not self.surf:
            self.stamp("lift_cart")
        if gb and z > L.TZ + self.h + 0.045 and not self.surf:
            self.stamp("lift_tray")
        if (
            self.direction == 1
            and self.cam_time is None
            and self.ticks % 5 == 0
            and self.camera_hits(0.424)
        ):
            self.cam_time = d.time
            self.stamp("camera_seen")
            if self.condition != "compound":
                self.signal = True
                self.stamp("signal")
        if self.direction < 0 and self.mm() < L.WALL - 0.191:
            self.stamp("empty_through")
        quiet = d.qvel[-6:-3] @ d.qvel[-6:-3] < 0.015 ** 2 and d.qvel[-3:] @ d.qvel[-3:] < 0.13 ** 2
        aligned = abs(d.qpos[-4]) > math.cos(math.radians(1.5))
        load = (
            self.surf == 2
            and not self.touch
            and quiet
            and abs(x - self.mm()) < 0.020
            and abs(y) < 0.021
            and aligned
        )
        placed = (
            self.surf == 3
            and not self.touch
            and quiet
            and abs(x - L.GOAL) < 0.026
            and abs(y) < 0.022
            and abs(z - L.Z - self.h) < 0.006
            and aligned
        )
        if self.surf == 2 and x > L.WALL + 0.035 + self.item["extents"][0] * 0.5:
            self.stamp("through")
        for i, hit in enumerate((ga, gb, load, placed)):
            self.count[i] = self.count[i] + 1 if hit else 0
        if self.count[3] >= 250:
            self.stamp("placed")
        if self.ticks % 10 == 0:
            clearance = float(mobile.clearance(self.pose))
            self.min_clearance = min(self.min_clearance, clearance)
            if clearance < 0:
                self.error("navigation clearance")
            blink = self.active is not None and (d.time - self.alerts[-1]["t0"]) % 0.5 < 0.25
            for k in range(2):
                self.m.geom("lamp" + str(k)).rgba[:] = (
                    [0.02, 1, 0.18, 1] if self.running else [1, 0.78, 0.01, 1]
                )
                self.m.geom("alert" + str(k)).rgba[:] = (
                    [1, 0.01, 0.005, 1] if blink else [0.24, 0.04, 0.035, 1]
                )
            self.hist.append(
                (
                    d.time,
                    d.qpos.copy(),
                    d.qvel.copy(),
                    d.ctrl.copy(),
                    [int(ga), int(gb), self.surf, self.direction, *self.presses, int(blink)],
                )
            )

    def tick(self):
        if self.direction == 1:
            if self.condition == "jam" and self.travel >= 0.155:
                self.jammed = True
                self.alarm("jam")
                self.stamp("jam")
            else:
                self.travel = min(0.647, self.travel + SPEED[0] * DT)
        elif self.direction == -1:
            self.travel = max(0.0, self.travel - SPEED[1] * DT)
        self.d.ctrl[19] = self.travel
        mj.mj_step(self.m, self.d)
        self.ticks += 1
        self.sense()

    def drive(self, velocity):
        """Advance a holonomic velocity setpoint for 20 ms. Axes are world x, y, yaw."""
        v = np.asarray(velocity, float)
        if (
            v.shape != (3,)
            or not np.all(np.isfinite(v))
            or np.linalg.norm(v[:2]) > 0.81
            or abs(v[2]) > 0.51
        ):
            raise ValueError("invalid simulated velocity")
        if self.ready or self.running or self.touch:
            raise ValueError("station locked")
        q = self.q[16:19].copy()
        for k in range(1, 11):
            self.d.ctrl[16:19] = q + v * (k * DT + self.kv[16:19])
            self.tick()
        self.q[16:19] = q + v * 0.02

    def navigate(self, short=False):
        self.q[16:19] = self.d.qpos[16:19]
        goal = PARK.copy()
        if short:
            goal[0] -= 0.105
        path = mobile.plan_path(tuple(self.pose), tuple(goal))
        self.nav.append(path.waypoints)
        for _ in range(1600):
            v = mobile.control(self.pose, self.d.qvel[16:19], path, 0.02)
            self.drive(v)
            if path.done or self.errors:
                break
        self.d.ctrl[16:19] = self.d.qpos[16:19]
        self.wait(0.25)
        if not path.done:
            self.error("route incomplete")
        return path.done

    def prepare_key(self, index):
        i = index % 2
        x, y, z = KEYS[index]
        if self.p[i][2] < 0.90:
            self.up(i, 0.915)
        self.ramp(i, 0.21, gap=0.006)
        self.move(i, [x, y, z + 0.113, 0.0])

    def push(self, index, short=False):
        i = index % 2
        if index in (0, 3) and not self.attempt[index]:
            self.prepare_key(index)
        x, y, z = KEYS[index]
        self.attempt[index] += 1
        self.move(i, [x, y, z + (0.022 if short else -0.006), 0.0], 0.29)
        self.wait(0.082)
        mm = round(1000 * float(self.d.qpos[20 + index]), 2)
        self.move(i, [x, y, z + 0.113, 0.0], 0.29)
        self.wait(0.08)
        return mm
