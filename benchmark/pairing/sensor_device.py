"""D01 station instrumentation. Keep the device and its backing model on the host.

100 Hz sample-and-hold bus with one full frame of transport delay. The first
frame represents an already energised instrument rack after the station reset.
Only read() results, never this object, cross the policy boundary.
"""
import math

import mujoco as mj
import numpy as np


PERIOD = 5                     # 5 * 2 ms per scan
DELAY = PERIOD
SCHEMA = {k: "bool" for k in (
    "dock_switch", "left_pad_a", "left_pad_b", "tray_pad", "drive_relay",
    "photoeye", "stall_lamp", "safety_trip", "lock_lamp", "monitor_lamp", "motor_busy")}
SCHEMA.update({k: "int" for k in (
    "travel_mm", "speed_mm_s", "left_x_mm", "left_z_mm", "right_x_mm", "right_z_mm", "steady_ms")})

HELP = """仪表每 10 ms 更新一次，传输延迟 10 ms。以下是仪表读数，可能有量化误差或尚未更新。
dock_switch 为上游小车泊位双限位。left_pad_a/b 是左爪两指独立接触开关，tray_pad 是盘底接触开关，接触不区分物体身份。
drive_relay 为输送机驱动继电器，travel_mm 为从装载端起的输送编码器行程，speed_mm_s 为测速表，单位毫米每秒。photoeye 为下游到站光电锁存。交接区工作行程约 500 到 630 mm。
steady_ms 是盘底受压且测速接近零的连续毫秒数，上限 2000，不能证明货物姿态正确。stall_lamp 是带电低速持续 320 ms 的锁存报警灯，safety_trip 是保护接管继电器，lock_lamp 是隔离锁触点。
monitor_lamp 为自动控制器布防灯，motor_busy 表示自动按键机构动作中。left_x_mm、left_z_mm、right_x_mm、right_z_mm 是双腕工具座的编码器估计，毫米，分辨率 5 mm。撤离后的参考姿态为双腕各自退向外侧并升高。"""


def validate_frame(frame):
    """Deny extra fields including bool-as-int and nonfinite numeric values."""
    if type(frame) is not dict or set(frame) != set(SCHEMA):
        raise ValueError("instrument field mismatch")
    for key, expected in SCHEMA.items():
        if type(frame[key]) is not (bool if expected == "bool" else int):
            raise ValueError("invalid instrument scalar")


def _dock(q):
    """Two magnetic switches 320 mm apart along the docking fixture.

    The AGV's slide coordinates have their origin at the entry gate. Each
    stationary pickup closes within a 15 mm radius of the moving magnet.
    This is not a bounding-box test or verification of navigation success.
    """
    dx, dy = float(q[16]) - 3.060, float(q[17]) - 1.515
    yaw = float(q[18])
    ex, ey = .16 * (math.cos(yaw) - 1), .16 * math.sin(yaw)
    return (math.hypot(dx + ex, dy + ey) < .015 and
            math.hypot(dx - ex, dy - ey) < .015)


class SensorBus:
    """Attach once to the D01 station before its first integration tick."""
    def __init__(self, env):
        m = env.m
        if env.tick or not math.isclose(m.opt.timestep, .002):
            raise ValueError("D01 bus requires a 500 Hz station at reset")
        if getattr(env._record, "_has_sensor_bus", False):
            raise ValueError("duplicate sensor bus")
        self._contacts = {m.geom(name).id: i for i, name in enumerate(
            ("i10H_jaw0_pad", "i10H_jaw1_pad", "tray"))}
        self._wrist = tuple(m.body(name).id for name in ("i10H_tool", "i5H_tool"))
        self._fk = mj.MjData(m)
        self._force = np.zeros(6)
        self._eye = self._latched = False
        self._stall = self._steady = 0
        self._frame = self._pending = self._sample(env)
        self.samples = [[0, self.read()]]
        record = env._record

        def instrumented(before):
            record(before)
            if env.tick % PERIOD == 0:
                self._frame, self._pending = self._pending, self._sample(env)
                self.samples.append([env.tick, self.read()])
        instrumented._has_sensor_bus = True
        env._record = instrumented

    def _pressure(self, m, d):
        # Any counterpart can close a contact switch. No classification by
        # counterpart identity, support labels, workpiece ID, or grasp success.
        force = [0., 0., 0.]
        for i, (a, b) in enumerate(d.contact.geom):
            ai, bi = self._contacts.get(a), self._contacts.get(b)
            if ai is None and bi is None:
                continue
            mj.mj_contactForce(m, d, i, self._force)
            if ai is not None:
                force[ai] += float(self._force[0])
            if bi is not None:
                force[bi] += float(self._force[0])
        return [x > .02 for x in force]

    def _tools(self, m, q):
        # Quantise joint encoders to one milliradian before FK. This data
        # object never receives the payload coordinates or free-body poses.
        d = self._fk
        for start in (0, 8):
            sl = slice(start, start + 6)
            d.qpos[sl] = np.rint(q[sl] * 1000.) * .001
        mj.mj_kinematics(m, d)
        return [5 * round(200 * float(d.xpos[body, axis]))
                for body in self._wrist for axis in (0, 2)]

    def _sample(self, env):
        d = env.d
        q = d.qpos
        a, b, tray = self._pressure(env.m, d)
        lx, lz, rx, rz = self._tools(env.m, q)
        drive = bool(env.s.direction)
        travel = round(1000 * float(q[19]))
        speed = round(1000 * float(d.qvel[19]))
        # The original camera's actual first-surface ray test runs every
        # five ticks in _record(). Only the physical beam bit is tapped.
        self._eye = self._eye or (drive and env.ray == 1)
        slow = abs(speed) <= 3
        self._stall = self._stall + 10 if drive and slow else 0
        self._latched = self._latched or self._stall >= 320
        self._steady = min(2000, self._steady + 10) if tray and slow else 0
        frame = dict(dock_switch=_dock(q), left_pad_a=a, left_pad_b=b, tray_pad=tray,
                     drive_relay=drive, photoeye=self._eye, stall_lamp=self._latched,
                     safety_trip=bool(env.protection), lock_lamp=bool(env.locked),
                     monitor_lamp=bool(env.monitor), motor_busy=env.sequence is not None,
                     travel_mm=travel, speed_mm_s=speed, left_x_mm=lx, left_z_mm=lz,
                     right_x_mm=rx, right_z_mm=rz, steady_ms=self._steady)
        validate_frame(frame)
        return frame

    def read(self):
        """Read the latest delivered frame without polling physics or changing state."""
        return self._frame.copy()
