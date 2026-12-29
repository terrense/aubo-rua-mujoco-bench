"""Closed-loop freight and conveyor skills using the production shopfloor dynamics."""
import math
import mujoco as mj
import numpy as np

from .. import mobile
from ..duopilot.plan import rz, sense
from ..scenes import _bind
from ..shopfloor.geometry import asset, geometry
from ..shopfloor.grasp import Workcell
from ..workshop.cell import Workcell as Workshop, DT
from ..workshop.geometry import BASE, PARK
from .logistics_geo import L, part, model, SECOND

GATE = [-1.93, -.88, .41, 4.46, 90, -61]
DOCK = [-.822,-.17,.57,2.17,86,-33]
LINE = [.00,-.025,.812,2.99,78,-26]
RIGHT = [.58,-.027,.82,1.54,96,-33]
LEFT = [-.53,-.067,.754,1.97,79,-39]
BAY2 = [-1.07,-.123,.55,2.33,81,-36]


class Cell(Workcell):
    def __init__(self, code, seed):
        self.code = code
        self.short = part(code, seed)
        self.steps = []
        self.shots = []
        self.e = dict(grips=[], drives=[], keys=[])
        self.grasp_log = []
        self.resetting = True
        self.reverse_charge = False
        self.suspended = False
        self.centre_offset = 0.
        self.co_motion = 0.
        self.lowest = 5.
        init = _bind(Workshop.__init__, ITEMS={self.short: asset(self.short)},
                     model=lambda key: model(code, seed))
        init(self, self.short, seed, "jam" if code=="D06" else "clean")
        self.initial = dict(item=self.item["object_id"], mass_kg=self.item["mass_kg"],
                            xyz_quat=self.d.qpos[-7:].round(7).tolist(), surface=self.surf,
                            agv_xy_yaw=self.pose.round(7), tray_x=self.mm())
        self.e["initial_surface"] = self.surf
        self.e["mass_ref_g"] = float(self.m.body("payload").mass[0] * 1000)

    def wait(self, seconds):
        # Place the part and set the carrier position once, before the very
        # first MuJoCo step. No runtime writes to qpos, qvel or weld states.
        if self.resetting:
            self.resetting = False
            if self.code in ("C02", "D03", "D04", "D05", "D06"):
                d = self.d
                right = self.code == "D05"
                d.qpos[-7:-5] = (d.qpos[-7:-5]-BASE[:2]) * [.68,.54] + [L.GOAL if right else L.TRAY, 0]
                d.qpos[-5] = (L.Z if right else L.TZ) + self.h + .0004
                if self.code in ("D03", "D04", "D06"):
                    # A preloaded part must start inside the 3-degree ±20 mm nest tolerance.
                    a = math.atan2(d.qpos[-1],d.qpos[-4])/15
                    d.qpos[-4:] = math.cos(a),0.,0.,math.sin(a)
                if right:
                    self.travel = .336 - L.TRAY
                    d.ctrl[19] = d.qpos[19] = self.travel
                mj.mj_forward(self.m, d)
        super().wait(seconds)

    def note(self, label, cam=None):
        self.steps.append([round(self.d.time,4),label])
        if cam:
            self.shots.append([round(self.d.time,4),cam])

    def error(self, message):
        # D05 uses a separately marked, reversible rework pallet. Replace the
        # empty-return interlock only there, and only while supported and clear.
        if (message in ("reverse before verified tray clearance","nonempty or unsecured return")
                and self.code == "D05" and self.reverse_charge
                and self.surf == 2 and not self.touch):
            return
        super().error(message)

    def stamp(self, name):
        if self.code == "D05":
            name = {"lift_tray":"lift_B","lift_cart":"lift_rework",
                    "through":"right_load","empty_through":"rework_through"}.get(name,name)
        if self.code.startswith("C") and name == "lift_cart" and self.surf == 0 and self.e["grips"]:
            name = "lift_staging"
        if self.code == "C02" and name == "lift_cart":
            name = "lift_staging"
        super().stamp(name)

    def sense(self):
        prev = self.direction
        super().sense()
        if self.direction != prev:
            self.e["keys"].append([round(self.d.time,4), self.direction,self.mm()])
        if self.code == "C03" and self.ready:
            delta = self.d.qpos[-7:-5]-self.pose[:2]
            self.centre_offset = max(self.centre_offset,float(np.linalg.norm(delta)))
        if self.suspended:
            if not self.grip[0] or self.surf or self.d.qpos[-5] < .73:
                self.error("loss of overhead grip")
            self.lowest = min(self.lowest, float(self.d.qpos[-5]))
            if abs(self.d.qvel[16]) > .045:
                self.co_motion += DT

    def drive(self, velocity):
        if not self.suspended:
            return super().drive(velocity)
        # Dedicated suspended-transfer task. The cart may translate while
        # the cargo is held in the overhead clearance zone. Ordinary dock
        # interlocks remain in effect for all other tasks.
        v = np.asarray(velocity, float)
        if (self.code != "C06" or self.running or not self.grip[0] or
                self.d.qpos[-5] < .73 or np.linalg.norm(v[:2]) > .81 or abs(v[2]) > .51):
            raise ValueError("suspended transfer interlock")
        q = self.q[16:19].copy()
        for k in range(1,11):
            self.d.ctrl[16:19] = q + v * (k * DT + self.kv[16:19])
            self.tick()
        self.q[16:19] = q + v * .02

    def goto(self, goal=PARK, *, suspended=False):
        if suspended:
            self.suspended = True
        else:
            self.ready = False
        self.q[16:19] = self.d.qpos[16:19]
        start = self.pose.copy()
        path = mobile.plan_path(tuple(start), tuple(goal))
        self.nav.append(path.waypoints)
        overview = np.linalg.norm(start[:2]-BASE[:2]) < .1
        for _ in range(1400):
            v = mobile.control(self.pose,self.d.qvel[16:19],path,.02)
            self.drive(v)
            if overview and self.pose[0] > -1.87:
                overview=False
                self.note("进入停车通道 · 减速对正", BAY2)
            if path.done or self.errors:
                break
        self.d.ctrl[16:19] = self.d.qpos[16:19]
        self.wait(.28)
        self.suspended = False
        speed = float(np.linalg.norm(self.d.qvel[16:19]))
        self.e["drives"].append(dict(time=round(self.d.time,4),start=start, stop=self.pose.copy(),
                                      speed=speed, surface=self.surf))
        if np.linalg.norm(self.pose-goal) > .01 or speed > .005:
            self.error("route incomplete")
        return self.pose.copy()

    def inbound(self):
        self.note("西门调度 · 沿先验地图绕柜进站",GATE)
        self.goto()
        self.ready, margin = self.parked()
        self.e["margin"] = margin
        if not self.ready:
            raise ValueError("parking interlock")
        self.note("确认整车入框并停稳", DOCK if self.code[0]=="C" else LINE)
        self.wait(.15)

    def take(self,i):
        if self.running or abs(self.d.qvel[19])>.004:
            raise ValueError("cannot approach a driven tray")
        self.note(("左臂" if not i else "右臂")+"定位 · 按网格重新求抓点")
        surface = self.surf
        arm = L.ARMS[i]
        self.perform(dict(arm=arm,skill="observe"))
        if not i:
            self.open(i)
        # Approach a high surface from above, not through a tray rim.
        p = self.contact
        if i:
            self.open(i)
        self.move(i,[*p[:2],.88,p[3]])
        self.move(i,p,max(.82, (.88-p[2])/.36))
        self.wait(.086)
        self.ramp(i,.34,gap=self.gap)
        self.wait(.35)
        contact_s = self.count[i] * DT
        self.note("双指夹紧 · 抬离支撑面")
        self.up(i,.883)
        self.wait(.1)
        self.e["grips"].append(dict(time=round(self.d.time,4),arm=i,source=surface,contact_s=contact_s,
                                     height=float(self.d.qpos[-5]),supported=self.surf,
                                     held=bool(self.grip[i])))
        if not self.grip[i]:
            self.error("lift lost grip")

    def put(self, i, xyz, yaw=0.):
        pos, _, curr = sense(self.d)
        offset = rz(yaw-curr) @ (self.p[i][:3]-pos)
        self.move(i, [xyz[0]+offset[0], xyz[1]+offset[1], .883, self.p[i][3]+yaw-curr])
        self.wait(.1)
        pos, R, curr = sense(self.d)
        goal = np.array(xyz)
        goal[2] += .0015 - (geometry(self.short)[0] @ R.T)[:,2].min()
        tip = self.p[i][:3] + goal - pos
        self.move(i, [*tip,self.p[i][3]+yaw-curr], max(.90,(.883-tip[2])/.34))
        self.wait(.136)
        self.open(i)
        self.up(i,.89)
        self.wait(.36)
        self.grasp_log[-1].update(destination_m=goal.round(6),released_m=self.d.qpos[-7:-4].round(6))

    def place_on_tray(self, i=0):
        self.note("托盘定向放置 · 等待离爪稳定")
        self.put(i,(self.mm(),0.,L.TZ))
        self.wait(.32)
        self.loaded()

    def loaded(self):
        self.wait(.44)
        self.unloaded = self.count[2] >= 120 and not self.touch
        self.e["load_hold_s"] = self.count[2]*DT
        if not self.unloaded:
            raise ValueError("carrier load not stable or aligned")

    def press_key(self, k):
        self.note(["左臂按黑键启动正送","右臂按黑键停止正送",
                   "左臂按蓝键停止回程","右臂按蓝键启动回程"][k], LINE)
        self.push(k)
        self.wait(.10)
        if self.max_depth[k] < .004 or not self.armed[k]:
            self.error("unverified key contact")

    def receive(self):
        self.note("监测光学到站信号", LINE)
        for _ in range(400):
            if self.signal:
                break
            self.wait(.02)
        self.e["optical"] = self.signal
        self.press_key(1)
        self.safe = (self.signal and not self.running and abs(self.d.qvel[19])<.004
                     and .253 < self.mm() < .405)
        self.e["arrival"] = [self.mm(),float(self.d.qvel[19]),self.direction,self.surf]
        if not self.safe:
            self.error("station not safely stopped")

    def reverse(self):
        self.note("左臂预备回程按停",LINE)
        self.prepare_key(2)
        self.press_key(3)
        self.note("追踪回程接近开关")
        for _ in range(940):
            if self.d.qpos[19] <= .02:
                break
            self.wait(.01)
        self.e["home_approach"] = [self.mm(),float(self.d.qvel[19]),self.surf]
        self.press_key(2)
        self.e["home"] = [self.mm(),float(self.d.qvel[19]),self.direction,self.surf]

    def measure_mass(self):
        # Actual MuJoCo contact forces, not the known mesh metadata.
        w = np.empty(6)
        loads = []
        tray_id = self.m.geom("tray").id
        for _ in range(150):
            self.tick()
            load = 0.
            for j,(a,b) in enumerate(self.d.contact.geom):
                if tray_id in (a,b) and max(a,b) >= self.prop:
                    mj.mj_contactForce(self.m,self.d,j,w)
                    load += w[0]
            loads.append(load)
        self.e["scale_samples"] = len(loads)
        self.e["mass_g"] = float(np.mean(loads) * 1000 / 9.81)
        return self.e["mass_g"]

    def finish(self):
        self.note("末态复核 · 支撑、离爪与静止")
        history = []
        for _ in range(280):
            self.tick()
            history.append((self.surf, self.touch, np.linalg.norm(self.d.qvel[-6:-3]),
                            np.linalg.norm(self.d.qvel[-3:])))
        d = self.d
        pos,R,yaw = sense(d)
        self.e.update(errors=list(self.errors),sensor_events=self.events,clearance=self.min_clearance,
                      surface=self.surf, stable_s=sum(DT for s,t,v,w in history
                                                      if s==self.surf and not t and v<.015 and w<.13),
                      lamp_drive=self.direction, press_counts=self.presses,
                      strokes_mm=(np.array(self.max_depth)*1000).round(4), belt_speed=d.qvel[19],
                      tray=self.mm(), angles_deg=math.degrees(yaw), position=pos,
                      agv=self.pose, cart_speed=np.linalg.norm(d.qvel[16:19]),
                      upright=R[2,2], tray_held_s=self.count[2]*DT, b_held_s=self.count[3]*DT,
                      rack_clear_s=self.co_motion, min_height=self.lowest,
                      max_recentre_m=self.centre_offset)
        t,q,v,u,f = map(np.asarray, zip(*self.hist))
        return dict(time=t, qpos=q, qvel=v,ctrl=u,flags=f,
                    events=self.steps, initial=self.initial, evidence=self.e,
                    camera=self.shots[0][1],shots=self.shots,grasp_log=self.grasp_log)
