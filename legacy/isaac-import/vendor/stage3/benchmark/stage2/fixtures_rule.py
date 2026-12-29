"""Deterministic demonstration controller for the rack and assembly cells."""
from __future__ import annotations

import mujoco as mj
import numpy as np

from ..duopilot.episode import Run as Servo, Stop
from .fixtures import arm, Z, model, setup, S2, DIMS, BOX, rot


def yaw(q):
    w,x,y,z = q
    return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))


def longest(v):
    j = np.flatnonzero(np.diff(np.r_[False, v, False])).reshape(-1,2)
    if not len(j):
        return 0., -1., -1.
    a,b = max(j, key=lambda pair: pair[1]-pair[0])
    return (b-a)*arm.DT, a*arm.DT, b*arm.DT


class Rule(Servo):
    """The expert observes settled poses. Only joint targets are actuated."""
    def __init__(self, code, seed):
        self.code, self.seed = code, seed
        self.src, self.dst = setup(code,seed)
        self.m = m = model(code,seed)
        self.d = d = mj.MjData(m)
        self.dual = code == "G06"
        self.travel = 1.054 if code[0]=="E" else .956
        self.current = [np.array([-.464,-.208,self.travel])]
        if self.dual:
            self.current.append(np.array([.40,-.15,.939]))
        self.home = [p.copy() for p in self.current]
        self.q = np.concatenate([np.r_[arm.ik(i,p), arm.OPEN, arm.OPEN] for i,p in enumerate(self.current)])
        self.kv = -m.actuator_biasprm[:,2] / m.actuator_gainprm[:,0]
        self.yaws = [0.] * len(self.home)
        d.qpos[:m.nu] = self.q
        d.ctrl[:] = self.q
        mj.mj_forward(m,d)
        self.part = {m.body("part_"+k).id:k for k in self.src}
        self.loc = {k:slice(j,j+7) for k in self.src for j in [int(m.joint(k+"_joint").qposadr[0])]}
        self.robot = {g for g in range(m.ngeom) if m.geom_contype[g] in (2,4)}
        self.pads = {m.geom(f"{a}_jaw{j}_pad").id:i*2+j for i,a in enumerate(arm.ARMS[:len(self.home)])
                     for j in [0,1]}
        self.gpart = [self.part.get(b) for b in m.geom_bodyid]
        self.gname = [m.geom(i).name or m.body(m.geom_bodyid[i]).name for i in range(m.ngeom)]
        self.names = list(self.src)
        self.steps, self.events, self.actions, self.positions, self.signals = [], [], [], [], []
        self.collisions = {}
        self.log = {k:[] for k in self.src}
        self.sensors = {k:[] for k in self.src}
        self.normal = np.zeros(6)
        self.observe()

    def observe(self):
        m,d = self.m,self.d
        force = {k:[0.]*4 for k in self.names}
        support = {k:set() for k in self.names}
        for n,(a,b) in enumerate(d.contact.geom):
            if self.gpart[a] is None:
                b,a = a,b
            k = self.gpart[a]
            if k is None or (b in self.robot and b not in self.pads):
                self.collisions.setdefault(self.gname[a]+"/"+self.gname[b], round(d.time,5))
            elif b in self.pads:
                mj.mj_contactForce(m,d,n,self.normal)
                force[k][self.pads[b]] += max(float(self.normal[0]),0.)
            else:
                v = self.gpart[b]
                support[k].add(v or self.gname[b])
                if v:
                    support[v].add(k)
        self.signals.append(round(d.time,6))
        self.actions.append(d.ctrl.copy())
        self.positions.append(d.qpos.copy())
        for k in self.names:
            self.log[k].append(force[k])
            self.sensors[k].append(support[k])

    def begin(self, label):
        super().begin(label)
        self.events.append([round(self.d.time,4), label])

    def pose(self,k):
        p = self.d.qpos[self.loc[k]]
        return p[:3].copy(),yaw(p[3:])

    def check(self,i,k):
        if np.min(np.array(self.log[k][-40:])[:,i*2:i*2+2]) < .1:
            raise Stop("lost_grip_" + k)

    def handle(self, k, dest, i=0):
        w,z = DIMS.get(k, BOX)
        en = dict(upper="上层箱",lower="下层箱",red="红箱",yellow="黄箱",blue="蓝箱",stock="料箱",
                  tray="料盘",old="旧库存",new="新库存",key="扁键",ring="套环",pin="圆销",
                  bridge="双孔桥板",socket="空座体",core="插芯")
        self.begin(f"{arm.ARMS[i]} 定位并夹持{en[k]}")
        p,angle = self.pose(k)
        self.move(i,np.r_[p[:2],self.travel],turn=angle)
        self.move(i,p+[0.,0.,z],sec=.86)
        self.wait(.1)
        self.move(i,opening=w/2+arm.FINGER-.0044,sec=.34)
        self.wait(.14)
        self.check(i,k)
        self.begin("核验双指接触后提起"+en[k])
        self.lift(i,self.travel)
        self.wait(.10)
        self.check(i,k)
        p,angle = self.pose(k)
        # Correct any post-lift slip before approaching the guide.
        origin = rot(-angle) @ (self.current[i][:2]-p[:2])
        heading = self.yaws[i]+dest[3]-angle
        if self.code == "E05":
            self.begin("经右侧通道穿过隔板")
            self.move(i,[-.150,-.257,.842],turn=heading)
            self.move(i,[-.150,-.037,.842],turn=heading)
            self.lift(i,self.travel)
        self.begin("旋正并对准"+("目标仓位" if self.code.startswith("E") else "装配基准"))
        self.move(i,np.r_[dest[:2]+rot(dest[3]) @ origin,self.travel],turn=heading)
        self.wait(.115)
        self.check(i,k)
        self.begin("放至库位" if self.code.startswith("E") else "沿定位轴下放")
        p,angle = self.pose(k)
        tcp = self.current[i]+np.asarray(dest[:3])-p
        tcp[2] += .0018
        self.move(i,tcp,turn=self.yaws[i]+dest[3]-angle,sec=1.02)
        self.wait(.13)
        self.move(i,opening=arm.OPEN,sec=.32)
        self.wait(.10)
        self.lift(i,self.travel)
        self.wait(.12)

    def slide(self):
        x,y,_ = self.pose("slide")[0]
        dest = self.dst["slide"][0]
        self.begin("用闭合夹爪抵住滑块尾端")
        self.move(0,opening=.0075,sec=.35)
        self.move(0,[x-.087,y,self.travel])
        self.move(0,[x-.087,y,Z+.008])
        self.begin("沿压轨推送至止挡")
        self.move(0,[dest-.0588,y,Z+.008],sec=3.9)
        self.wait(.13)
        self.begin("撤爪并核验滑块限位")
        self.move(0,[dest-.105,y,Z+.008])
        self.lift(0,self.travel)

    def run(self):
        self.begin("确认工件与工装初态")
        self.wait(.32)
        err = None
        try:
            if self.code=="E04":
                self.handle("upper",S2)
                self.handle("lower",self.dst["lower"])
                self.handle("upper",self.dst["upper"])
            elif self.code=="G05":
                self.slide()
            else:
                for key, dest in self.dst.items():
                    self.handle(key,dest,int(key=="core"))
                    if key=="socket":
                        self.begin("左臂撤出中央装配区")
                        self.move(0,self.home[0],turn=0.)
            self.begin("撤离并检查稳态")
            for i in range(len(self.home)):
                self.move(i,self.home[i],turn=0.)
        except Stop as exc:
            err = str(exc)
            self.begin("夹持异常，保留失败")
        self.wait(.62)
        cam = ([-.33,-.018,.791,1.296,112,-33] if self.code[0]=="E" else
               [-.291,-.06,.766,1.09,115,-40] if not self.dual else
               [-.081,-.012,.788,1.65,111,-34])
        return dict(time=self.signals, qpos=self.positions, ctrl=self.actions,
                    initial=dict(parts=self.src, targets=self.dst, xyz_ref="bottom centre, metres, yaw radians"),
                    evidence=self.summary(err), events=self.events,camera=cam)

    def summary(self, err):
        q = np.array(self.positions)
        ev = dict(robot_collisions=self.collisions, exception=err, objects={}, goals=self.dst, start=self.src)
        for k,sl in self.loc.items():
            x = q[:,sl]
            p = x[:,:3]
            contacts = self.sensors[k]
            forces = np.array(self.log[k])
            finger = forces.max(axis=1) > .10
            contact = np.flatnonzero(finger)
            pos,angle = self.pose(k)
            drift = np.linalg.norm(p[-250:]-pos,axis=1)
            da = np.linalg.norm(x[-250:,3:]-x[-1,3:],axis=1)
            surface = sorted(set().union(*contacts[-250:]))
            counts = {name:sum(name in s for s in contacts[-250:]) for name in surface}
            grasp = forces[:,(2 if k=="core" else 0):(4 if k=="core" else 2)].min(axis=1)>.1
            held = longest(grasp & (p[:,2] > self.src[k][2]+.046))
            ev["objects"][k] = dict(
                final=[*pos,angle], yaw_tilt_rad=2*np.arccos(np.clip(np.linalg.norm(x[-1,[3,6]]),0,1)),
                drift_m=max(drift), quaternion_drift=max(da), support_frames=counts,
                peak_travel_m=max(np.linalg.norm(p-p[0],axis=1)),
                last_touch_s=contact[-1]*arm.DT if len(contact) else -1.,
                first_touch_s=contact[0]*arm.DT if len(contact) else -1.,
                air_hold_s=held[0], air_start_s=held[1], end_free=not any(finger[-250:]),
                touch_s=arm.DT*finger.sum(), z_max=p[:,2].max(),
            )
        if self.code in ("E03","E04","G06"):
            k, dest = ({"E03":("old",self.dst.get("old")), "E04":("upper",S2),
                        "G06":("socket",self.dst.get("socket"))})[self.code]
            x = q[:,self.loc[k]]
            at = np.linalg.norm(x[:,:3]-dest[:3],axis=1) < .012
            released = np.max(np.array(self.log[k]),axis=1)<.05
            supported = np.array([bool(v) for v in self.sensors[k]])
            v = longest(released & supported & at)
            ev["buffer_s"], ev["buffer_start_s"] = v[:2]
        if self.code=="E04":
            k = "lower"
            pos = q[:,self.loc[k]][:,:3]
            good = np.linalg.norm(pos-self.dst[k][:3],axis=1)<.012
            settled = np.max(np.array(self.log[k]),axis=1)<.05
            ev["swap_settle_s"] = longest(settled & good)[1]
            idx = np.flatnonzero((np.max(np.array(self.log["upper"]),axis=1)>.1) &
                                 (np.asarray(self.signals)>ev["buffer_start_s"]+.1))
            ev["regrip_s"] = self.signals[idx[0]] if len(idx) else -1.
            ev["last_upper_contact_s"] = ev["objects"]["upper"]["last_touch_s"]
        if self.code=="E05":
            p = q[:,self.loc["stock"]][:,:3]
            crossing = abs(p[:,1]+.146)<.014
            ev["cross_frames"] = int(sum(crossing))
            ev["gap_error"] = np.max(abs(p[crossing,0]+.15), initial=0.)
            ev["cross_height"] = np.max(p[crossing,2],initial=0.)
            ev["cross_low"] = np.min(p[crossing,2],initial=1.)
            ev["cross_gripped"] = bool(np.all(np.array(self.log["stock"])[crossing,:2]>.1))
        if self.code=="E06":
            crate = q[:,self.loc["tray"]]
            insert = q[:,self.loc["insert"]]
            diff = insert[:,:3]-crate[:,:3]
            ev["max_cargo_offset_m"] = np.linalg.norm(diff[:,:2],axis=1).max()
            ev["cargo_height_range"] = [diff[:,2].min(), diff[:,2].max()]
        if self.code=="G05":
            ev["stop_contact_s"] = sum("hard_stop" in f for f in self.sensors["slide"])*arm.DT
        return ev
