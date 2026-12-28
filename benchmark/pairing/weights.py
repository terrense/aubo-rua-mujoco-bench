"""C04/H02 stepable MuJoCo devices. Keep Stage 3 frozen and never call its oracle."""
from __future__ import annotations

import math
import mujoco as mj
import numpy as np

from benchmark.scenes import _bind
from benchmark.stage3 import bench as b, logistics as l
from benchmark.stage3.parts import assignment
from .shared.weigh import TOOLS


def _cart_model(code, layout, seed, variant):
    m = l.model(code, layout, seed)
    if variant != "base":
        load = m.body("payload")
        ratio = (.045 if variant == "low" else .075) / float(load.mass[0])
        load.mass[:] *= ratio
        load.inertia[:] *= ratio
        mj.mj_setConst(m, mj.MjData(m))
    return m


def _bench_items(code, seed, bit, variant):
    items = assignment(code, seed, bit)
    if variant == "base":
        return items
    # Both bodies get the *same* 9-slice contact profile and visual mesh;
    # assign mass by volume in the original installer and recompile inertia.
    profile = next(iter(items.values()))
    light = int(variant == "high")
    return {f"load{j}": dict(profile, mass_kg=.078 if j == light else .151)
            for j in range(2)}


class _Cart(l.Station):
    recorder = None

    def tick(self):
        if self.recorder is None:  # historical warmup
            return super().tick()
        self.recorder.before()
        super().tick()
        self.recorder.cart_sample()


class _Bench(b.Bench):
    recorder = None

    def tick(self, u):
        if self.recorder is None:
            return super().tick(u)
        self.recorder.before()
        super().tick(u)
        self.recorder.bench_sample()


class Env:
    """Post-warmup tick 0. Contact forces and transforms are pre-integration.
    No decision is made here about which item to remove or where to route it.
    """
    def __init__(self, case):
        task, layout, seed = (case[k] for k in ("task","layout","seed"))
        if task not in TOOLS or case["variant"] not in ("low","high","base"):
            raise ValueError("unsupported fixture")
        self.task = task
        self.tick = 0
        self.rows = []
        self.sample = False
        self.reading = None
        self.deadline = 30000 if task == "C04" else 12000
        self.cart = task == "C04"
        if self.cart:
            def model(c, idx, s):
                return _cart_model(c, idx, s, case["variant"])
            station = _Cart.__new__(_Cart)
            _bind(l.Station.__init__, model=model)(station, task, layout, seed)
            names = ["payload"]
        else:
            def assign(c, s, bit):
                return _bench_items(c, s, bit, case["variant"])
            model = _bind(b.model, assignment=assign)
            station = _Bench.__new__(_Bench)
            _bind(b.Bench.__init__, assignment=assign, model=model)(station, task, layout, seed)
            names = ["load0","load1"]
        self.s = station
        self.m = m = station.m
        self.d = d = station.d
        if m.neq or not math.isclose(m.opt.timestep,.002):
            raise ValueError("invalid dynamics")
        self.mass = [float(m.body(k).mass[0]) for k in names]
        self.pads = {m.geom("i10H_jaw"+str(j)+"_pad").id:1<<j for j in range(2)}
        self.load = {i:j for j,n in enumerate(names)
                     for i in np.flatnonzero((m.geom_bodyid==m.body(n).id)&(m.geom_contype!=0))}
        self.part_ids = [np.array([g for g,v in self.load.items() if v==j]) for j in range(len(names))]
        self.scales = [m.geom(k).id for k in (["tray"] if self.cart else ["scale0","scale1"])]
        if not self.cart:
            self.table = m.geom("bench").id
        self.f = np.empty(6)
        self.init = dict(
            origin_tick=round(d.time/.002), sample_phase="pre_integration",
            mass_kg=self.mass, inertia_kg_m2=[m.body(k).inertia.tolist() for k in names],
            com_m=[m.body(k).ipos.tolist() for k in names],
            pose_wxyz=[d.qpos[-7*(len(names)-j):][:7].tolist() for j in range(len(names))],
            initial_qpos=d.qpos.tolist(), initial_qvel=d.qvel.tolist(),
            gravity_m_s2=float(-m.opt.gravity[2]),
        )
        if self.cart:
            self.init.update(park_m=station.park[:2].tolist(), gate_m=l.old.BASE[:2].tolist(),
                             scale_m=[float(station.rack.TRAY),0.])
            self.tray=m.geom("tray").id
        else:
            self.init.update(reject_m=(np.array(b.OUT)+station.shift[:2]).tolist(),
                             bench_z_m=float(b.Z))
        self.names=names
        station.recorder=self

    def before(self):
        if self.tick>=self.deadline:
            raise TimeoutError("simulation deadline")
        d=self.d
        if self.cart:
            self.v_cart = float(np.linalg.norm(d.qvel[16:19]))
            self.v_belt = float(d.qvel[19])
            self.v_linear = float(np.linalg.norm(d.qvel[-6:-3]))
            self.v_angular = float(np.linalg.norm(d.qvel[-3:]))
            self.agv = self.s.pose.tolist()
        else:
            self.speed = [float(np.linalg.norm(d.qvel[-12:-6])),float(np.linalg.norm(d.qvel[-6:]))]

    def cart_sample(self):
        d,s = self.d,self.s
        # MuJoCo contact normals for the actual payload/tray pair only.
        force=0.
        mask=0
        for j,(g,h) in enumerate(d.contact.geom):
            if h in self.load:
                g,h=h,g
            if g not in self.load:
                continue
            mask |= self.pads.get(h,0)
            if h==self.tray:
                mj.mj_contactForce(self.m,d,j,self.f)
                force+=float(self.f[0])
        body=d.body("payload")
        self.rows.append([self.tick, int(self.sample), force, int(s.surf), mask,
                          int(s.touch), *body.xpos.tolist(), float(body.xmat[8]),
                          self.v_linear,self.v_angular,*self.agv[:2],self.v_cart,
                          self.v_belt,int(s.direction),float(s.min_clearance),
                          int(bool(s.errors)),int(s.ready),self.agv[2]])
        self.tick+=1

    def bench_sample(self):
        m,d = self.m,self.d
        force=[0.,0.]
        mask=[0,0]
        on=[0,0]
        for j,(g,h) in enumerate(d.contact.geom):
            if h in self.load:
                g,h=h,g
            i=self.load.get(g)
            if i is None:
                continue
            mask[i] |= self.pads.get(h,0)
            if h==self.scales[i]:
                mj.mj_contactForce(m,d,j,self.f)
                force[i]+=float(self.f[0])
            if h==self.table:
                on[i]=1
        row=[self.tick,int(self.sample),*force]
        for i,name in enumerate(self.names):
            ids=self.part_ids[i]
            gap=(d.geom_xpos[ids,2]-np.sum(abs(d.geom_xmat[ids,6:])*m.geom_size[ids],axis=1)).min()-b.Z
            row += [*d.body(name).xpos.tolist(),self.speed[i],mask[i],on[i],float(gap)]
        self.rows.append(row)
        self.tick+=1

    def advance(self,ticks):
        if not isinstance(ticks,int) or ticks<0:
            raise ValueError("invalid tick count")
        if ticks:
            self.s.wait(min(ticks,self.deadline-self.tick)*.002)
        if self.tick>=self.deadline:
            raise TimeoutError("simulation deadline")

    def observe(self):
        # Only the metrology channel reveals weight. Other outputs are binary
        # switches. Neither continuous coordinates nor holding torques leak.
        s=self.s
        if self.cart:
            return dict(docked=bool(s.ready),holding=bool(s.grip[0]),
                        on_cart=s.surf==1,on_scale=s.surf==2,
                        scale_kg=self.reading)
        return dict(holding=bool(self.rows and any(self.rows[-1][j]==3 for j in (8,15))),
                    scale_N=self.reading)

    def _read(self):
        n=150 if self.cart else 200
        self.sample=True
        try:
            self.advance(n)
        finally:
            self.sample=False
        if self.cart:
            kg=math.fsum(r[2] for r in self.rows[-n:])/n/self.init["gravity_m_s2"]
            self.reading=round(kg,5)
        else:
            self.reading=[round(math.fsum(r[j] for r in self.rows[-n:])/n,4)
                          for j in (2,3)]

    def act(self,skill,args):
        if skill not in TOOLS[self.task] or args!={}:
            return dict(ok=False,error="invalid_request")
        start=self.tick
        s=self.s
        try:
            if skill=="read_scale":
                self._read()
            elif self.cart:
                if skill=="dock" and not s.ready and not s.touch:
                    s.inbound()
                elif skill in ("pick_cart","pick_scale") and s.ready and not s.touch:
                    if s.surf != (1 if skill=="pick_cart" else 2):
                        return dict(ok=False,error="empty")
                    s.take(0)
                elif skill in ("place_scale","place_cart") and s.ready and s.grip[0]:
                    if skill=="place_scale":
                        s.place_on_tray()
                    else:
                        s.put(0,(*s.pose[:2],s.rack.CARTZ))
                else:
                    return dict(ok=False,error="interlock")
                # Fixed service slots prevent exposing a mass-dependent servo time.
                ticks=dict(dock=6200,pick_cart=2500,pick_scale=2500,
                           place_scale=3000,place_cart=3000)[skill]
                self.advance(max(0,ticks-(self.tick-start)))
            elif skill in ("pick_left","pick_right"):
                idx=int(skill=="pick_right")
                if self.observe()["holding"] or (self.rows and self.rows[-1][2+idx]<=.5):
                    return dict(ok=False,error="interlock")
                s.grip(self.names[idx])
            else:
                if not self.observe()["holding"]:
                    return dict(ok=False,error="interlock")
                idx=int(self.rows[-1][15]==3)
                s.put(self.names[idx],b.OUT)
                self.advance(250)
        except ValueError:
            return dict(ok=False,error="control_failure")
        return dict(ok=True,error=None)

    def evidence(self):
        return {"init":self.init,"samples":self.rows,"ticks":self.tick}
