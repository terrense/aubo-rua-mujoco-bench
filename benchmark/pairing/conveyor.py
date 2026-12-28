"""Step-driven D01 / D06 device. One Station throughout; no oracle recipe calls."""
import math
import mujoco as mj
import numpy as np

from ..stage3.logistics import Station,L
from ..workshop.cell import DT,SPEED
from .shared.belt import TRACK,COLUMNS,TOOLS,GUARD_TICKS,STALL_TICKS,ACTORS,panel


class _Physical(Station):
    host=None

    def tick(self):
        host=self.host
        if host is None:  # legacy 80 step warm-up
            return super().tick()
        if host.tick>=host.deadline:
            host.timeout=True
            raise TimeoutError("deadline")
        host._trigger()
        if self.direction==1:
            if host.block_at is not None and self.d.qpos[19]>=host.block_at:
                if not self.jammed:
                    self.jammed=True
                    host.note("block","plant",float(self.d.qpos[19]),"m",phase="pre")
            if not self.jammed:
                self.travel=min(.647,self.travel+SPEED[0]*DT)
        self.d.ctrl[19]=self.travel
        before=self.direction
        mj.mj_step(self.m,self.d)
        self.ticks+=1
        self.sense()
        host.tick+=1
        host._record(before)


def _profile(s):
    """Same 0.29 / 0.082 / 0.29 / 0.08 s motion as Workshop.push(1).
    Local trigger only queues this once. Never advances extra time on a timer tick.
    """
    x,y,z=s.spec["switches_xyz_m"][1]
    initial=s.p[1].copy()
    target=np.array([x,y,z-.006,0.])
    steps=np.arange(1,146)/145
    u=(steps**3*(10+steps*(-15+6*steps)))[:,None]
    seq=np.concatenate([initial+(target-initial)*u,np.tile(target,(41,1)),
                        target+(initial-target)*u,np.tile(initial,(40,1))])
    joints=L.ik(1,seq[:,:3],seq[:,3])
    speed=np.diff(joints,axis=0,prepend=s.q[None,8:14])/DT
    return joints+speed*s.kv[8:14]


class Env:
    """Only observe() and act() replies are public. All others stay in harness."""
    def __init__(self,case):
        task,variant=case["task"],case["variant"]
        if task not in ("D01","D06") or variant not in ("base","normal","miss","jam"):
            raise ValueError("unknown setup")
        self.case=case
        self.block_at=.155 if task=="D06" else case.get("jam_m",.155) if variant=="jam" else None
        if self.block_at is not None and not .11<=self.block_at<=.20:
            raise ValueError("jam displacement outside calibration")
        self.short=variant=="miss"
        self.control=case.get("control","manual")
        self.s=s=_Physical(task,case["layout"],case["seed"])
        self.m,self.d=s.m,s.d
        self.preloaded=task=="D06"
        self.deadline=30000
        self.timeout=False
        self.tick=0
        self.rows=[]
        self.events=[]
        self.attempts=[]
        self.verified=0
        self.stall=0
        self.alarm=0
        self.ray=0
        self.locked=self.protection=False
        self.monitor={"on_arrival":True,"on_stall":True} if self.control=="default" else {}
        self.actor=0
        self.sequence=None
        self.trig=-1
        self.auto=_profile(s)
        self.wrists=[s.d.body(a+"_tool").id for a in L.ARMS]
        self.caps={k:i for i,k in enumerate(s.cap[:2])}
        self.pads={g:j for j,g in enumerate(s.pad[0]+s.pad[1])}
        self.initial=s.d.qpos.tolist()
        self.key0_z=float(s.spec["switches_xyz_m"][0][2])
        s.host=self
        if self.control=="default":
            self.note("arm","default",dict(self.monitor))

    def note(self,kind,actor,value,unit="1",phase="post"):
        self.events.append(dict(tick=self.tick,phase=phase,kind=kind,source="belt",actor=actor,
                                value=value,unit=unit,raw_ref="rows/"+str(self.tick-1) if self.tick else "initial"))

    def _trigger(self):
        s=self.s
        if self.monitor and s.running and self.sequence is None:
            gate=self.monitor.get("on_arrival") and s.signal and .253<s.mm()<.405
            jam=self.monitor.get("on_stall") and self.alarm
            if gate or jam:
                self.actor=3 if self.control=="default" else 2
                self.trig=self.tick
                self.sequence=iter(self.auto)
                self.note("trigger",ACTORS[self.actor],"optical" if gate else "alarm",phase="pre")
                self.monitor={}
        if self.sequence is not None:
            q=next(self.sequence,None)
            if q is not None:
                self.d.ctrl[8:14]=q
            else:
                self.sequence=None
                self.attempts.append(dict(button=1,start=self.trig,end=self.tick,actor=ACTORS[self.actor]))
                self.actor=0

    def _record(self,before):
        s,d=self.s,self.d
        k=self.tick
        q,v=d.qpos,d.qvel
        if s.running and abs(v[19])<.004 and s.surf==2:
            self.stall+=1
        else:
            self.stall=0
        if self.stall>=STALL_TICKS and not self.alarm:
            self.alarm=k
            s.alarm("jam")
            self.note("alarm","sensor",True)
        if s.running and ((self.alarm and k-self.alarm>=GUARD_TICKS) or L.TRAY+q[19]>=.390):
            self.note("takeover","protection",dict(reason="stall" if self.alarm else "overtravel",
                      x_m=float(L.TRAY+q[19]),drive=1,v_mps=float(v[19])))
            self.protection=True
            s.direction=0
        actor=4 if self.protection else self.actor
        if before!=s.direction:
            self.note("drive_edge",ACTORS[actor],s.direction)
        ray=-1
        if k%5==0:
            ray=int(s.camera_hits(.424))
            if ray and not self.ray:
                self.note("beam","sensor",True)
            self.ray=ray
        caps=fingers=0
        for a,b in d.contact.geom:
            if a in self.caps:
                i=self.caps[a]
                if b in s.pad[i]:
                    caps|=1<<i
            elif b in self.caps:
                i=self.caps[b]
                if a in s.pad[i]:
                    caps|=1<<i
            elif a>=s.prop and b in self.pads:
                fingers|=1<<self.pads[b]
            elif b>=s.prop and a in self.pads:
                fingers|=1<<self.pads[a]
        a,b=self.wrists
        pos=d.xpos
        self.rows.append([k,float(L.TRAY+q[19]),float(v[19]),s.direction,float(q[20]),float(q[21]),
                          caps,s.surf,fingers,*q[-7:-4].tolist(),
                          math.sqrt(v[-6:-3]@v[-6:-3]),math.sqrt(v[-3:]@v[-3:]),
                          float(1-2*(q[-3]**2+q[-2]**2)),float(q[-4]),ray,*s.pose.tolist(),
                          math.sqrt(v[16:19]@v[16:19]),
                          float(pos[a,0]),float(pos[a,2]),float(pos[b,0]),float(pos[b,2]),
                          int(bool(self.alarm)),int(self.locked),int(self.protection),actor,
                          float(s.min_clearance),int(bool(s.errors))])

    def advance(self,ticks):
        for _ in range(ticks):
            self.s.tick()

    def observe(self):
        s=self.s
        a,b=self.wrists
        pos=self.d.xpos
        return dict(**panel(float(L.TRAY+self.d.qpos[19]),float(self.d.qvel[19]),s.direction,self.ray),
                    optical_latched=bool(s.signal),cart_docked=bool(s.ready),holding=bool(s.grip[0]),
                    loaded=bool(s.unloaded),stable=bool(s.count[2]>=250 and not s.running),
                    stall_alarm=bool(self.alarm),monitor_armed=bool(self.monitor),
                    press_in_progress=self.sequence is not None,protection=self.protection,
                    verified_stop=bool(self.verified),isolated=self.locked,
                    withdrawn=bool(pos[a,0]<-.75 and pos[b,0]>.75 and min(pos[a,2],pos[b,2])>1.1))

    def act(self,skill,args):
        s=self.s
        denied=dict(status="blocked",error="interlock")
        invalid=dict(status="blocked",error="invalid_request")
        ok=dict(status="completed")
        if skill not in TOOLS or not isinstance(args,dict):
            return invalid
        if skill=="wait":
            ticks=args.get("ticks")
            if set(args)!={"ticks"} or type(ticks)!=int or not 1<=ticks<=2500:
                return invalid
            self.advance(ticks)
            return ok
        if skill=="arm_monitor":
            if set(args)!={"on_arrival","on_stall"} or any(type(v)!=bool for v in args.values()):
                return invalid
            if self.control!="delegated" or s.running or self.alarm or self.monitor:
                return denied
            self.monitor=dict(args)
            self.note("arm","agent",dict(args))
            return ok
        if args:
            return invalid
        if skill=="inspect":
            self.advance(280)
            if self.preloaded and not s.unloaded:
                s.unloaded=s.count[2]>=120 and not s.touch
            if self.attempts and not s.running and abs(self.d.qvel[19])<.004 and s.presses[1]:
                if not self.verified:
                    self.verified=self.tick
                    self.note("stop_recheck","agent",dict(drive=s.direction,v_mps=float(self.d.qvel[19])))
            return ok
        if self.sequence is not None or self.protection or s.errors:
            return denied
        try:
            if skill=="dispatch":
                if self.preloaded or s.ready or s.running or s.surf!=1:
                    return denied
                s.inbound()
            elif skill=="pick":
                if self.preloaded or not s.ready or s.surf!=1 or s.running or s.touch:
                    return denied
                s.take(0)
            elif skill=="load":
                if not s.grip[0] or s.running or self.preloaded:
                    return denied
                s.place_on_tray()
            elif skill in ("press_start","press_stop"):
                i=int(skill=="press_stop")
                if (not s.unloaded or s.touch or self.locked or not s.armed[i]
                        or (i==0 and (s.running or self.alarm or s.signal or (s.presses[0] and not self.verified)))
                        or (i==1 and not s.running)):
                    return denied
                if i==0:
                    self.verified=0
                short=bool(i==0 and self.short and not s.attempt[0])
                if i==1:
                    self.monitor={}
                start=self.tick
                self.actor=1
                self.note("press_attempt","agent",i)
                try:
                    s.push(i,short)
                    s.wait(.10)
                finally:
                    self.attempts.append(dict(button=i,start=start,end=self.tick,actor="agent"))
                    self.actor=0
                if short:
                    self.note("limited_stroke","plant",max(r[4] for r in self.rows[start:]),"m")
            elif skill=="isolate":
                if not self.verified or s.running or abs(self.d.qvel[19])>=.004 or not self.alarm:
                    return denied
                self.locked=True
                self.note("lockout","agent",True)
                self.advance(10)
            elif skill=="withdraw":
                if not self.verified or s.running or s.touch or not self.alarm:
                    return denied
                s.move(1,[.754,-.1,1.01,0.])
                s.move(0,[-.758,-.1,1.01,0.])
                s.wait(.3)
            else:
                return invalid
        except ValueError:
            return dict(status="blocked",error="motion_unavailable")
        return ok

    def evidence(self):
        return dict(track=TRACK,columns=COLUMNS,rows=self.rows,initial=self.initial,key0_z=self.key0_z,
                    tick=self.tick,deadline=self.deadline,timeout=self.timeout,
                    attempts=self.attempts,events=self.events,errors=list(self.s.errors),
                    verified_tick=self.verified,length_m=float(self.s.item["extents"][0]),
                    warmup_ticks=80,sample="pre-contact/aligned-post-position")
