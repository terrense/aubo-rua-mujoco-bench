"""Public control loop. Called only inside the PhysX expert transport context."""
from __future__ import annotations
import numpy as np

from .public import INSTRUCTION, SKILLS, Policy

OBSERVE_TICKS = 125


class Interlock(Exception):
    pass


def require(condition):
    if not condition:
        raise Interlock()


class Logistics:
    def __init__(self, task, key, channel):
        self.task = task
        self.code = key[0]
        self.s = s = task.Station(*key)
        self.result = None
        self.mass = None
        ref = getattr(channel,"mass_ref_g",None)
        if self.code == "C04" and ref is not None:
            s.e["mass_ref_g"] = float(ref)
        self.stopped = False
        self.line = self.code.startswith("D")
        channel.attach(s)

    def advance(self, ticks):
        for _ in range(ticks):
            self.s.tick()

    def arms(self):
        return [self.s.d.body(name + "_tool").xpos.copy() for name in ("i10H", "i5H")]

    def sensors(self):
        s = self.s
        status = dict(docked=bool(s.ready), gripping=bool(s.grip[0]),
                      on_cart=s.surf == 1, on_tray=s.surf == 2,
                      interlock=bool(s.errors))
        if not self.line:
            return dict(status, scale_g=self.mass, appearance=s.item["object_id"].split("_",1)[1])
        if self.code == "D06":
            status["alarm"] = s.active
        left, right = self.arms()
        x, v = float(s.mm()), float(s.d.qvel[19])
        return dict(status, motion_stopped=abs(v) < .004, drive_enabled=bool(s.direction),
                    rim_visible=s.rim_visible, rim_sample_tick=s.rim_sample_tick,
                    optical_latched=bool(s.signal),
                    center_in_pick_window=.253 < x < .405,
                    encoder_mm=round(x*1000), speed_mm_s=round(v*1000),
                    arms_clear=bool(left[0] < -.75 and right[0] > .75 and
                                    min(left[2],right[2]) > 1.1))

    def observe(self):
        if self.code == "D06" and self.s.running and not self.s.active:
            # The historical station has an audible alarm; give control back
            # on the next 10 ms poll. No intervention takes place here.
            for _ in range(OBSERVE_TICKS // 5):
                self.advance(5)
                if self.s.active:
                    break
        else:
            self.advance(OBSERVE_TICKS)

    def action(self, name):
        s = self.s
        if name == "confirm":
            self.advance(170)
            return
        if name == "verify":
            self.result = s.finish()
            return
        self.result = None
        if name == "inbound":
            require(not s.ready and not s.running and s.surf == 1)
            s.inbound()
        elif name == "check_load":
            require(not s.running and s.surf == 2)
            s.note("Inspect the carrier", [0.,-.025,.812,2.99,78,-26])
            s.loaded()
        elif name == "pick":
            require(s.ready and s.surf in (1, 2) and not s.running and not s.touch)
            s.take(0)
        elif name == "place":
            require(s.grip[0] and not s.running)
            s.place_on_tray()
        elif name == "weigh":
            require(s.surf == 2 and not s.touch and not s.running)
            self.mass = round(float(s.measure_mass()), 1)
        elif name == "retain":
            require(s.surf == 2 and not s.touch and not s.running)
            s.wait(.80)
        elif name == "reload":
            require(s.ready and s.grip[0] and not s.running)
            self.task.old.load_cart(s)
        elif name == "start":
            require(s.unloaded and s.surf == 2 and not s.running and not s.touch and s.armed[0])
            s.note("Press forward", [0.,-.025,.812,2.99,78,-26])
            s.push(0)
            s.wait(.10)
        elif name == "stop":
            require(s.direction == 1 and s.armed[1])
            s.e["optical"] = bool(s.signal)
            s.e["stall"] = [s.active, s.direction, float(s.d.qvel[19]), s.surf]
            s.press_key(1)
            s.e["arrival"] = [s.mm(),float(s.d.qvel[19]),s.direction,s.surf]
            self.stopped = not s.running
        elif name == "withdraw":
            require(self.stopped and not s.running and abs(s.d.qvel[19]) < .004 and not s.touch)
            s.move(1,[.754,-.1,1.01,0.])
            s.move(0,[-.758,-.1,1.01,0.])
            s.wait(.3)
            s.e["withdraw"] = self.arms()
        else:
            raise Interlock()

    def output(self):
        s = self.s
        result = self.result or dict(initial=s.initial, events=s.steps, evidence=s.e)
        return dict(**result, layout_spec=s.spec, assets=[s.item["object_id"]])


def dispatch(cell, policy, channel):
    code = cell.code
    fn = policy if callable(policy) else Policy(policy)
    receipt = None
    trace = []
    while True:
        sensors = cell.sensors()
        if policy in ("masked", "category"):
            sensors.pop("scale_g",None)
        obs = dict(task=code, instruction=INSTRUCTION[code], skills=list(SKILLS[code]),
                   sensors=sensors, receipt=receipt)
        request = channel.decide(fn, obs, cell.advance)
        op = request["op"]
        start = int(round(cell.s.d.time*500))
        if op in ("finish","abort"):
            terminal = dict(request_id=request["request_id"], action=op, status="completed",
                            start_tick=start, end_tick=start, error=None)
            trace.append(terminal)
            if callable(getattr(channel, "receipt", None)):
                channel.receipt(terminal)
            result = cell.output()
            result["public_actions"] = trace
            result["claim"] = request.get("claim") if op == "finish" else None
            result["termination"] = op
            return result
        name = request.get("skill") if op == "act" else op
        status = "completed"
        error = None
        try:
            if op == "observe":
                if hasattr(cell, "observe"):
                    cell.observe()
                else:
                    cell.advance(OBSERVE_TICKS)
            elif op == "act" and name in SKILLS[code] and request.get("args") == {}:
                cell.action(name)
            else:
                status, error = "rejected", "unknown_action"
        except Interlock:
            status, error = "rejected", "interlock"
        receipt = dict(request_id=request["request_id"], action=name,
                       status=status, error=error, start_tick=start,
                       end_tick=int(round(cell.s.d.time*500)))
        trace.append(receipt)
        if callable(getattr(channel, "receipt", None)):
            channel.receipt(receipt)


class Scale:
    """Dual load cells. Quantised readings are the only public mass channel."""
    code = "H02"

    def __init__(self, task, key, channel):
        self.task = task
        self.s = s = task.Bench(*key)
        self.twins = bool(getattr(channel, "twins", False))
        self.channel = channel
        if self.twins:
            # The GPU collision boxes are identical. The old mesh's width
            # and grip offset are no longer valid for either article.
            s.items = {}
        self.measured = None
        self.picked = None
        self.released = False
        self.initial = [s.pose("load"+str(i)) for i in range(2)]
        channel.attach(s)

    def advance(self, ticks):
        for _ in range(ticks):
            self.s.tick(self.s.q)

    def sensors(self):
        s = self.s
        force = {}
        for j,(a,b) in enumerate(s.d.contact.geom):
            if b in s.pads:
                a,b = b,a
            if a in s.pads and s.index[b] in ("load0","load1"):
                force[a] = force.get(a,0.) + float(s.d.contact.normal[j])
        return dict(scale_g=self.measured, gripping=sum(x > .1 for x in force.values()) >= 2,
                    appearance=["article" if "load"+str(i) in s.items else "box" for i in range(2)])

    def action(self, name):
        s = self.s
        if name == "weigh":
            require(self.picked is None)
            s.stage("Read the two load cells")
            force = np.zeros((200,2))
            for t in range(len(force)):
                self.advance(1)
                for k,(a,b) in enumerate(s.d.contact.geom):
                    pair = {s.index[a],s.index[b]}
                    for i in (0,1):
                        if pair == {"scale"+str(i), "load"+str(i)}:
                            force[t,i] += s.d.contact.normal[k]
            s.metrics["support_N"] = force.mean(axis=0)
            s.metrics["scale_samples"] = len(force)
            self.measured = np.round(force.mean(axis=0)*1000/9.81, 1).tolist()
            self.initial = [s.pose("load"+str(i)) for i in range(2)]
        elif name in ("pick_left", "pick_right"):
            require(self.picked is None)
            which = int(name == "pick_right")
            s.stage("Pick " + ("right" if which else "left"))
            s.grip("load"+str(which), blind=self.twins)
            self.picked = which
            require(s.grips[-1]["pads"] == 2)
        elif name == "reject":
            require(self.picked is not None and not self.released and s.grips[-1]["pads"] == 2)
            s.stage("Place in the reject zone")
            s.put("load"+str(self.picked),self.task.OUT)
            self.released = True
        elif name == "verify":
            s.wait(.5)
        else:
            raise Interlock()

    def output(self):
        s = self.s
        names = ["load0","load1"]
        result = s.metrics
        # Private reference data is consulted only after termination. Do
        # not substitute the historical colour/mesh assignment for twin mass.
        light = getattr(self.channel, "light_index", None) if self.twins else s.cfg["side"]
        result.update(contacts=sorted(s.contacts), grips=s.grips, workpieces=s.items,
                      final={n:s.pose(n) for n in names}, support={},
                      light=self.picked, true_light=light,
                      max_speed=max(np.linalg.norm(s.d.joint(n+"_free").qvel) for n in names))
        if light in (0,1):
            keep = 1-light
            result["kept_delta"] = np.linalg.norm(s.pose(names[keep])-self.initial[keep])
        for name in s.items:
            ids = [g for g,v in s.index.items() if v == name]
            gaps = [s.d.geom_xpos[g,2]-abs(s.d.geom_xmat[g,6:])@s.m.geom_size[g]
                    - self.task.Z for g in ids]
            support = any({s.index[a],s.index[b]} == {"bench",name} for a,b in s.d.contact.geom)
            result["support"][name] = dict(bottom_gap_m=min(gaps),on_bench=support)
        return dict(initial=dict(loads=self.initial),events=s.events,evidence=result,
                    layout_spec=dict(bench_translation_m=s.shift),
                    assets=[v["id"] for v in s.items.values()])


class Handoff:
    code = "B01"

    def __init__(self, task, key, channel):
        self.task = task
        self.episode = task.base.episode
        self.spec = task.layout_spec(key[1],key[0])
        self.s = s = self.episode.Run("018","direct",seed=key[2])
        s.begin("Locate")
        s.wait(.45)
        self.grips = None
        self.error = ""
        channel.attach(s)

    def advance(self, ticks):
        if ticks:
            self.s.wait(ticks*.002)

    def sensors(self):
        s = self.s
        return dict(grip_left=bool(s.signals[-1][0]), grip_right=bool(s.signals[-1][1]),
                    pad_force_N=np.round(s.forces[-1],2).tolist(),
                    on_B=s.signals[-1][4] == 3)

    def action(self, name):
        s, ep = self.s, self.episode
        s.begin(name)
        try:
            if name == "pick":
                options = ep.proposals(s.short,s.m,s.d,s.route)
                require(bool(options))
                self.grips = options[0]
                self.dest, self.angle, _ = ep.solve(s.short,s.m,s.d,s.route,self.grips)
                s.pick(0,self.grips[0])
            elif name == "present":
                require(self.grips is not None)
                s.check(0)
                s.bring(0,self.dest,self.angle,False)
                s.wait(.18)
            elif name == "receive":
                require(self.grips is not None)
                s.check(0)
                a,b = self.grips
                picks = ep.grasps(s.short,s.m,s.d)
                require(bool(picks))
                second = min(picks,key=lambda g:abs(g.x-b.x)+.1*g.quality_cost)
                require(second.x-a.x >= .042)
                s.pick(1,second)
            elif name == "release":
                s.check(0)
                s.wait(.16)
                s.check(1)
                s.release(0)
            elif name == "deliver":
                s.check(1)
                s.bring(1,np.array([self.task.cell.GOAL,0.,ep.Z]),0.,True)
            elif name == "verify":
                s.wait(.65)
            else:
                raise Interlock()
        except ep.Stop as error:
            self.error = str(error)
            raise Interlock() from error

    def output(self):
        s = self.s
        result = dict(samples=self.task.base.sequence(s.signals), item=s.meta["object_id"],
                      grips=s.measured, error=self.error,
                      final_mm=self.episode.millimetres(s.d.qpos[-7:-4]))
        result.update(self.task.base.mesh_grade(s.route,s.signals))
        return dict(initial=dict(item=s.meta["object_id"],xy_mm=s.meta["initial_xy_mm"],
                                 yaw_deg=s.meta["initial_yaw_deg"]),
                    layout_spec=self.spec, assets=[s.meta["object_id"]],
                    events=[[round(v["start"]*.002,4),v["name"]] for v in s.steps],
                    evidence=result)


def run(task, key, *, policy, channel):
    code, layout, seed = key
    if code == "B01":
        with task.calibration(task.layout_spec(layout,code),code,seed):
            return dispatch(Handoff(task,key,channel),policy,channel)
    if code == "H02":
        return dispatch(Scale(task,key,channel),policy,channel)
    if code not in ("D01","C04","D06"):
        raise ValueError("unsupported paired task")
    return dispatch(Logistics(task,key,channel),policy,channel)
