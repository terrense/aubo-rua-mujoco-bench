"""Rack and assembly evidence from load ownership, poses and supporting contacts."""
from .core import ARMS, first, longest, norm, runs
from benchmark.stage3.fixtures import setup, spec
import numpy as np


def fixtures(t,out):
    code,layout,seed = t.key
    src,goals = setup(code,layout,seed)
    cfg = spec(code,layout)
    targets = list(goals)
    parts = {k:t.body["part_"+k]["id"] for k in src}
    ids = list(parts.values())
    other_ids = np.where(np.isin(t.ba,ids),t.b,t.a)
    robot = np.array([g["mask"][0] in (2,4) and not g["name"].endswith("_pad") for g in t.geom])
    valid = (np.isin(t.ba,ids)|np.isin(t.bb,ids))&~robot[other_ids]
    out.test("no_robot_interference",valid.all(),"measured")
    xyz, angle, gripped, touched, stable, placed, raised = {}, {}, {}, {}, {}, {}, {}

    def support(name,base):
        other = t.other("part_"+name)
        if base in parts and base not in ("upper","lower"):
            hit = (other>=0)&(t.owner[np.maximum(other,0)]==parts[base])
        else:
            hit = other==t.ids[base]
        return t.hit(hit & (t.contacts[:,3]>0))

    for name in src:
        part = "part_"+name
        pos,_ = t.obj(part)
        xyz[name] = p = pos[:,:3]
        w,x,y,z = pos[:,3:].T
        angle[name] = np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        o = t.other(part)
        by = int(name=="core")
        grip,touch,_ = t.fingers(o,ARMS[by])
        if code=="G06":
            touch |= t.fingers(o,ARMS[1-by])[1]
        gripped[name],touched[name] = grip,touch
        stable[name] = (t.n>=250 and not touch[-250:].any()
                        and max(norm(p[-250:]-p[-1]))<.001
                        and max(norm(pos[-250:,3:]-pos[-1,3:]))<.01
                        and np.hypot(w[-1],z[-1])>np.cos(.02))
        raised[name] = longest(grip&(p[:,2]>src[name][2]+.046))
    out.test("stable_all",all(stable.values()))
    out.metrics["lift_ticks"] = raised
    if code!="G05":
        out.test("both_pads_above_source",all(raised[k]>=60 for k in targets))

    def fit(name,base,xy=.003,theta=.05):
        goal = goals[name]
        p = xyz[name][-1]
        return (norm(p[:2]-goal[:2])<xy and abs(p[2]-goal[2])<.002
                and abs(angle[name][-1]-goal[3])<theta and support(name,base)[-250:].sum()>=245)

    def release(name,goal):
        mask = (norm(xyz[name]-goal[:3])<.012)&~touched[name]
        other = t.other("part_"+name)
        surfaces = t.hit((other>=0) & (t.contacts[:,3]>0))
        return runs(mask&surfaces)

    if code[0]=="E":
        shelves = dict(red="platen",yellow="upper",blue="lower",old="platen",new="upper",
                       lower="upper",upper="lower",stock="lower",tray="upper")
        out.test("goal_and_shelf",all(fit(n,shelves[n],.012) for n in targets))
    if code=="E01":
        p = xyz["reserve"]
        out.test("reserve_untouched",not touched["reserve"].any() and max(norm(p-p[0]))<.002
                 and support("reserve","upper")[-250:].sum()>=245)
    if code=="E02":
        y,b = xyz["yellow"][-1],xyz["blue"][-1]
        out.test("separate_bays",y[2]>b[2]+.08 and y[0]<b[0]-.35)
    if code in ("E03","G06"):
        a,b = ("old","new") if code=="E03" else ("socket","core")
        picked = first(touched[b])
        out.test("release_before_pick",picked is not None and any(
                 0<i<picked-250 and j-i>=(250 if code=="E03" else 251) for i,j in release(a,goals[a])))
    if code=="E04":
        low = first(touched["lower"])
        intervals = release("upper",[cfg["buffer_x_m"],-.235,.7])
        stored = next((i for i,j in intervals if j-i>=250 and i>0),None)
        out.test("buffer",stored is not None and low is not None and stored<low)
        second = None if stored is None else first(touched["upper"]&(np.arange(t.n)>stored+50))
        out.test("swap_order",second is not None and any(stored<i<second-125
                 for i,_ in release("lower",goals["lower"])))
    if code=="E05":
        x,y,z = xyz["stock"].T
        cut = abs(y+.146)<.014
        out.test("gate",cut.sum()>=5 and gripped["stock"][cut].all()
                 and max(abs(x[cut]-cfg["gate_center_m"]))<.025 and min(z[cut])>.788 and max(z[cut])<.840)
    if code=="E06":
        shift = xyz["insert"]-xyz["tray"]
        out.test("cargo_on_tray",max(norm(shift[:,:2]))<.027 and min(shift[:,2])>.008
                 and max(shift[:,2])<.016 and support("insert","tray")[-250:].sum()>=245)
        out.test("no_direct_pick",not touched["insert"].any(),"measured")
    if code in ("G01","G02","G03","G04","G06"):
        item = dict(G01="pin",G02="key",G03="ring",G04="bridge",G06="socket")[code]
        out.test("fit_seat",fit(item,"seat",.004 if code=="G03" else .003,
                  dict(G02=.025,G04=.024).get(code,.05)))
    if code=="G02":
        out.test("in_hand_rotation",abs(angle["key"][-1]-src["key"][3])>.20)
    if code=="G04":
        a,g = angle["bridge"][-1], goals["bridge"]
        for sign in (-1,1):
            tip = xyz["bridge"][-1]-g[:3]+sign*.056*np.array([
                np.cos(a)-np.cos(g[3]),np.sin(a)-np.sin(g[3]),0.])
            out.test("hole_"+str(sign),norm(tip)<.003)
    if code=="G05":
        out.test("push_without_lift",touched["slide"].sum()>100 and max(xyz["slide"][:,2])<.702)
        out.test("hard_stop",fit("slide","platen",.005) and support("slide","hard_stop").sum()>20)
    if code=="G06":
        rel = xyz["core"][-1]-xyz["socket"][-1]
        out.test("core_in_socket",norm(rel[:2])<.004 and abs(rel[2]-.009)<.0015
                 and abs(angle["core"][-1]-angle["socket"][-1])<.025
                 and support("core","socket")[-250:].sum()>=245)
