"""Independent spring-assisted loading and unloading predicates."""
import numpy as np
from .core import ARMS, first, longest, norm, runs, tail


def dwell(mask,n):
    return next((a+n-1 for a,b in runs(mask) if b-a>=n),None)


def ordered(*ix):
    return None not in ix and all(a<b for a,b in zip(ix,ix[1:]))


def hinge(t,out):
    """Use measured angle, torque-free release, two contacts and actual payload support."""
    inbound=t.code=="F02"
    pos,v=t.obj("payload")
    x,y,z=pos[:,:3].T
    a=np.degrees(t.q[:,16])
    f=t.contacts[:,3]
    lever=t.ids["lever"]
    left=[t.ids[f"{ARMS[0]}_jaw{i}_pad"] for i in (0,1)]
    rows=[((t.a==lever)&(t.b==pad))|((t.b==lever)&(t.a==pad)) for pad in left]
    support=np.column_stack([t.force(r) for r in rows])
    open_= (a>=65.)&(support.min(axis=1)>0)
    closed=(abs(a)<2)&~t.hit(rows[0]|rows[1])&(abs(t.v[:,16])<.1)
    on=t.other("payload")
    grip,touch,load=t.fingers(on,ARMS[1])
    ok=[t.ids[n] for n in ("table_A","table_B","i5H_jaw0_pad","i5H_jaw1_pad")]
    unsafe=~(np.isin(on,ok)|rows[0]|rows[1])
    on_a,on_b=(t.hit((on==t.ids[name])&(f>0)) for name in ("table_A","table_B"))
    goal=t.geom[t.ids["table_B"]]["xyz"][0]
    at_a=on_a&(abs(x-.035)<.015)&(abs(y)<.015)
    at_b=on_b&(abs(x-goal)<.026)&(abs(y)<.022)
    quiet=(norm(v[:,:3])<.015)&(norm(v[:,3:])<.13)&(abs(z-t.body["payload"]["xyz"][2])<.006)
    air=~(on_a|on_b)
    raised=air&(z>.88)
    above_bin,above_table=raised&(x<.095),raised&(x>.255)
    if inbound:
        src,dst,lift,cross=at_b,at_a,above_table,above_bin
    else:
        src,dst,lift,cross=at_a,at_b,above_bin,above_table
    placed=dst&~touch&quiet
    masks={"open":(open_,100),"grasp":(grip&src,50),"lift":(grip&lift,50),
           "cross":(grip&cross,50),"placed":(placed,160),"closed":(placed&closed,100)}
    completed={}
    for name,(mask,n) in masks.items():
        end=completed[name]=dwell(mask,n)
        if end is not None:
            out.event(name,end+1-n,end+1)
    start,pick,up,over,set_down,seal=completed.values()
    out.test("closed_start",t.n>=250 and closed[:50].all() and src[50:80].all())
    out.test("open_before_grasp",ordered(start,first(touch),pick))
    out.test("held_through_cross",ordered(start,pick,up,over,set_down)
             and open_[start:set_down+1].all() and grip[pick:over+1].all()
             and not (air&~grip)[pick:set_down].any())
    out.test("closed_after_release",ordered(set_down,seal) and tail(placed)>=250 and tail(closed)>=100)
    out.test("no_interference",not unsafe.any(),"measured")
    out.metrics.update(peak_angle_deg=float(a.max()),lifted_over_rim_ticks=longest(raised&grip),
                       open_with_grip_ticks=longest(open_&grip),final_placed_ticks=tail(placed),
                       final_closed_ticks=tail(closed),first_bad_tick=first(t.hit(unsafe)),
                       min_lever_pad_N=float(support[open_].min()) if open_.any() else None,
                       grip_peak_each_N=load.max(axis=0).tolist(),completion_ticks=completed)


def multi(t,out):
    """Two separate workpieces, including the carried lid in F06."""
    code=t.code
    surfaces=("cart","table_A","table_B")
    def top(name):
        g=t.geom[t.ids[name]]
        return g["xyz"][2]+g["size"][2]
    floor=top("table_A")
    names=("payload","second")
    parts=[t.body[name]["id"] for name in names]
    both=np.isin(t.ba,parts)&np.isin(t.bb,parts)
    stack=t.hit(both)
    valid=both.copy() if code=="F04" else np.zeros_like(both)
    table_ids=[t.ids[name] for name in surfaces]
    falls=[]
    done=[]
    at_rest=[]
    for i,(arm,name) in enumerate(zip(ARMS,names)):
        on=t.other(name)
        pos,v=t.obj(name)
        height=pos[:,2]
        allowed=table_ids+[t.ids[f"{arm}_jaw{j}_pad"] for j in range(2)]
        if i and code=="F06":
            allowed += [t.ids[s] for s in ("wall0","wall1","edge0","edge1")]
        valid |=np.isin(on,allowed)
        falls.append(height.min()<floor-.04)
        grip,touch,_=t.fingers(on,arm)
        tables=[t.hit((on==g)&(t.contacts[:,3]>0)) for g in table_ids]
        cart,a,b=tables
        if i==0:
            src=src0=a if code=="F05" else cart
            dst=cart if code=="F05" else a
            empty=cart&~a
        else:
            src=src1=b
            rims=t.hit(on==t.ids["wall0"])&t.hit(on==t.ids["wall1"])
            dst={"F04":stack&~a,"F06":rims&~stack}.get(code,a)
        source_geom = table_ids[2] if i else table_ids[int(code=="F05")]
        out.metrics[name+"_src_contact_ticks"] = longest(grip&t.hit(on==source_geom))
        out.metrics[name+"_src_positive_load_ticks"] = longest(grip&src)
        half=t.geom[t.ids["part"+str(i)]]["size"][2]
        z=floor+half
        if i and code=="F04":
            z+=2*t.geom[t.ids["part0"]]["size"][2]
        if i and code=="F06":
            z=top("wall0")+half
        x=0.
        if code=="F03":
            x=.076 if i else -.076
        if code=="F05" and not i:
            x=t.geom[t.ids["cart"]]["xyz"][0]
        in_zone=(abs(pos[:,0]-x)<.012)&(abs(pos[:,1])<.012)&(abs(height-z)<.004)&(abs(pos[:,3])>.999657325)
        quiet=(norm(v[:,:3])<.015)&(norm(v[:,3:])<.13)
        high=height>floor+.135
        placed=dst&~touch&quiet&in_zone
        times=[]
        for key,mask,n in (("grip",grip&src,40),("lift",grip&high,50),("placed",placed,100)):
            k=dwell(mask,n)
            times.append(k)
            if k is not None:
                out.event(key+"_"+name,k+1-n,k+1)
        out.test(name+"_route",ordered(*times) and not (high&~grip).any())
        out.metrics[name+"_target_m"]=[x,0.,z]
        done.append(times)
        at_rest.append(placed)
    settled=tail(at_rest[0]&at_rest[1])
    out.metrics.update(settled_ticks=settled,first_bad_tick=first(t.hit(~valid)))
    out.test("initial_support",t.n>=250 and (src0&src1)[50:100].all())
    out.test("no_interference",valid.all() and not any(falls))
    out.test("two_released",settled>=250)
    sequence=ordered(done[0][-1],done[1][0],done[1][-1])
    if code=="F03":
        out.test("compartments",not stack.any() and settled>0)
    elif code=="F04":
        out.test("upper_on_base",sequence and tail(stack&~a)>=250)
    elif code=="F05":
        out.test("cleared_then_replaced",sequence and longest(empty&src1)>=100)
    elif code=="F06":
        out.test("supported_by_both_rims",sequence and tail(rims)>=250 and not stack.any())
