"""Engine-free C04/H02 protocol. All distances in metres, times in 2 ms ticks."""
import math

TOOLS={"C04":["dock","pick_cart","place_scale","read_scale","pick_scale","place_cart"],
       "H02":["read_scale","pick_left","pick_right","place_reject"]}
GOALS={
    "C04":"调车入框并停稳，取原件置于称台。实测超过 0.060 kg 时留在台上复检，否则回装原车。完成分流后申报 delivered。",
    "H02":"读取两台支撑力，取出较轻件放入剔料区，另一件保持原位。完成后申报 delivered。",
}


def mask(obs_or_reply):
    """Omit only weight readings. Tool names, status and timing stay fixed."""
    if isinstance(obs_or_reply,dict):
        return {k:None if k in ("scale_N","scale_kg") else mask(v)
                for k,v in obs_or_reply.items()}
    if isinstance(obs_or_reply,list):
        return [mask(r) for r in obs_or_reply]
    return obs_or_reply


def policy(obs,history,mode):
    """JSON-only client. Open loop uses fixed retain/right choices."""
    c04=obs["goal"]==GOALS["C04"]
    n=len(history)
    static=mode in ("open","masked")
    def act(k):
        return {"op":"act","skill":k,"args":{}}
    if c04:
        if n<4:
            return act(TOOLS["C04"][n])
        value=None if static else obs["sensors"].get("scale_kg")
        if n<6 and value is not None and value<=.060:
            return act(TOOLS["C04"][n])
    else:
        if n==0:
            return act("read_scale")
        if n==1:
            value=None if static else obs["sensors"].get("scale_N")
            return act("pick_left" if value and value[0]<value[1] else "pick_right")
        if n==2:
            return act("place_reject")
    return {"op":"finish","claim":"delivered"}


# Shared column contract. Each row is one 2 ms physics sample. Force, pose
# and velocities describe the pre-integration state (contact solved on it).
CART=["tick","reading","N","surface","pads","touch","x","y","z","upright",
      "linear_speed","angular_speed","agv_x","agv_y","agv_speed","belt_speed",
      "drive","minimum_clearance","collision_or_interlock","park_switch","agv_yaw"]
BENCH=["tick","reading","left_N","right_N"]+[
    side+"_"+key for side in ("left","right")
    for key in ("x","y","z","speed","pads","table_contact","bottom_gap")]


def _park(r,park):
    c,s=abs(math.cos(r[20])),abs(math.sin(r[20]))
    return min(.291-abs(r[12]-park[0])-.24*c-.212*s,
               .258-abs(r[13]-park[1])-.212*c-.24*s)>=0 and (
               math.dist(r[12:14],park)<.012 and r[14]<.005)


def _lift(rows,start,surface):
    """First 100 ms of real bilateral grip followed by a free lift above 0.8 m."""
    held=0
    supported=False
    for i in range(start,len(rows)):
        r=rows[i]
        if not held and r[3]==surface:
            supported=True
        held=held+1 if r[4]==3 else 0
        if supported and held>=50 and not r[3] and r[8]>.8:
            return i
    return None


def _cart(rows,init,mass):
    first,last=rows[0],rows[-1]
    park=init["park_m"]
    dock=next((i for i,r in enumerate(rows) if r[19] and _park(r,park) and r[3]==1),None)
    first_lift=_lift(rows,dock,1) if dock is not None else None
    start=first_lift or 0
    read=[r for r in rows[start:] if r[1] and r[3]==2 and not r[5] and r[2]>0]
    kg=(math.fsum(r[2] for r in read)/len(read)/init["gravity_m_s2"]) if read else None
    threshold=.06
    heavy=mass[0]>threshold
    target="retain" if heavy else "reload"
    returned=_lift(rows,read[0][0],2) if read else None
    choice={2:"retain",1:"reload"}.get(last[3]) if first_lift is not None and read else None
    tail=rows[-250:]
    released=len(tail)==250 and all(not r[5] and r[3]==last[3] and
                r[10]<.015 and r[11]<.13 for r in tail)
    checks=dict(
        source_at_gate=first[3]==1 and math.dist(first[12:14],init["gate_m"])<.012,
        safe_docking=dock is not None and _park(last,park) and
                     all(not r[5] for r in rows[:dock]),
        interlocks=all(r[17]>=0 and not r[18] and not r[16] for r in rows),
        stopped=abs(last[15])<.004 and last[14]<.005,
        lift_from_cart=first_lift is not None,
        valid_weighing=len(read)>=100 and abs(kg-mass[0])<.002,
        threshold=(kg is not None and (kg>threshold)==heavy),
        regrip_if_needed=heavy or (returned is not None and
                                 sum(r[0]<returned for r in read)>=100),
        stable=last[9]>.995 and released,
        correct_route=choice==target and (
             all(math.dist(r[6:8],init["scale_m"])<.021 for r in tail)
             if heavy else math.dist(last[6:8],last[12:14])<.024))
    return checks,dict(target=target,choice=choice,measured=kg,unit="kg",count=len(read),
                       dock_tick=dock,lift_tick=first_lift,return_lift_tick=returned)


def _bench(rows,init,mass):
    read=[r for r in rows if r[1] and not r[8] and not r[15] and min(r[2:4])>.5]
    force=[math.fsum(r[j] for r in read)/len(read) for j in (2,3)] if read else None
    light=int(mass[1]<mass[0])
    target=("left","right")[light]
    keep=4+7*(1-light)
    j=4+7*light
    first,last=rows[0],rows[-1]
    picked=[(r[0],i) for r in rows for i,base in enumerate((4,11))
            if r[base+4]==3 and r[base+2]-first[base+2]>.078 and
            not r[base+5] and r[2+i]==0]
    pick=picked[0] if picked else None
    choice=("left","right")[pick[1]] if pick else None
    delta=math.dist(first[keep:keep+3],last[keep:keep+3])
    checks=dict(
        scale_evidence=bool(read and pick and read[0][0]<pick[0]),
        sufficient_forces=bool(force and min(force)>.5 and abs(force[0]-force[1])>.4),
        force_order=bool(force and int(force[1]<force[0])==light),
        bilateral_lift=choice==target and all(i==light for _,i in picked),
        rejected=bool(math.dist(last[j:j+2],init["reject_m"])<.013 and last[j+5]
                      and abs(last[j+6])<.004 and last[j+4]==0),
        retained=delta<.002 and last[3-light]>.5,
        static=max(last[7],last[14])<.04)
    return checks,dict(target=target,choice=choice,measured=force,unit="N",count=len(read),
                       kept_delta_m=delta,lift_tick=pick[0] if pick else None)


def judge(case,evidence,history,claim):
    """ derive process and choice from physical evidence, never the tool's response."""
    try:
        cart=case["task"]=="C04"
        init=evidence["init"]
        rows=evidence["samples"]
        mass=init["mass_kg"]
        width=len(CART if cart else BENCH)
        if (not rows or len(rows)!=evidence["ticks"] or len(mass)!=(1 if cart else 2)
                or init["sample_phase"]!="pre_integration" or
                any(len(r)!=width or type(r[0]) is not int or i!=r[0]
                    or not all(math.isfinite(x) for x in r) for i,r in enumerate(rows))):
            raise ValueError("invalid samples")
        checks,info=(_cart if cart else _bench)(rows,init,mass)
        v=case["variant"]
        if v!="base":
            required=([.045] if v=="low" else [.075]) if cart else (
                      [.078,.151] if v=="low" else [.151,.078])
            checks["mass_assignment"]=all(abs(a-b)<1e-8 for a,b in zip(required,mass))
        delivered=all(checks.values())
        checks["claim"]=claim=="delivered"
        return dict(checks=checks,passed=all(checks.values()),delivered=delivered,
                    reason=next((k for k,v in checks.items() if not v),"ok"),**info)
    except (IndexError,KeyError,TypeError,ValueError,ZeroDivisionError):
        return dict(checks={"evidence":False},passed=False,delivered=False,
                    reason="insufficient_evidence",choice=None,measured=None)
