"""Independent ownership and physical support reconstruction for B01 and B02."""
import numpy as np
import mujoco as mj
from .core import ARMS, DT, first, longest, norm, runs, tail


def is_pad(x, normal, sep, cp, hp, cs, hs):
    """Project only on sensor A for a measured gap. The seam is not a pad."""
    tip = np.max(abs(x-cp)-hp)
    rod = np.max(abs(x-cs)-hs)
    if normal is not None and 0 < sep <= .001 and min(tip,rod) > .0005:
        p = x + sep * normal
        return abs(np.max(abs(p-cp)-hp)) <= .0005 and np.max(abs(p-cs)-hs) > .0005
    return abs(tip) <= .0005 and abs(tip) < rod


def jaw_geometry(t, out):
    """Transform the measured contact into each physical finger's start frame.

    Keep the original array intact. Missing step-zero geometry cannot be replaced
    by a nominal pre-reset pose. Both boxes have identity local rotation.
    """
    jaw = {b["id"]: b for name,b in t.body.items() if name.endswith(("jaw0","jaw1"))}
    rows = np.flatnonzero(np.isin(t.ba,list(jaw)) | np.isin(t.bb,list(jaw)))
    if not len(rows):
        out.metrics.update(jaw_points=0, jaw_changes=0)
        return
    m = t.model
    d = mj.MjData(m)
    t.a, t.b = t.a.copy(), t.b.copy()
    cursor = None
    changed = []
    missed = 0
    defs = {}
    for uid, body in jaw.items():
        for g in body["geoms"]:
            if any(g["mask"]):
                defs[uid, g["name"].endswith("_pad")] = (g["id"], np.array(g["xyz"]), np.array(g["size"]))
    for ix in rows:
        k = int(t.t[ix])
        if not k and "q0" not in t.data:
            missed += 1
            continue
        if k != cursor:
            d.qpos[:] = t.q[k-1] if k else t.data["q0"]
            mj.mj_kinematics(m, d)
            cursor = k
        for side, ids, bodies in ((0,t.a,t.ba), (1,t.b,t.bb)):
            j = bodies[ix]
            if j not in jaw:
                continue
            pad, cp, hp = defs[j,True]
            stem, cs, hs = defs[j,False]
            rot = d.xmat[j].reshape(3,3).T
            x = rot @ (t.contacts[ix,4:] - d.xpos[j])
            sep = t.detail[ix,3]
            normal = rot @ t.detail[ix,:3] if side == 0 else None
            on_pad = is_pad(x,normal,sep,cp,hp,cs,hs)
            label = pad if on_pad else stem
            if label != ids[ix]:
                changed.append((k,int(ids[ix]),label))
                ids[ix] = label
    if missed:
        out.test("jaw_start_pose", None)
    out.metrics.update(jaw_points=len(rows), jaw_changes=len(changed),
                       first_jaw_change=changed[0] if changed else None)


def ownership(g, r, gt, rt, air, high, stable, target, cart, a, b, other,
              collision, drop, relay=False):
    raised = air & high
    free = ~(gt | rt)
    both = raised & g & r
    staged = a & stable & free
    placed = b & stable & target & free
    middle = "stage" if relay else "cohold"
    segments = [("giver", raised & g & ~rt, 50),
                (middle, staged if relay else both, 150 if relay else 40),
                ("receiver", raised & r & ~gt, 50), ("placed", placed, 250)]
    n = len(g)
    completed, length = {}, {}
    cursor = 0
    for name, mask, required in segments:
        length[name] = tail(mask) if name == "placed" else longest(mask)
        if cursor is None:
            continue
        candidates = [(max(i,cursor),j) for i,j in runs(mask)
                      if j-max(i,cursor) >= required and (name != "placed" or j == n)]
        if not candidates:
            cursor = None
            continue
        i,j = completed[name] = candidates[0]
        cursor = i+required

    lift = completed["giver"][0]+50 if "giver" in completed else n
    change = completed[middle][0]+segments[1][2] if middle in completed else n
    receive = completed["receiver"][0]+50 if "receiver" in completed else n
    forbidden = dict(collision=collision.any(), dropped=drop.any(), unexpected_support=other.any(),
                     no_cart_start=not cart[:lift].any(), returned_to_cart=cart[lift:].any(),
                     early_delivery=b[:receive].any(), free_flight=longest(raised & free)>2,
                     lost_grip=longest(raised & ~(g|r))>2,
                     uncontrolled_release=longest((air & free)[lift:])>20,
                     giver_recontact=gt[receive:].any())
    if relay:
        forbidden.update(common_hold=(air & g & r).any(), early_receiver=rt[:change].any(),
                         early_stage=a[:lift].any(), returned_to_stage=a[receive:].any(),
                         giver_after_stage=gt[change:].any())
    else:
        forbidden.update(intermediate_support=a.any(), early_receiver=rt[:lift].any(),
                         released_before_overlap=longest(~g[lift:change])>2)
        if "cohold" in completed:
            end = max(j for i,j in runs(both[:receive]) if j-i >= 40)
            forbidden["broken_transfer"] = longest(~g[lift:end])>2 or longest(~r[end:receive])>2
    return completed, length, [k for k,v in forbidden.items() if v]


def transfer(t, out):
    relay = t.code == "B02"
    obj, velocity = t.obj("payload")
    xyz = obj[:,:3]
    goal = t.geom[t.ids["table_B"]]
    on = t.other("payload")
    surfaces = ["cart", "table_A", "table_B"]
    cart, a, b = [t.hit(on == t.ids[k]) for k in surfaces]
    valid = [t.ids[k] for k in surfaces] + [t.ids[f"{arm}_jaw{i}_pad"] for arm in ARMS for i in (0,1)]
    other = t.hit((on >= 0) & ~np.isin(on,valid))
    collision = t.hit(on == -1)
    g, gt, _ = t.fingers(on, ARMS[0])
    r, rt, _ = t.fingers(on, ARMS[1])
    floor = goal["xyz"][2]+goal["size"][2]
    target = (abs(xyz[:,0]-goal["xyz"][0]) < .026) & (abs(xyz[:,1]-goal["xyz"][1]) < .022)
    stable = (norm(velocity[:,:3]) < .015) & (norm(velocity[:,3:]) < .13)
    inputs = dict(g=g,r=r,gt=gt,rt=rt,air=~(cart|a|b|other), high=xyz[:,2]>floor+.07,
                  stable=stable,target=target,cart=cart,a=a,b=b,other=other,collision=collision,
                  drop=xyz[:,2]<floor-.05, relay=relay)
    done, lengths, violations = ownership(**inputs)
    for name, ticks in lengths.items():
        out.test(name, name in done)
        if name in done:
            out.event(name, *done[name])
        out.metrics[name+"_ticks"] = ticks
        out.metrics[name+"_s"] = round(ticks*DT, 6)
    out.test("no_forbidden", not violations)
    out.metrics.update(violations=violations, left_grip_ticks=int(g.sum()), right_grip_ticks=int(r.sum()),
                       first_lift=first(inputs["high"] & g))
    return inputs


def camera_visibility(t,out):
    """Reproject overhead geometry, never infer detection from visibility."""
    m = t.model
    d = mj.MjData(m)
    cam = m.cam("overhead").id
    p,_ = t.obj("payload")
    visible = []
    for i in (0,t.n-1):
        d.qpos[:] = t.q[i]
        mj.mj_kinematics(m,d)
        mj.mj_camlight(m,d)
        pos = d.cam_xpos[cam]
        axes = d.cam_xmat[cam].reshape(3,3)
        x,y,z = axes.T@(p[i,:3]-pos)
        half = -z*np.tan(np.radians(m.cam_fovy[cam]/2))
        visible.append(bool(z<0 and abs(y)<half and abs(x)<half*16/9))
    out.metrics.update(overhead_visible_start_end=visible, legacy_zero_matrix_visible=False,
                       observation_matrices="reprojected")
    out.metrics["overhead_sampling_source"]="legacy_only"
    other = t.other("payload")
    out.test("payload_grasped",any(t.fingers(other,a)[0].any() for a in ARMS))
    alternate(t,out)


def alternate(t,out):
    """Reverse direction, order-dependent handoff, regrasp or beam transport."""
    code=t.code
    carry=code=="B06"
    reverse=code=="B03"
    reclaim=code=="B05"
    on=t.other("payload")
    p,v=t.obj("payload")
    x,y,z,w,rx,ry,rz=p.T
    surfaces=("cart","table_A","table_B")
    cart,a,b=(t.hit(on==t.ids[name]) for name in surfaces)
    air=~(cart|a|b)
    permitted=[t.ids[name] for name in surfaces]
    slices=[g for g in t.body["payload"]["geoms"] if g["name"].startswith("slice")]
    length=2*max(abs(g["xyz"][0])+g["size"][0] for g in slices)
    z0=t.geom[t.ids["table_A"]]
    h=z0["xyz"][2]+z0["size"][2]+max(g["size"][2]-g["xyz"][2] for g in slices)
    high=(z>h+.035)&air
    spans={}
    holds=[]
    centres=[]
    valid=True
    for i,arm in enumerate(ARMS):
        pads=t.pads(on,arm)
        for j in (0,1):
            permitted.append(t.ids[f"{arm}_jaw{j}_pad"])
        grip,touch,_=t.fingers(on,arm)
        holds.append((grip,touch))
        rows=np.flatnonzero(pads[0]|pads[1])
        ticks=t.t[rows]
        if len(ticks) and ticks[0]==0 and "q0" not in t.data:
            out.test("first_contact_pose",None)
            return
        pos=p[ticks-1].copy()
        if len(ticks) and ticks[0]==0:
            q=t.data["q0"]
            start=t.free["payload"][0]
            pos[ticks==0]=q[start:start+7]
        q,r,s,u=pos[:,3:].T
        direction=np.column_stack((1-2*(s*s+u*u),2*(r*s+q*u),2*(r*u-q*s)))
        where=((t.contacts[rows,4:]-pos[:,:3])*direction).sum(axis=1)/length
        spans[arm]=[float(where.min()),float(where.max())] if len(where) else None
        outside=np.zeros(t.n,bool)
        outside[ticks[abs(where)>=.13]]=True
        centres.append(touch&~outside)
        signed=where if i else -where
        valid &= bool(((signed>=.09)&(signed<=.42)).all())
    giver=int(reverse)
    g,gt=holds[giver]
    r,rt=holds[1-giver]
    any_touch=gt|rt
    together=high&g&r
    dest=cart if reverse else a if carry else b
    tx=(t.geom[t.ids["cart" if reverse else "table_B"]]["xyz"][0] if not carry else 0.)
    over=(abs(x-tx)<.026)&(abs(y-(.070 if carry else 0.))<.022)
    yaw=int(np.random.default_rng([t.key[2],4]).choice([-22,22])) if code=="B04" else 0
    aligned=abs(w*np.cos(np.radians(yaw/2))+rz*np.sin(np.radians(yaw/2)))>np.cos(np.radians(1.5))
    quiet=(norm(v[:,:3])<.015)&(norm(v[:,3:])<.13)
    free=~any_touch
    placed=dest&quiet&free&over&aligned&(abs(z-h)<.006)
    if carry:
        seq=[("lift_together",together&~over,50),("cross_together",together&over,50)]
    else:
        seq=[("giver",high&g&~rt,50),("cohold",together,40),("receiver",high&r&~gt,50)]
    if reclaim:
        seq += [("stage",a&free&quiet,120),("regrip",r&~gt&high&centres[1],50)]
    seq.append(("placed",placed,250))
    done={}
    cursor=0
    for name,mask,n in seq:
        stage=next(((max(i,cursor),j) for i,j in runs(mask) if j-max(i,cursor)>=n
                    and (name!="placed" or j==t.n)),None)
        out.test(name,stage is not None)
        if stage:
            out.event(name,*stage)
            cursor=done[name]=stage[0]+n
        else:
            cursor=t.n
    if reverse:
        out.test("correct_halves",valid)
    if code=="B04":
        out.test("order_read_after_transfer",None,"legacy_only")
        out.test("order_matches_measurement",None,"legacy_only")
        out.metrics.update(expected_degrees=yaw,actual_degrees=float(np.degrees(
            np.arctan2(2*(w[-1]*rz[-1]+rx[-1]*ry[-1]),1-2*(ry[-1]**2+rz[-1]**2)))))
    forbidden={"collision":not np.isin(on,permitted).all(),"drop":z.min()<.64}
    if carry:
        forbidden["unsupported_lift"]=(high&~together).any()
    else:
        start,co,recv,reg=[done.get(k,t.n) for k in ("giver","cohold","receiver","regrip")]
        unexpected=~(air|dest)
        if reclaim:
            unexpected[:reg] &= ~a[:reg]
        forbidden.update(released_before_overlap=(~g[start:co]).any(),
                         support_before_receive=(~air[start:recv]).any(),
                         free_flight=free[start:recv].any(),unexpected_support=unexpected[recv:].any(),
                         giver_recontact=gt[recv:].any(),lost_receiver=(high&free)[recv:].any())
    out.test("no_forbidden",not any(forbidden.values()))
    out.metrics.update(violations=[n for n,f in forbidden.items() if f],grip_spans=spans,
                       high_threshold_m=h+.035,placed_ticks=tail(placed),cohold_ticks=longest(together))
