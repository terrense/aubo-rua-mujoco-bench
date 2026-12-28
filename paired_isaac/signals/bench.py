"""Dual-key timing and bench load signals, with no policy input."""
import numpy as np
from .core import ARMS, first, longest, norm, runs, need
from benchmark.stage3.bench import layout, transform, OUT


def hold(left, right, minimum, max_skew=None):
    """Use the two rises belonging to the same contiguous overlap."""
    left, right = np.asarray(left,bool), np.asarray(right,bool)
    spans = runs(left & right)
    def starts(x):
        return np.maximum.accumulate(np.where(x & ~np.r_[False,x[:-1]], np.arange(len(x)), -1))
    a,b = starts(left), starts(right)
    attempts = [(i,j,int(abs(a[i]-b[i]))) for i,j in spans]
    valid = [r for r in attempts if r[1]-r[0] >= minimum and (max_skew is None or r[2]<=max_skew)]
    return dict(total=int((left&right).sum()), longest=longest(left&right),
                attempts=attempts, accepted=valid[0] if valid else None)


def buttons(t, out):
    a04, h04 = t.code == "A04", t.code == "H04"
    prefix = "switch" if a04 or h04 else "shoe"
    q = t.q[:,16:18]
    touched = []
    for i in (0,1):
        g = t.ids[prefix+str(i)]
        hand = ARMS[0 if h04 else i]
        pad = [t.ids[f"{hand}_jaw{j}_pad"] for j in (0,1)]
        rows = ((t.a==g)&np.isin(t.b,pad)) | ((t.b==g)&np.isin(t.a,pad))
        touched.append(t.hit(rows))
    out.test("pad_contact", all(x.any() for x in touched), "measured")
    out.test("spring_return", np.max(abs(q[-1])) < .002 and not any(x[-1] for x in touched),
             "measured")
    out.metrics.update(residual_m=q[-1].tolist(), peak_m=q.max(axis=0).tolist())
    cfg = layout(t.code,t.key[2])
    if h04:
        peak = q.max(axis=0)
        out.test("stroke_difference", min(peak)>.0009 and abs(peak[0]-peak[1])>.001, "measured")
        out.test("shorter_is_harder", int(np.argmin(peak)) == cfg["side"])
        # The observer can infer the harder key. The agent's own answer requires
        # a separate, timestamped response, absent from historical tapes.
        out.metrics["observed_harder"] = int(np.argmin(peak))
        peak_ticks=q.argmax(axis=0)
        out.metrics.update(peak_ticks=peak_ticks.tolist(),touch_ticks=[first(x) for x in touched])
        out.test("separate_strokes",not np.any(touched[0]&touched[1])
                 and all(x[k] for x,k in zip(touched,peak_ticks)))
        if "hard_side" in t.data or "hard_tick" in t.data:
            side=t.data["hard_side"]
            tick=t.data["hard_tick"]
            need(side.shape==tick.shape==(1,) and side.dtype.kind==tick.dtype.kind=="i",
                 "bad switch response shape")
            k,answer=int(tick[0]),int(side[0])
            need((k==-1 and answer==-1) or (0<=k<t.n and answer in (0,1)),"bad switch response")
            out.metrics.update(hard_tick=k,hard_side=answer)
            out.test("report_after_probe",k>=int(peak_ticks.max()),"measured")
            out.test("agent_report",answer==cfg["side"]==int(np.argmin(peak)),"measured")
        else:
            out.test("agent_report", None, "legacy_only" if t.legacy else "missing")
        return
    if a04:
        levels = q>.010
    else:
        span = float(cfg["span"])
        out.metrics["target_m"] = span
        levels = abs(q-span)<.005
    length = 175 if a04 else 170
    legacy = hold(*levels.T, length, 20 if a04 else None)
    both = hold(*(levels & np.column_stack(touched)).T, length, 20 if a04 else None)
    out.metrics.update(hold=both, cumulative_displacement_ticks=legacy["total"])
    out.test("continuous_hold",both["longest"]>=length)
    if a04:
        out.test("synchronised_attempt",both["accepted"] is not None)
    if both["accepted"]:
        out.event("continuous_hold",*both["accepted"][:2])


def scales(t, out):
    names = ["load0","load1"]
    pair = [t.obj(name) for name in names]
    others = [t.other(name) for name in names]
    signals = [t.fingers(other,ARMS[0]) for other in others]
    force = np.column_stack([t.force(other==t.ids[f"scale{i}"],vertical=True)
                             for i,other in enumerate(others)])
    touched = signals[0][1] | signals[1][1]
    before = first(touched)
    before = t.n if before is None else before
    # The historical record has no sample gate. Estimate loads from the final
    # 100 supported samples before the first contact, excluding any grasp.
    mask = (force>0).all(axis=1) & ~touched & (np.arange(t.n)<before)
    if "scale_sample" in t.data:
        mask &= t.data["scale_sample"].astype(bool)
    windows = [(a,b) for a,b in runs(mask) if b-a >= 100]
    if not windows:
        out.test("scale_window", None if not before else False)
        return
    out.test("scale_window",True)
    j = windows[-1][1]
    f = force[j-100:j].mean(axis=0)
    out.event("dual_weigh",j-100,j)
    light = int(np.argmin(f))
    keep = 1-light
    truth = [t.masses[name] for name in names]
    out.test("weight_difference", min(f)>.5 and abs(f[0]-f[1])>.4, "measured")
    out.test("weight_order", truth[light] < truth[keep])
    p = pair[light][0]
    remain = pair[keep][0]
    grip = signals[light][0]
    height = p[:,2]-p[j-1,2]
    out.test("two_pad_lift", (grip & (height>.078)).any())
    out.test("objects_quiet", all(norm(v[-1]) < .04 for _,v in pair), "measured")
    target = np.array(OUT)+transform(t.key[1],t.key[2])[:2]
    on_bench = t.hit(others[light] == t.ids["bench"])
    # Both workpieces start on a platform 24 mm above the bench. Remove the
    # platform height from the measured settled height to cover box and mesh.
    top = t.geom[t.ids["scale"+str(light)]]
    bench = t.geom[t.ids["bench"]]
    h = top["xyz"][2]+top["size"][2]-bench["xyz"][2]-bench["size"][2]
    out.test("light_removed", norm(p[-1,:2]-target)<.013 and on_bench[-1]
             and abs(p[-1,2]-p[j-1,2]+h)<.004 and not touched[-1])
    delta = norm(remain[-1,:3]-remain[j-1,:3])
    out.test("heavy_retained", delta<.002 and force[-1,keep]>.5 and not signals[keep][0].any())
    out.metrics.update(force_N=f.tolist(), observed_light=names[light], mass_kg=truth,
                       retained_shift_m=float(delta), peak_lift_m=float(height.max()))


def bottom(t,name):
    """Signed gap to the bench computed from the transformed collision boxes."""
    import mujoco as mj
    pos=t.obj(name)[0][-1]
    rot=np.empty(9)
    mj.mju_quat2Mat(rot,pos[3:])
    floor=t.geom[t.ids["bench"]]
    boxes=[g for g in t.body[name]["geoms"] if any(g["mask"])]
    need(all(g["kind"]=="box" and g["quat"]==[1.,0.,0.,0.] for g in boxes),
         "unsupported bench proxy")
    return min(pos[2]+rot[6:]@g["xyz"]-abs(rot[6:])@g["size"] for g in boxes) - (
        floor["xyz"][2]+floor["size"][2])


def workpieces(t,out):
    from benchmark.stage3.bench import Z,H,ALT
    code,i,seed=t.key
    shift=transform(i,seed)
    hand=ARMS[0]
    def pressed(name):
        g=t.ids[name]
        pads=[t.ids[f"{hand}_jaw{j}_pad"] for j in (0,1)]
        return t.hit(((t.a==g)&np.isin(t.b,pads)) | ((t.b==g)&np.isin(t.a,pads)))
    if code=="H05":
        keys=[f"pin{i}" for i in range(3)]
        start=np.array([t.body[name]["xyz"][2] for name in keys])
        end=start-t.q[-1,16:19]
        touched=np.array([pressed(k).any() for k in keys])
        high=start>Z+.06
        out.test("only_raised_pins",high.sum()==2 and np.array_equal(touched,high))
        out.test("level",np.max(abs(end-Z-.054))<.004,"measured")
        out.metrics.update(start_z_m=start.tolist(),end_z_m=end.tolist())
        return

    items=list(t.free)
    out.test("objects_quiet",all(norm(t.obj(k)[1][-1])<.04 for k in items),"measured")
    p,held,touch,support={},{},{},{}
    for name in items:
        xyz=t.obj(name)[0]
        p[name]=xyz[:,:3]-shift
        other=t.other(name)
        held[name],touch[name],_=t.fingers(other,hand)
        support[name]=t.hit(other==t.ids["bench"])
    if code=="A02":
        x,y,z=p["part"].T
        hit=touch["part"]
        left=first(hit & (abs(x+.218)<.002))
        top=first(hit & (abs(y-.116)<.002))
        out.test("pushed",hit.any(),"measured")
        out.test("no_lift",z.max()-Z-H<.003,"measured")
        out.test("sequential_datums",left is not None and top is not None and left<top
                 and abs(x[-1]+.218)<.002 and abs(y[-1]-.116)<.002)
        out.metrics.update(x_contact_tick=left,y_contact_tick=top,peak_lift_m=float(z.max()-Z-H))
        return
    targets={"A01":{"part":OUT},"A03":{"top":ALT,"bottom":OUT},
             "A05":{"part":(-.149,-.02)},"A06":{"part":(-.389,-.216)}}.get(code,{})
    if code=="H01":
        nominal=2*t.geom[t.ids["part"]]["size"][1]
        high=held["part"]&(p["part"][:,2]>p["part"][0,2]+.078)
        width=t.q[:,6]+t.q[:,7]-2*t.geom[t.ids[hand+"_jaw0_pad"]]["size"][1]
        measured=float(np.median(width[high])) if high.any() else None
        out.test("jaw_width",measured is not None and abs(measured-nominal)<.003
                 and (measured>.052)==(nominal>.052))
        out.metrics.update(gripped_width_m=measured,nominal_width_m=nominal)
        targets["part"]=ALT if nominal>.052 else OUT
    if code=="H03":
        tag=t.geom[t.ids["tag"]]
        red=tag["rgba"][0]>.5
        w,x,y,z=t.obj("part")[0][:,3:].T
        axis=np.column_stack([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)])
        need(tag["xyz"][1:]==[0.,0.],"off-axis marker")
        dist=norm(p["part"]+tag["xyz"][0]*axis-[-.357,-.1336,.824])
        ok=(dist<.012)&(-axis[:,1]>.997)&held["part"]
        out.test("scan_pose",ok.any())
        out.test("marker_colour",red==bool(layout(code,seed)["side"]))
        out.metrics.update(best_tag_distance_m=float(dist.min()),aligned_ticks=longest(ok))
        targets["part"]=ALT if red else OUT
    for name,goal in targets.items():
        xyz=p[name]
        high=held[name]&(xyz[:,2]>xyz[0,2]+.078)&~support[name]
        out.test(name+"_lift",high.any())
        out.metrics[name+"_lift_ticks"]=longest(high)
        gap=bottom(t,name)
        out.metrics[name+"_gap_m"]=float(gap)
        out.test(name+"_delivered",norm(xyz[-1,:2]-goal)<.013 and abs(gap)<.004 and
                 support[name][-1] and not touch[name][-1])
    if code=="A01":
        neighbours=["neighbor-1","neighbor1"]
        shift_max=max(float(norm(p[k]-p[k][0]).max()) for k in neighbours)
        out.test("undisturbed",shift_max<.002 and not any(touch[k].any() for k in neighbours))
        out.metrics["neighbour_max_m"]=shift_max
    elif code=="A03":
        k=first(touch["bottom"])
        lifted=first(held["top"])
        out.test("staged_first",k is not None and lifted is not None and lifted<k
                 and not touch["top"][k-1] and support["top"][k-1]
                 and norm(p["top"][k-1,:2]-ALT)<.012)
        out.test("base_not_dragged",k is not None and k>0 and
                 norm(p["bottom"][:k]-p["bottom"][0]).max()<.002)
    elif code=="A05":
        w,x,y,z=t.obj("part")[0][-1,3:]
        angle=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        out.test("quarter_turn",abs(angle-np.pi/2)<.045)
        out.metrics["angle_rad"]=float(angle)
    elif code=="A06":
        k=first(touch["part"])
        out.test("cover_opened",k is not None and k>0 and pressed("tab")[:k].any()
                 and t.q[k-1,-1]>.161)
