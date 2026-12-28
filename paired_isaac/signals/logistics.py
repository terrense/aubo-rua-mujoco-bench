"""Physical reconstruction for the freight dock and the conveyor."""
import math
import mujoco as mj
import numpy as np
from .core import ARMS, first, longest, runs, tail, norm
from benchmark.stage3.logistics import item_for, park, rack_l, second
from benchmark.shopfloor.geometry import asset
from benchmark.mobile.navigation import START, HALF_EXTENTS, WALLS, DOOR, KEEP_OUT_X, CABINET, PEDESTAL


def scale_window(loaded, sampled=None):
    """Intersect a real sample gate with its own uninterrupted settled interval."""
    eligible = np.zeros(len(loaded), dtype=bool)
    for a,b in runs(loaded):
        if b-a>=120:
            eligible[a+120:b]=True
            if sampled is None:
                break  # old inferred sampling has only the historical first-window anchor
    if sampled is not None:
        eligible &= sampled.astype(bool)
    return next(((i,min(j,i+150)) for i,j in runs(eligible) if j-i>=100),None)


def switch_edges(depth, contact):
    """A press becomes effective only on a physically contacted 4 mm stroke."""
    armed = True
    result = []
    for k in range(len(depth)):
        if not contact[k] and depth[k]<.001:
            armed = True
        elif armed and contact[k] and depth[k]>=.004:
            result.append(k)
            armed = False
    return result


def ray(m, data, q, scan=False):
    """Query the original optical geometry at this post-step pose, with no integration."""
    data.qpos[:] = q
    mj.mj_fwdPosition(m,data)
    obj = np.full(1,-1,np.int32)
    if scan:
        origin = np.array([-.116,0.,.765])
        direction = np.array([0.,0.,-1.])
        mask = np.array([1,1,0,1,1,1],dtype=np.uint8)
    else:
        i = m.cam("global_cam").id
        origin = data.cam_xpos[i]
        direction = np.array([.424,0.,.703])-origin
        matrix = data.cam_xmat[i].reshape(3,3)
        depth = -matrix[:,2] @ direction
        if depth <= 0 or abs(matrix[:,0] @ direction) > depth*math.tan(math.radians(26)):
            return -1
        direction /= norm(direction)
        mask = None
    mj.mj_ray(m,data,origin,direction,mask,1,-1,obj)
    return int(obj[0])


def clearances(agv):
    x,y = agv[:,:2].T
    left, _, bottom, top = WALLS
    door_y, width, _ = DOOR
    margins = [y-bottom, top-y, KEEP_OUT_X-x,
               np.hypot(x-left,np.maximum(0.,width/2-abs(y-door_y)))]
    for a,b,h,k,_ in (CABINET,PEDESTAL):
        margins.append(np.hypot(np.maximum(abs(x-a)-h,0),np.maximum(abs(y-b)-k,0)))
    return np.minimum.reduce(margins)-math.hypot(*HALF_EXTENTS)


def scan_counts(hits):
    return dict(total=int(np.count_nonzero(hits)), longest=longest(hits))


def line(t, out):
    code, layout, seed = t.key
    delivery = code in ("D01","D02","D03","D04")
    source = 3 if code=="D05" else 2 if code in ("C02","D03","D04","D06") else 1
    rack = rack_l(code,layout)
    goal = park(code,layout)
    p,v = t.obj("payload")
    x,y,z,w,r,s,k = p.T
    velocity = t.v[:,19]
    tray_x = t.q[:,19]+rack.TRAY
    q = t.q
    ticks = np.arange(t.n)
    agv = q[:,16:19]+START
    roll = t.other("payload")
    grips, touches = [], []
    for arm in ARMS:
        grip, touch, _ = t.fingers(roll,arm)
        grips.append(grip)
        touches.append(touch)
    touch = touches[0] | touches[1]
    valid = np.zeros(len(roll),bool)
    support = np.zeros(t.n,np.int8)
    for i,name in enumerate(("cart","tray","table_B"),1):
        ids = roll == t.ids[name]
        valid |= ids
        support[t.hit(ids)] = i
    for hand in ARMS:
        for pad in t.pads(roll,hand):
            valid |= pad
    unexpected = (roll>=0)&~valid
    edges = []
    strokes = []
    for i in range(4):
        if "cap"+str(i) not in t.ids:
            continue
        button = t.ids["cap"+str(i)]
        pads = [t.ids[f"{ARMS[i%2]}_jaw{j}_pad"] for j in range(2)]
        rows = ((t.a==button)&np.isin(t.b,pads)) | ((t.b==button)&np.isin(t.a,pads))
        valid |= rows
        hit = t.hit(rows)
        depth = q[:,20+i]
        edges.extend((a,i) for a in switch_edges(depth,hit))
        for a,b in runs(hit):
            strokes.append([i,a,b,float(max(depth[a:b]))])
    edges.sort()
    enabled = np.zeros(t.n,np.int8)
    legal = True
    for a,i in edges:
        prior = enabled[a-1] if a else 0
        legal &= bool(prior==(0,1,-1,0)[i])
        enabled[a:] = (1,0,0,-1)[i]
        out.event("button_"+str(i),a,a+1,"measured")
    recorded = t.data.get("belt_drive")
    if recorded is not None:
        out.test("drive_edges",np.array_equal(recorded,enabled),"measured")
        enabled = recorded
    drive = enabled!=0
    moving = abs(velocity)>=.004
    high = (z>.8)&(support==0)
    lifts = []
    for i,held in enumerate(grips):
        for a,b in runs(held):
            peak = first(high[a:b])
            if peak is not None:
                before = np.flatnonzero(support[:a+1])
                spans = runs(high[a:b])
                u,vv = max(spans,key=lambda pair: pair[1]-pair[0])
                lifts.append((a,i,int(support[before[-1]]) if len(before) else 0,vv-u))
                out.event("lift_"+ARMS[i],a+u,a+vv)
    lifts.sort()
    free = ~touch & (support>0)
    quiet = (norm(v[:,:3])<.015)&(norm(v[:,3:])<.13)
    upright = 1-2*(r*r+s*s)
    yaw = np.degrees(np.arctan2(2*(w*k+r*s),1-2*(s*s+k*k)))
    aligned = abs(w)>math.cos(math.radians(1.5))
    loaded = (support==2)&~touch&quiet&aligned&(abs(x-tray_x)<.020)&(abs(y)<.021)
    stopped = (norm(t.v[:,16:19])<.005)
    settled = tail(quiet & free & (support==support[-1]))
    margin = clearances(agv)
    contact_valid = valid.all() and not unexpected.any() and not (touch & drive).any()
    out.test("initial_support",support[0]==source,"measured")
    out.test("no_interference",contact_valid and legal and min(margin)>=0 and min(z)>=rack.CARTZ-.045)
    out.test("stationary_end",stopped[-1] and not drive[-1] and not moving[-1])
    out.test("stable_release",settled>=250 and upright[-1]>.995)
    out.metrics.update(loaded_ticks=longest(loaded), stable_ticks=settled,
                       final_tray_x_m=float(tray_x[-1]), final_belt_m_s=float(velocity[-1]),
                       final_xyz_m=p[-1,:3].tolist(), final_angle_deg=float(
                           np.degrees(2*np.arccos(np.clip(abs(w[-1]),0,1)))),
                       lift_sequence=lifts, strokes=strokes, key_edges=edges,
                       drive_source="recorded" if recorded is not None else "button_reconstruction",
                       minimum_clearance_m=float(margin.min()))
    if code not in ("D03","D04","D06"):
        # First grip must be preceded by verified docking, with the original
        # support still present. Check actual motion, not the AGV setpoint.
        dx,dy,angle = (agv-goal).T
        a,b = HALF_EXTENTS
        co,si = abs(np.cos(angle)),abs(np.sin(angle))
        inside = (abs(dx)+a*co+b*si<=.291)&(abs(dy)+a*si+b*co<=.258)
        dock = first((norm(agv[:,:2]-goal[:2])<.012)&inside&stopped&(support==source))
        picked = first(touch)
        out.test("agv_arrival",norm(agv[0,:2]-START[:2])<.012 and dock is not None
                 and picked is not None and dock<picked and np.ptp(agv[:,0])>1.)
        if dock is not None:
            out.event("agv_docked",dock,dock+1)
    if code in ("C04","C01","C02","C03","C05","C06"):
        target = START if code in ("C02","C05") else goal
        out.test("agv_end_no_drive",not edges and not drive.any() and norm(agv[-1,:2]-target[:2])<.012)
        framed = support[-1]==1 and norm(p[-1,:2]-agv[-1,:2])<.024
        stored = tail(loaded)>=250 and norm(p[-1,:2]-[rack.TRAY,0])<.021
        expected = [(0,1)]
        if code=="C04":
            out.metrics["mass_g"]=t.masses["payload"]*1000
            run=scale_window(loaded,t.data.get("scale_sample"))
            if run is None:
                out.test("weigh_after_settle",False)
                return
            i,j = run
            j = min(j,i+150)
            load = t.force(roll==t.ids["tray"],vertical=True)
            grams = float(load[i:j].mean()*1000/9.81)
            truth = t.masses["payload"]*1000
            out.event("weigh",i,j)
            out.metrics.update(scale_g=grams, mass_g=truth, weigh_samples=j-i,
                               scale_gate="recorded" if "scale_sample" in t.data else "derived")
            out.test("weigh_after_settle",True)
            out.test("weight_accuracy",abs(grams-truth)<2)
            out.test("weight_routing",(grams>60)==(truth>60) and (stored if grams>60 else framed))
            if grams<=60:
                expected.append((0,2))
        elif code=="C01":
            out.test("directed_storage",stored and abs(yaw[-1])<3)
        elif code=="C02":
            expected=[(0,2)]
            out.test("cart_loaded_before_departure",framed and bool(lifts) and
                     np.any((ticks>lifts[0][0]) & (support==1) & (t.v[:,16]<-.045)))
        elif code=="C03":
            out.test("centred_return",framed and abs(yaw[-1]-90)<3
                     and max(norm(p[:,:2]-agv[:,:2]))<.07 and not (support==2).any())
        elif code=="C05":
            expected.append((0,2))
            out.test("empty_return",len(lifts)==2 and longest(loaded)>=120 and
                     np.any((ticks>lifts[0][0])&(ticks<lifts[1][0])&(support==2)&(t.v[:,16]<-.045)))
            out.test("yard",support[-1]==3 and norm(p[-1,:2]-[-.868,-.695])<.018 and abs(z[-1]-.478)<.06)
        else:
            at_second = first(stopped & (norm(agv[:,:2]-second(layout)[:2])<.012) & (support==0))
            out.test("suspended",at_second is not None and framed and bool(lifts) and
                     ((abs(t.v[:,16])>.045)&grips[0]&(z>.73)&(support==0)).sum()>=500)
    else:
        expected = dict(D01=[(0,1)],D02=[(0,1),(1,2)],D03=[],D04=[(1,2)],
                        D05=[(1,3),(0,2)],D06=[])[code]
        _conveyor(t,out,enabled,loaded,edges,tray_x,moving,p,touch,support,quiet,aligned,yaw,delivery)
    out.test("grip_sequence",[(i,src) for _,i,src,_ in lifts]==expected
             and (bool(expected) or not touch.any()))
    if expected:
        out.test("dual_pad_lift",bool(lifts) and all(dt>=50 for _,_,_,dt in lifts))


def _conveyor(t,out,enabled,loaded,edges,x,moving,p,touch,support,quiet,aligned,yaw,delivery):
    code = t.code
    required = {"D02":[0,1,3,2],"D03":[0,1,0,1],"D05":[3,2]}.get(code,[0,1])
    sequence = [i for _,i in edges]
    out.test("effective_strokes",sequence==required,"measured")
    start = edges[0][0] if edges else t.n
    out.test("loaded_before_start",longest(loaded[:start])>=120)
    out.test("actual_motion",np.ptp(x)>.05 and moving.any(),"measured")
    ticks = np.arange(t.n)
    if "belt_drive" not in t.data:
        out.test("explicit_drive_latch",None,"legacy_only")
    if delivery:
        # Use actual current pose for rays. A counterfactual visible pixel in
        # an old recording is not a measurement that the controller received.
        extent = asset(item_for(code,t.key[2]))["extents"][0]
        through = first((support==2)&(p[:,0]>.070+extent*.5)&(enabled==1))
        if through is not None:
            out.event("through",through,through+1)
        stop = next((a for a,i in edges if i==1 and through is not None and a>through),None)
        optical = np.full(t.n,-2)
        m = t.model
        d = mj.MjData(m)
        sample = (enabled==1)&((ticks+1)%5==0)
        for k in np.flatnonzero(sample):
            optical[k] = ray(m,d,t.q[k])
        leading = t.ids["rim_x1"]
        seen = first(optical==leading)
        out.metrics.update(reprojected_rim_count=int((optical==leading).sum()),
                           reprojected_rim_first=seen)
        out.test("window_rim_stop",None not in (through,seen,stop) and through<seen<stop)
        if seen is not None:
            out.event("rim_visible",seen,seen+1)
        if "rim_hit" in t.data:
            actual = t.data["rim_hit"]
            measured = actual!=-2
            seen = first(actual==leading)
            out.test("observed_rim",seen is not None and stop is not None and seen<stop
                     and not (measured & ~sample).any()
                     and np.array_equal(actual[measured],optical[measured]),"measured")
        else:
            out.test("observed_rim",None,"missing")
        arrived = (x>.253)&(x<.405)&~moving&(enabled==0)&(support==2)
        after_stop = first(arrived & (ticks>(stop if stop is not None else t.n)))
        out.test("stopped_in_window",after_stop is not None)
        if after_stop is not None:
            out.event("stopped_arrival",after_stop,after_stop+1)
        if code in ("D01","D03"):
            wait = tail(arrived & loaded)
            out.metrics["stable_in_window_ticks"] = wait
            out.test("ready_for_pickup",wait>=250 and norm(p[-1,:2]-[x[-1],0.])<.030)
        if code=="D03":
            stopped = (abs(x+.116)<.025)&~moving&(enabled==0)&(support==2)
            if sequence==required:
                stopped &= (ticks>edges[1][0])&(ticks<edges[2][0])
            else:
                stopped[:] = False
            actual = t.data.get("scan_hit")
            scanner = np.full(t.n,-2)
            for k in np.flatnonzero(stopped | ((actual!=-2) if actual is not None else False)):
                scanner[k] = ray(m,d,t.q[k],True)
            payload = t.body["payload"]["id"]
            hits = (scanner>=0)&(t.owner[np.maximum(scanner,0)]==payload)&stopped
            out.metrics["scan_projected"] = scan_counts(hits)
            out.test("scan_window_available",longest(hits)>=250)
            if actual is None:
                out.test("continuous_scan",None,"missing")
            else:
                sampled = actual!=-2
                counts = scan_counts(hits & sampled)
                out.metrics["scan_recorded"] = counts
                out.test("continuous_scan",counts["longest"]>=250 and
                         np.array_equal(scanner[sampled],actual[sampled]),"measured")
        if code in ("D02","D04"):
            right = first(t.fingers(t.other("payload"),ARMS[1])[1])
            out.test("pickup_after_stop",right is not None and after_stop is not None and right>after_stop)
            if code=="D04":
                g=t.geom[t.ids["sort_light"]]["rgba"]
                out.test("sorted_bin",support[-1]==3 and
                         norm(p[-1,:2]-[.825,.074 if g[1]>g[0] else -.074])<.016)
            else:
                at_b = (support==3)&~touch&quiet&aligned&(abs(p[:,0]-.825)<.026)&(abs(p[:,1])<.022)
                reverse_start = first(enabled<0)
                out.test("deliver_before_return",reverse_start is not None and
                         tail(at_b[:reverse_start])>=250 and tail(at_b)>=250
                         and norm(p[-1,:2]-[.825,0.])<.02 and abs(yaw[-1])<3
                         and not ((enabled<0)&(support!=3)).any())
    if code in ("D02","D05"):
        reverse = (enabled<0)&(x<-.22)&(t.v[:,19]<-.04)&(support==(2 if code=="D05" else 3))
        out.test("home",reverse.any() and abs(x[-1]+.242)<.01 and not moving[-1] and not enabled[-1])
        if code=="D05":
            out.test("reverse_loaded",x[0]>.253 and support[-1]==1 and
                     norm(p[-1,:2]-[-.820,-.135])<.022 and not ((enabled<0)&(support!=2)).any())
    if code=="D06":
        stall = (enabled==1) & ~moving & (support==2) & (x>x[0]+.05)
        out.metrics["stall_ticks"] = longest(stall)
        out.test("powered_stall",longest(stall)>=170 if "belt_drive" in t.data else None)
        if "jam_alarm" in t.data:
            alarm = first(t.data["jam_alarm"]>0)
            out.test("jam_before_stop",alarm is not None and len(edges)>=2
                     and edges[0][0]<alarm<edges[1][0],"measured")
        else:
            out.test("jam_before_stop",None,"legacy_only")
        out.test("isolated",x[-1]<0. and support[-1]==2 and not touch.any()
                 and not moving[-1] and enabled[-1]==0)
        m = t.model
        d = mj.MjData(m)
        d.qpos[:] = t.q[-1]
        mj.mj_kinematics(m,d)
        left,right = (d.body(arm+"_tool").xpos.copy() for arm in ARMS)
        out.metrics["withdraw_m"] = [left.tolist(),right.tolist()]
        out.test("withdraw",left[0]<-.75 and right[0]>.75 and min(left[2],right[2])>1.1)
