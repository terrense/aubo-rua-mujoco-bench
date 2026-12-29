"""Audit static and moving 018 traces. No Kit. Reintegrate only the CPU reset controls."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
import json
import math
import numpy as np

from catalog import resolve
from factorybench.drift_review import review, orientation, rotate, require, norm
from factorybench.review import summarize
from . import DT, ROOT
from .exchange import hashfile, checksums, write
from .plans import read, transform
from .roll_review import CHANNELS, review_gate

SNAP = (250,500,1000,1600)
SURFACES = ("cart","table_A","table_B","tray")


def normalize(q):
    n = norm(q)
    require(np.isfinite(q).all() and (abs(n-1.) < 2e-5).all(), "bad WXYZ rotation")
    return q/n[...,None]


def mj_control(code,layout,seed,body,steps):
    """Same held-joint initial condition as factorybench.pair.control; retain every tick."""
    import mujoco as mj
    from factorybench.reference import engine
    model = engine(code).model(code,layout,seed)
    d = mj.MjData(model)
    require(abs(model.opt.timestep-DT)<1e-10 and not model.actuator_trntype.any(), "clock or drive")
    d.qpos[:] = resolve(code,layout,seed)["start_qpos"]
    d.ctrl[:] = d.qpos[model.jnt_qposadr[model.actuator_trnid[:,0]]]
    i = model.body(body).id
    mj.mj_forward(model,d)
    q = np.empty((steps+1,4))
    p = np.empty((steps+1,3))
    for k in range(steps+1):
        if k:
            mj.mj_step(model,d)
            mj.mj_kinematics(model,d)
        p[k], q[k] = d.xpos[i], d.xquat[i]
    return p,normalize(q)


def reset_history(root):
    import mujoco as mj
    paired = read(root/"paired.json")
    require(paired["grade"] is None and paired["condition"]=="held reset","wrong reset kind")
    by_pair = {(r["case_id"],r["body"]):r for r in paired["measurements"]}
    require(len(by_pair)==len(paired["measurements"]),"duplicate pair")
    seen, rows, pins = set(), [], {"paired.json":hashfile(root/"paired.json")}
    for layout in range(5):
        folder = root/"resets"/f"L{layout}"
        for f in ("trace.npz","backend.json","summary.json"):
            pins[f"L{layout}/{f}"] = hashfile(folder/f)
        measured = summarize(folder)
        require(read(folder/"backend.json")["contact"]=="passive" and
                measured == read(folder/"summary.json") and measured["duration_s"]==.5,
                "incompatible reset evidence")
        with np.load(folder/"trace.npz", allow_pickle=False) as z:
            ids, positions, quats, rot, velocities = (z[k] for k in ("ids","p","r","quat0","v"))
        for i,r in enumerate(measured["measurements"]):
            k = (r["case_id"],r["body"])
            require(k==tuple(ids[i]) and k in by_pair and k not in seen, "bad reset key")
            seen.add(k)
            archived = by_pair[k]
            require(r["peak_deg"]==archived["physx_deg"] and r["peak_mm"]==archived["physx_mm"],
                    "PhysX peak mismatch")
            diff = archived["physx_deg"]-archived["mj_deg"]
            if abs(diff)<=10.:
                continue
            code, slug = k[0].split("/")
            require(int(slug[1])==layout,"layout mismatch")
            seed = int(slug[3:])
            assets = resolve(code,layout,seed)["assets"]
            pxq = normalize(quats[:,i].astype(float))
            pxp = positions[:,i].astype(float)
            mp,mq = mj_control(code,layout,seed,k[1],len(pxq)-1)
            require(orientation(normalize(rot[i]),mq[0])<1e-4,"nominal orientation mismatch")
            mj_deg = float(orientation(mq,mq[0]).max())
            mj_mm = float(norm(mp-mp[0]).max()*1000)
            require(abs(mj_deg-archived["mj_deg"])<1e-5 and abs(mj_mm-archived["mj_mm"])<1e-5,
                    "MuJoCo control changed")
            error = orientation(pxq,mq)
            rows.append(dict(**archived, assets=assets, peak_difference_deg=diff,
                  simultaneous_peak_deg=float(error.max()), simultaneous_peak_tick=int(error.argmax()),
                  simultaneous_end_deg=float(error[-1]), simultaneous_start_deg=float(error[0]),
                  physx_end_mm_s=r["end_mm_s"], physx_spin_end_rad_s=float(norm(velocities[-1,i,3:])),
                  physx_last_100ms_net_mm=float(norm(pxp[-1]-pxp[-51])*1000),
                  mj_last_100ms_net_mm=float(norm(mp[-1]-mp[-51])*1000),
                  mj_final_interval_mm_s=float(norm(mp[-1]-mp[-2])*1000/DT)))
    require(seen==by_pair.keys(),"unobserved archived pair")
    return dict(count=len(seen), above_10deg=len(rows), by_task=dict(Counter(r["case_id"][:3] for r in rows)),
                rows=rows, hashes=pins, archive_version=paired["reference"], replay_version=mj.__version__,
                physics_duration_s=.5, task_grade=None,
                alignment="k=0 PhysX post reset vs MuJoCo nominal. k=1..250 are post-step states.")


def sample_pose(xyz,q,origin,qref,omega,k):
    if len(q)<=k:
        return dict(tick=k,time_s=k*DT,available=False)
    return dict(tick=k,time_s=k*DT,available=True,xyz_m=xyz[k].tolist(),wxyz=q[k].tolist(),
                horizontal_mm=float(norm((xyz[k]-origin)[:2])*1000),
                attitude_deg=float(orientation(q[k],qref)),spin_rad_s=float(norm(omega[k])))


def drift_history(folder):
    report = review(folder,with_geometry=False)
    with np.load(folder/"trace.npz",allow_pickle=False) as z:
        p,q,w,p0,q0 = (z[k].astype(float) for k in ("p","r","v","xyz0","quat0"))
    q,q0 = normalize(q),normalize(q0)
    for i,row in enumerate(report["rows"]):
        row["samples"] = [sample_pose(p[:,i],q[:,i],p0[i],q0[i],w[:,i,3:],k) for k in SNAP]
        row["station_offset_m"] = [14*((i%5)-2),14*(i//5-2),0.]
    report["task_grade"] = None
    return report


def _interval_work(q,torque):
    """World-frame log of q[k+1] * inverse(q[k]) on the shortest arc."""
    a,b = q[:-1],q[1:]
    v = a[:,:1]*b[:,1:] - b[:,:1]*a[:,1:] + np.cross(a[:,1:],b[:,1:])
    s = np.sum(a*b,axis=1)
    z = norm(v)
    angle = 2*np.arctan2(z,abs(s))
    scale = np.divide(angle,z,out=np.zeros_like(z),where=z>0)
    return (torque*v).sum(1)*scale*np.where(s<0.,-1.,1.)


def work(q,omega,roll,load,lever,inertia,blocked=None):
    """roll[k] contains gated load after step k, torque submitted at k, post-step world omega."""
    n = len(load)
    require(roll.shape==(n,7) and omega.shape==(n+1,3) and q.shape==(n+1,4),"missing roll channels")
    require(np.allclose(roll[:,0],load,atol=1e-9,rtol=1e-6),"support gate mismatch")
    require(np.allclose(roll[:,4:],omega[1:],atol=3e-5,rtol=1e-5),"angular velocity mismatch")
    before = np.vstack([omega[0],roll[:-1,4:]])
    planar = before.copy()
    planar[:,2] = 0.
    prior_load = np.r_[0.,load[:-1]]
    scale = np.minimum(prior_load*lever/np.maximum(norm(planar),1e-12),.5*inertia/DT)
    expected = -planar*scale[:,None]
    inhibited = np.zeros(n,bool)
    if blocked is not None:
        require(blocked.shape==(n,) and blocked.dtype.kind=="b","bad proximity mask")
        inhibited = blocked & (norm(expected)>0.)
        expected[blocked]=0.
        require(not roll[blocked,1:4].any(),"external torque inside pad exclusion")
    tau = roll[:,1:4]
    require(np.allclose(tau,expected,atol=2e-10,rtol=3e-6),"wrong torque timing or resistance cap")
    power = (tau*before).sum(1)
    pose = _interval_work(q,tau)
    trap = .5*DT*(tau*(before+roll[:,4:])).sum(1)
    def totals(j):
        return dict(net_J=float(j.sum()),positive_J=float(j[j>0].sum()),
                    positive_intervals=int((j>0).sum()),max_positive_J=float(max(0.,j.max())))
    return dict(previous_load_verified=True, inhibited_nonzero_ticks=int(inhibited.sum()),
                peak_Nm=float(norm(tau).max()),
                sample_power_range_W=[float(power.min()),float(power.max())],
                sample_positive_count=int((power>0).sum()), pose=totals(pose), trapezoid=totals(trap),
                torque_ticks=int((norm(tau)>0).sum()),
                carryover_after_unloading_ticks=int(((norm(tau)>0)&(load==0)).sum()))


def gate(scene,n,contacts,detail):
    """Reconstruct Station.read's gate; a pad report masks the next loaded tick, even at 0 N."""
    geoms = {g["id"]:(b["name"],g["name"]) for b in scene["bodies"] for g in b["geoms"]}
    require(contacts.shape==(len(detail),7) and detail.shape[1:]==(6,),"contact axes")
    require((contacts[:,:3]==np.floor(contacts[:,:3])).all() and (contacts[:,0]>=0).all()
            and (contacts[:,0]<n).all() and (np.diff(contacts[:,0])>=0).all()
            and (contacts[:,3]>=0).all(),"invalid contact index or normal force")
    surfaces = {name:np.zeros(n) for name in SURFACES}
    pads = {arm:[np.zeros(n),np.zeros(n)] for arm in ("i10H","i5H")}
    touching = np.zeros(n,bool)
    for row,d in zip(contacts,detail,strict=True):
        tick,a,b = map(int,row[:3])
        require(a in geoms and b in geoms,"unknown contact geometry")
        owner_a,name_a = geoms[a]
        owner_b,name_b = geoms[b]
        if "payload" not in (owner_a,owner_b):
            continue
        name = name_b if owner_a=="payload" else name_a
        if name.endswith("_pad"):
            touching[tick] = True
            for arm in pads:
                for i in (0,1):
                    if name==f"{arm}_jaw{i}_pad":
                        pads[arm][i][tick] += row[3]
        elif name in surfaces and abs(d[2])>.94:
            surfaces[name][tick] += row[3]*abs(d[2])
    load = sum(surfaces.values())
    load[touching] = 0.
    masks = {k:(f>0) & ~touching for k,f in surfaces.items()}
    masks.update({arm:(p[0]>0)&(p[1]>0) for arm,p in pads.items()})
    return load,touching,masks


def _longest(mask):
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
    spans = list(zip(edges[::2],edges[1::2]))
    if not spans:
        return None
    a,b = max(spans,key=lambda t:t[1]-t[0])
    return int(a),int(b)


def support_motion(code,layout,seed,qpos,origin,orientation_w,masks):
    """Post-step body frames via FK only. No dynamics, controller, attachment or added impulses."""
    import mujoco as mj
    from factorybench.reference import engine
    m = engine(code).model(code,layout,seed)
    d = mj.MjData(m)
    require(m.nq==qpos.shape[1],"model pose layout")
    refs = {"i10H":["i10H_jaw0","i10H_jaw1"],"i5H":["i5H_jaw0","i5H_jaw1"]}
    output = {}
    for name,mask in masks.items():
        span = _longest(mask)
        if span is None:
            continue
        a,b = span
        if name in SURFACES:
            owner = int(m.geom(name).bodyid[0])
            ref = [owner] if owner else []
        else:
            ref = [m.body(n).id for n in refs[name]]
        x = np.zeros((b-a,3))
        axes = np.broadcast_to(np.eye(3),(b-a,3,3)).copy()
        if ref:
            for j in range(a,b):
                d.qpos[:] = qpos[j+1]
                mj.mj_kinematics(m,d)
                x[j-a] = np.mean(d.xpos[ref],axis=0)
                axes[j-a] = d.xmat[ref[0]].reshape(3,3)
        local = np.einsum("nij,ni->nj",axes,origin[a+1:b+1]-x)
        rot = rotate(orientation_w[a+1:b+1,None,:],np.eye(3)) @ axes
        drift = norm(local-local[0])*1000
        phi = np.degrees(np.arccos(np.clip(((rot*rot[0]).sum((1,2))-1)*.5,-1.,1.)))
        output[name] = dict(start=a,end=b,contact_ticks=b-a,pose_intervals=b-a-1,
               all_contact_ticks=int(mask.sum()),relative_origin_peak_mm=float(drift.max()),
               relative_attitude_peak_deg=float(phi.max()),relative_origin_end_mm=float(drift[-1]),
               first_post_wxyz=orientation_w[a+1].tolist(),last_post_wxyz=orientation_w[b].tolist(),
               support_travel_peak_mm=float(norm(x-x[0]).max()*1000))
    return output


def moving(scene,spec,z,roll_gate=None):
    body = next(b for b in scene["bodies"] if b["name"]=="payload")
    require(abs(body["mass"]-.062)<1e-9 and spec["assets"]==["018_microphone"],"wrong 018 model")
    j = body["joints"][0]["q_index"]
    require(j+7==len(scene["qpos"]) and all(x["kind"]!="free" or x["q_index"]==j
              for b in scene["bodies"] for x in b["joints"]),"unsupported free-joint layout")
    n = len(z["tick"])
    qpos = np.vstack((z["q0"],z["q"]))
    v = np.vstack((z["v0"],z["v"]))
    require(qpos.shape==(n+1,j+7) and v.shape==(n+1,j+6),"free pose axes")
    xyz = qpos[:,j:j+3]
    q = normalize(qpos[:,j+3:j+7])
    w = rotate(q,v[:,j+3:j+6])
    nominal = np.array(scene["qpos"][j:j+7])
    load,held,masks = gate(scene,n,z["contacts"],z["detail"])
    blocked,guard = review_gate(scene,spec,z,qpos,held,roll_gate)
    audit = work(q,w,z["roll"],load,spec["lever_m"],min(body["inertia"]),blocked)
    audit["proximity_gate"]=guard
    pitch = np.degrees(np.arcsin(np.clip(abs(rotate(q,np.array([1.,0.,0.]))[:,2]),0.,1.)))
    audit["pad_contact_ticks"] = int(held.sum())
    audit["gated_load_ticks"] = int((load>0).sum())
    audit["torque_during_pad_ticks"] = int(((norm(z["roll"][:,1:4])>0)&held).sum())
    windows = support_motion(spec["code"],spec["layout"],spec["seed"],qpos,xyz,q,masks)
    return dict(mass_kg=body["mass"],pitch_peak_deg=float(pitch.max()),resistance=audit,
                relative_motion=windows,nominal_xyz_m=nominal[:3].tolist(),
                reset_xyz_m=xyz[0].tolist(),reset_wxyz=q[0].tolist(),
                end_origin_speed_m_s=float(norm(v[-1,j:j+3])),end_spin_rad_s=float(norm(w[-1])),
                samples=[sample_pose(xyz,q,nominal[:3],normalize(nominal[3:]),w,k) for k in SNAP])



def fixture(scene,qpos,contacts):
    """Measured hinge/switch displacement and contact normal loads; no force inferred from ctrl."""
    result = {}
    names = ("spring_lid",) if scene["code"]=="F02" else ("switch0","switch1")
    for name in names:
        b = next(b for b in scene["bodies"] if b["name"]==name)
        joint = b["joints"][0]
        column = joint["q_index"]
        values = qpos[:,column]
        ids = [g["id"] for g in b["geoms"] if g["name"] in ("lever",name)]
        mask = np.isin(contacts[:,1],ids)|np.isin(contacts[:,2],ids)
        subset = contacts[mask]
        force = np.bincount(subset[:,0].astype(int),weights=subset[:,3],minlength=len(values)-1)
        result[name] = dict(unit="rad" if joint["kind"]=="angular" else "m",
                            initial=float(values[0]),min=float(values.min()),max=float(values.max()),
                            endpoint=float(values[-1]),max_abs_change=float(abs(values-values[0]).max()),
                            sampled_contact_ticks=int((force>0).sum()),peak_sum_normal_magnitudes_N=float(force.max()),
                            sum_normal_impulse_magnitudes_Ns=float(force.sum()*DT))
    return result

def episode(folder,spec,pack):
    require(read(folder/"spec.json")==spec,"spec and plan disagree")
    cfg = read(folder/"input.json")
    backend_file = folder.parent/"backend.json"
    if not backend_file.exists():
        backend_file = folder/"backend.json"
    backend = read(backend_file)
    end = read(folder/"end.json")
    require(backend["device"].startswith("cuda") and backend["dynamics"] is True and
            backend["pipeline"] is True and backend["broadphase"].lower()=="gpu" and
            abs(backend["dt_s"]-DT)<1e-8 and backend["contacts_at"]=="step_start" and
            spec["episode_id"] in backend["episode_ids"],"backend mismatch")
    scene,diff = transform(read(pack/(spec["source_case_id"].replace("/","-")+".json")),spec)
    require(diff==read(folder/"transform.json") and cfg["source_sha256"]==diff["source_sha256"]
            and cfg["shape"]==spec["shape"] and cfg["case_id"]==spec["source_case_id"]
            and cfg["mass_kg"]==diff["mass_kg"],"unverified transform")
    with np.load(folder/"physics.npz",allow_pickle=False) as data:
        z = {k:data[k] for k in ("q0","v0","tick","q","v","contacts","detail","roll")}
        z.update({k:data[k] for k in CHANNELS if k in data})
    n = end["steps"]
    require(n>0 and z["tick"].dtype.kind in "iu" and np.array_equal(z["tick"],np.arange(n)) and
            len(z["q"])==len(z["v"])==n and z["contacts"].shape==(end["contacts"],7) and
            (z["contacts"][:,0]>=0).all() and (z["contacts"][:,0]<n).all() and
            (np.diff(z["contacts"][:,0])>=0).all() and (z["contacts"][:,:3]%1==0).all() and
            all(np.isfinite(x).all() for x in z.values()),"incomplete or nonfinite evidence")
    data = dict(offset_m=cfg["offset_m"],source_sha256=diff["source_sha256"],mass_kg=diff["mass_kg"],
                steps=n,terminal_status=end["status"], stations=len(backend["episode_ids"]),
                duration_s=n*DT,physics_sha256=hashfile(folder/"physics.npz"),
                backend_sha256=hashfile(backend_file),task_grade=None)
    if spec["code"] not in ("H04","F02"):
        data["motion"] = moving(scene,spec,z,backend.get("roll_gate"))
    else:
        data["fixture"] = fixture(scene,np.vstack([z["q0"],z["q"]]),z["contacts"])
    # The following receipt is a separate column, never the source of measured motion.
    if (folder/"expert.json").is_file():
        old = read(folder/"expert.json")
        data["controller_report"] = dict(passed=old.get("passed"),status=old.get("status"),
                failed_checks=[k for k,v in old.get("checks",{}).items() if v is False],
                effective_gentle=old.get("gentle"),compliance_reported=bool(old.get("compliance")),
                terminal_tick=old.get("terminal_tick"),expert_sha256=hashfile(folder/"expert.json"))
    return data


def records(run,pack=None):
    planned = read(run/"plan.json")["episodes"]
    require(len(set(s["episode_id"] for s in planned))==len(planned),"duplicate episode")
    result = []
    for spec in planned:
        if spec["code"] not in ("H04","F02") and not (
                spec["code"] in ("D01","C01","C06","B01","D06") and spec["assets"]==["018_microphone"]):
            continue
        eid = spec["episode_id"]
        require(Path(eid).name==eid and eid and eid not in (".",".."),"bad episode id")
        dirs = [d for d in (run/"batches").glob("*") if (d/eid).is_dir()]
        for batch in dirs or [None]:
            row = dict(run=run.name,batch=batch.name if batch else None,spec=spec)
            if batch is None:
                row["state"] = "unrun"
            else:
                try:
                    row.update(episode(batch/eid,spec,pack or run/"pack"))
                    row["state"] = "verified_trace"
                except FileNotFoundError as e:
                    row.update(state="insufficient_evidence",reason="missing "+Path(e.filename).name)
                except (ValueError,KeyError,TypeError,IndexError,StopIteration,OSError,EOFError) as e:
                    row.update(state="invalid",reason=str(e)[:130] if isinstance(e,ValueError) else type(e).__name__)
            result.append(row)
    return result


def contrasts(rows):
    """One-factor pairs. Flag, do not discard, changed tile offsets or batch sizes."""
    factors = {"B01":("shape","lever_m"),"D01":("shape","lever_m","gentle","fault"),
               "H04":("compliant",),"F02":("soft_tip",)}
    table = []
    for a,b in combinations(rows,2):
        x,y = a["spec"],b["spec"]
        if x["code"]!=y["code"] or x["code"] not in factors:
            continue
        if a["state"]!="verified_trace" or b["state"]!="verified_trace":
            continue
        if a.get("motion",{}).get("resistance",{}).get("proximity_gate",{}).get("version") != (
                b.get("motion",{}).get("resistance",{}).get("proximity_gate",{}).get("version")):
            continue
        ignored = {"episode_id","case_id","fault_schedule_id","offset"}
        changed = [k for k in set(x)|set(y) if k not in ignored and x.get(k)!=y.get(k)]
        if len(changed)!=1 or changed[0] not in factors[x["code"]]:
            continue
        field = changed[0]
        matched = a["offset_m"]==b["offset_m"] and a["stations"]==b["stations"]
        def side(r):
            return {k:r[k] for k in ("run","batch","physics_sha256","offset_m","stations")}|{
                "episode_id":r["spec"]["episode_id"], "setting":r["spec"][field],
                "controller_passed":r.get("controller_report",{}).get("passed")}
        table.append(dict(task=x["code"],source_case_id=x["source_case_id"],factor=field,
                          same_station_position_and_count=matched,first=side(a),second=side(b)))
    return table


def analyze(out,runs=(),pack=None,history=True):
    require(not out.exists(),"fresh output directory required")
    require(history or runs,"no requested inputs")
    require(len({r.resolve() for r in runs})==len(runs),"duplicate run")
    rows = [r for run in runs for r in records(run,pack)]
    pairs = contrasts(rows)
    summary = dict(task_grade=None,dt_s=DT,requested_runs=[r.name for r in runs],new_policy_episodes=0,
            dynamic=dict(states=dict(Counter(r["state"] for r in rows)),one_factor_pairs=len(pairs),
                         matched_position_and_count=sum(p["same_station_position_and_count"] for p in pairs)))
    files = {"moving.json":rows,"contrasts.json":pairs}
    if history:
        resets = reset_history(ROOT/"evidence")
        drift = drift_history(ROOT/"evidence/drift")
        files.update({"reset-500ms.json":resets,"drift-2s.json":drift})
        summary["history"] = dict(reset_records=resets["count"],above_10deg=resets["above_10deg"],
            by_task=resets["by_task"],drift_records=len(drift["rows"]),
            simultaneous_peak_deg=[min(r["simultaneous_peak_deg"] for r in resets["rows"]),
                                   max(r["simultaneous_peak_deg"] for r in resets["rows"])]
                                   if resets["rows"] else None)
    out.mkdir(parents=True)
    for name,obj in files.items():
        write(out/name,obj)
    write(out/"summary.json",summary)
    (out/"SHA256SUMS").write_bytes(checksums(out))
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--run",type=Path,nargs="+",default=[])
    p.add_argument("--pack",type=Path,help="Override run/pack with a verified scene pack")
    p.add_argument("--no-history",action="store_true",help="Read only supplied new runs")
    args = p.parse_args(argv)
    summary = analyze(args.out,args.run,args.pack,not args.no_history)
    print(json.dumps(summary,ensure_ascii=False,allow_nan=False))
    return 2 if summary["dynamic"]["states"].get("invalid") else 0


if __name__=="__main__":
    raise SystemExit(main())
