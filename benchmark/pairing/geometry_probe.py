"""Matched geometric sensitivity with a frozen motion tape. No model calls."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from xml.etree.ElementTree import SubElement
import argparse
import csv
import json
import math
import platform
import subprocess
import time
import uuid

import mujoco as mj
import numpy as np

from benchmark import ROOT
from benchmark.scenes import _bind
from benchmark.stage3 import bench, parts, run
from benchmark.stage2.run import canonical, digest
from .interval_run import checksum, encode

# 4 per (task, scale) stratum. Selected by geometry, never by outcome.
FAMILY = {
    "001":"container","003":"flat","030":"tool","079":"flat",
    "047":"compact","057":"compact","077":"flat","081":"flat",
    "002":"container","020":"tool","058":"slender","084":"tool",
    "018":"slender","035":"compact","071":"container","093":"slender",
}
VARIANTS = dict(nominal={}, uniform5={"bands":5}, uniform9={"bands":9}, uniform13={"bands":13},
                minus8={"offset":-.008}, plus8={"offset":.008},
                yawL={"yaw":math.radians(-12)}, yawR={"yaw":math.radians(12)},
                friction09={"mu":.9}, friction21={"mu":2.1})


def inventory():
    source=ROOT/"benchmark/factory/assets/provenance.json"
    refs={r["id"]:r for r in json.loads(source.read_bytes())["objects"]}
    with (run.DEST/"objects.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            item=row["id"]
            key=item[:3]
            d=parts.shape(item)[3]
            yield canonical(dict(asset_id=item,source=refs[item],source_m=parts.SIZE[item],
                                 scale=d["scale"],size_m=d["span_m"],scaled=d["scale"]<1,
                                 family=FAMILY.get(key),task=row["task"],layout=int(row["layout"]),
                                 seed=int(row["seed"])))


def profile(item,count):
    v,f,_,desc=parts.shape(item)
    edges=np.unique(np.sort(f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    cuts=np.linspace(v[:,0].min(),v[:,0].max(),count+1)
    blocks=[]
    for l,r in zip(cuts,cuts[1:]):
        cloud=parts.clip(v,edges,l,r)
        lo,hi=cloud.min(0),cloud.max(0)
        if min(hi-lo)<=0:
            raise ValueError("empty section")
        blocks.append(((lo+hi)/2,(hi-lo)/2))
    return v,f,blocks,desc


def inertia(m,name):
    b=m.body(name)
    return canonical(dict(mass_kg=float(b.mass[0]),com_m=b.ipos,principal_wxyz=b.iquat,
                          principal_kg_m2=b.inertia))


def build(key,name,opt,base=None):
    if "bands" in opt:
        def install(asset,body,bodyname,desc,color):
            # Keep the original inertial frame even when the proxy is coarser.
            SubElement(body,"inertial",mass=str(base["mass_kg"]),pos=parts.vec(base["com_m"]),
                       quat=parts.vec(base["principal_wxyz"]),diaginertia=parts.vec(base["principal_kg_m2"]))
            _bind(parts.install,shape=lambda x:profile(x,opt["bands"]))(asset,body,bodyname,desc,color)
        m=_bind(bench.model,install=install)(*key)
    else:
        m=bench.model(*key)
    assert m.neq==0 and m.jnt_type[m.body(name).jntadr[0]]==mj.mjtJoint.mjJNT_FREE
    if base:
        for k,v in inertia(m,name).items():
            np.testing.assert_allclose(v,base[k],atol=1.e-11,rtol=1.e-11)
    if "yaw" in opt:
        j=m.jnt_qposadr[m.body(name).jntadr[0]]
        angle=math.atan2(m.qpos0[j+6],m.qpos0[j+3])+opt["yaw"]/2
        m.qpos0[j+3:j+7]=[math.cos(angle),0,0,math.sin(angle)]
    if "mu" in opt:
        for j in range(2):
            m.geom("i10H_jaw"+str(j)+"_pad").friction[0]=opt["mu"]
    return m


def tape_adjust(tape,offset):
    result=deepcopy(tape)
    for t,changes in result:
        if "l" in changes:
            args=changes["l"]
            if args[0] is not None:
                a=args[3]
                args[0]+=offset*math.cos(a)
                args[1]+=offset*math.sin(a)
    return result


def simulate(item,variant,tape=None,base=None):
    code=item["task"]
    key=code,item["layout"],item["seed"]
    uid=item["asset_id"]
    name=next(iter(parts.assignment(code,key[2],bench.layout(code,key[2])["side"])))
    opt=VARIANTS[variant]
    m=build(key,name,opt,base)
    if tape is not None:
        tape=tape_adjust(tape,opt.get("offset",0.))
    pads=[m.geom(f"i10H_jaw{i}_pad").id for i in (0,1)]
    body=m.body(name).id
    targets=set(np.flatnonzero((m.geom_bodyid==body)&(m.geom_contype>0)))
    geom=sorted(targets)
    spec=canonical(dict(inertial=inertia(m,name),geom_ids=geom,box_centers_m=m.geom_pos[geom],
                        box_half_m=m.geom_size[geom],friction=m.geom_friction[geom],
                        pad_friction=m.geom_friction[pads],pad_ids=pads,qpos0=m.qpos0,
                        joint_names=[m.joint(i).name for i in range(m.njnt)]))
    samples=[]
    program=[]
    stages={}
    class Probe(bench.Bench):
        def __init__(self):
            _bind(bench.Bench.__init__,model=lambda *args:m)(self,*key)

        def move(self,t=.60,**changes):
            if tape is not None:
                expected,changes=tape[len(program)]
                assert expected==t
            program.append([t,deepcopy(changes)])
            super().move(t,**changes)

        def grip(self,n,blind=False):
            stages["approach"]=len(samples)
            result=super().grip(n,blind)
            stages["lift_end"]=len(samples)
            return result

        def tick(self,u):
            super().tick(u)
            d=self.d
            touches=[False,False]
            forces=[0.,0.]
            support=[]
            for j,(g,h) in enumerate(d.contact.geom):
                if h in targets:
                    g,h=h,g
                if g not in targets:
                    continue
                if h in pads:
                    k=pads.index(h)
                    touches[k]=True
                    f=np.zeros(6)
                    mj.mj_contactForce(m,d,j,f)
                    forces[k]+=float(f[0])
                else:
                    support.append(int(h))
            center=(d.geom_xpos[pads[0]]+d.geom_xpos[pads[1]])*.5
            rel=d.geom_xmat[pads[0]].reshape(3,3).T@(d.xpos[body]-center)
            samples.append((d.qpos.copy(),d.qvel.copy(),d.ctrl.copy(),rel,touches,forces,
                            support[0] if support else -1,d.xpos[body].copy(),d.xquat[body].copy()))
    probe=Probe()
    raw=probe.program()
    if tape is not None:
        assert len(program)==len(tape)
    evidence=canonical(raw["evidence"])
    checks=run.mark(code,evidence)
    data=dict(zip(("qpos","qvel","ctrl","relative_m","pads","force_N","support_geom","xyz_m","wxyz"),
                  map(np.asarray,zip(*samples))))
    data["tick"]=np.arange(len(samples),dtype=np.int32)
    nominal=digest({k:raw[k] for k in ("time","qpos","ctrl")})
    if variant=="nominal":
        stored=run.load(run.pathof(run.DEST,*key))
        if nominal!=stored["trajectory_sha256"] or evidence!=stored["evidence"]:
            raise ValueError("baseline drift")
    grip=evidence["grips"][0]
    idx=stages["lift_end"]-1
    active=data["pads"].all(axis=1)&(data["support_geom"]<0)
    carry=np.flatnonzero(active & (data["tick"]<=idx))
    slip=None
    if len(carry):
        vec=data["relative_m"][carry]
        slip=float(np.linalg.norm(vec-vec[0],axis=1).max())
    desc=probe.items[name]
    x=float(desc["grip_m"][0])+opt.get("offset",0)
    axial_margin=float(desc["span_m"][0])/2-abs(x)-.0125
    spec.update(start_qpos=probe.start.tolist(),joint_limits=m.jnt_range.tolist(),
                initial_velocity=np.zeros(m.nv).tolist(),stages=stages,grip_x_m=x)
    result=canonical(dict(episode_id=uid+"-"+variant,asset_id=uid,variant=variant,task=code,
                      family=item["family"],scale=item["scale"],layout=key[1],seed=key[2],
                      scaled=item["scaled"],passed=all(checks.values()),checks=checks,
                      first_rejection=next((k for k,v in checks.items() if not v),None),
                      physical_variant_id=sha256(encode(spec)).hexdigest(),
                      ctrl_sha256=digest({"ctrl":data["ctrl"]}),trajectory_sha256=nominal,
                      lifted_two_pad=grip["pads"]==2 and grip["lift"]>.078,
                      number_of_pads=grip["pads"],lift_m=grip["lift"],lift_margin_m=grip["lift"]-.078,
                      placement_margin_m=.013-np.linalg.norm(np.array(evidence["final"][name][:2])-bench.OUT),
                      axial_margin_m=axial_margin,slip_peak_m=slip,air_two_pad_ticks=len(carry),
                      weak_pad_N=float(data["force_N"][idx].min()),
                      residual_speed=evidence["max_speed"]))
    return result,data,spec,canonical(program),evidence


def group(args):
    root,item=args
    records=[]
    tape=base=nominal=None
    for variant,params in VARIANTS.items():
        rec,data,spec,cmds,e=simulate(item,variant,tape,base)
        if nominal is None:
            tape=cmds
            base=spec["inertial"]
            nominal=rec
        if "offset" not in params and rec["ctrl_sha256"]!=nominal["ctrl_sha256"]:
            raise ValueError("unexpected actuator drift")
        rec["baseline_plan_sha256"]=sha256(encode(tape)).hexdigest()
        path=root/"episodes"/rec["episode_id"]
        path.mkdir(parents=True)
        np.savez_compressed(path/"samples.npz",**data)
        (path/"spec.json").write_bytes(encode(spec))
        (path/"motion.json").write_bytes(encode(cmds))
        (path/"evidence.json").write_bytes(encode(e))
        (path/"score.json").write_bytes(encode(rec))
        (path/"events.jsonl").write_bytes(b"".join(encode(dict(
            episode_id=rec["episode_id"],tick=t,phase="boundary",kind=k,source="controller",
            actor="frozen_tape",value=t,unit="tick",raw_ref="samples.npz"))
            for k,t in spec["stages"].items()))
        records.append(rec)
    return records


def summary(rows):
    def report(g):
        slip=[r["slip_peak_m"] for r in g if r["slip_peak_m"] is not None]
        return dict(n=len(g),passed=sum(r["passed"] for r in g),
                    lift_ok=sum(r["lifted_two_pad"] for r in g),slide_n=len(slip),
                    median_slip_mm=float(np.median(slip)*1000) if slip else None)
    out={}
    for key in ("variant","family","scaled","task"):
        out[key]={str(v):report([r for r in rows if r[key]==v]) for v in sorted({r[key] for r in rows})}
    out["failures"]=[r["episode_id"] for r in rows if not r["passed"]]
    out["018"]=[r for r in rows if r["asset_id"].startswith("018_")]
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    entries=list(inventory())
    group_items=[it for it in entries if it["family"] and (not a.pilot or it["asset_id"].startswith("018_"))]
    root=ROOT/"runs"/("geometry-"+uuid.uuid4().hex[:12])
    root.mkdir()
    print(root,flush=True)
    started=time.perf_counter()
    meta=dict(run_id=root.name,namespace="stage3.geometry_probe",mujoco=mj.__version__,
              python=platform.python_version(),dt_s=.002,quaternion="wxyz",
              head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
              utc=datetime.now(timezone.utc).isoformat(),code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
              n_items=len(group_items),planned=len(group_items)*len(VARIANTS))
    (root/"run.json").write_bytes(encode(meta))
    (root/"inventory.jsonl").write_bytes(b"".join(map(encode,entries)))
    (root/"plan.json").write_bytes(encode(dict(items=group_items,factors=VARIANTS)))
    records=[]
    with ProcessPoolExecutor(a.jobs) as pool, (root/"episodes.jsonl").open("xb") as f:
        for g in pool.map(group,[(root,it) for it in group_items]):
            for rec in g:
                f.write(encode(rec))
            f.flush()
            records.extend(g)
            print(len(records),g[0]["asset_id"],sum(r["passed"] for r in g),flush=True)
    stats=summary(records)
    (root/"summary.json").write_bytes(encode(stats))
    (root/"SHA256SUMS").write_bytes(checksum(root))
    print(stats["variant"],round(time.perf_counter()-started,3))


if __name__=="__main__":
    main()
