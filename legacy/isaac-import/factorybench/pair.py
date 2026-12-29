"""Compare settling at matching starts. This is an engineering control, never a task rollout."""
import argparse
import json
from pathlib import Path
import mujoco as mj
import numpy as np
from . import ROOT, DT
from .reference import engine
from catalog import resolve
from .review import summarize


def control(key, names, steps):
    task, slug=key.split("/")
    layout,seed=int(slug[1]),int(slug[3:])
    model=engine(task).model(task,layout,seed)
    d=mj.MjData(model)
    if abs(model.opt.timestep-DT)>1e-9 or np.any(model.actuator_trntype!=0):
        raise ValueError("recheck step and actuation "+key)
    d.qpos[:]=resolve(task,layout,seed)["start_qpos"]
    # Hold each joint at its recorded coordinate. No tracking of an object pose.
    d.ctrl[:]=d.qpos[model.jnt_qposadr[model.actuator_trnid[:,0]]]
    ids=[model.body(n).id for n in names]
    mj.mj_forward(model,d)
    p0,q0=d.xpos[ids],d.xquat[ids]
    peak=np.zeros(len(ids))
    angle=np.zeros(len(ids))
    for _ in range(steps):
        mj.mj_step(model,d)
        mj.mj_kinematics(model,d)
        peak=np.maximum(peak,1000*np.linalg.norm(d.xpos[ids]-p0,axis=1))
        dots=np.abs((d.xquat[ids]*q0).sum(axis=1))
        angle=np.maximum(angle,2*np.degrees(np.arccos(np.clip(dots,0,1))))
    return {n:dict(mj_mm=round(float(t),5),mj_deg=round(float(a),5))
            for n,t,a in zip(names,peak,angle,strict=True)}


def compare(dirs):
    results=[]
    for folder in dirs:
        summary=summarize(folder)
        measurements=summary["measurements"]
        for key in sorted({r["case_id"] for r in measurements}):
            rows=[r for r in measurements if r["case_id"]==key]
            match=control(key,[r["body"] for r in rows],round(summary["duration_s"]/DT))
            for r in rows:
                results.append(dict(case_id=key,body=r["body"],**match[r["body"]],
                                    physx_mm=r["peak_mm"],physx_deg=r["peak_deg"]))
    return dict(reference=mj.__version__,condition="held reset",grade=None,measurements=results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("runs",type=Path,nargs="*")
    args=parser.parse_args()
    dirs=args.runs or [ROOT/"evidence/resets"/f"L{i}" for i in range(5)]
    data=compare(dirs)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open("x",encoding="utf-8") as stream:
        json.dump(data,stream,indent=1,allow_nan=False)
    print(len(data["measurements"]),"paired equipment trajectories")
