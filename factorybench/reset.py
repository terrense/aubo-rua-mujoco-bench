"""Run zero-command development resets on PhysX GPU. Never issues a task grade."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from . import DT


def sha(s):
    return hashlib.sha256(json.dumps(s,ensure_ascii=False,sort_keys=True,
                          separators=(",",":"),allow_nan=False).encode()).hexdigest()


def read(pack):
    meta=json.loads((pack/"manifest.json").read_bytes())
    if meta["format"]!="rua-factorybench/paired-0.2" or meta["audit_only"]:
        raise ValueError("expected a geometry pack")
    seen=set()
    for item in meta["starts"]:
        key=item["case_id"]
        if not re.fullmatch(r"[A-H]0[1-6]/L[0-4]-10[0-4][0-9]",key) or key in seen:
            raise ValueError("invalid case")
        seen.add(key)
        s=json.loads((pack/(key.replace("/","-")+".json")).read_bytes())
        if sha(s)!=item["sha256"] or s["case_id"]!=key or s["format"]!="rua-factorybench/scene-0.2":
            raise ValueError("scene digest")
        from catalog import resolve
        r=resolve(s["code"],s["layout"],s["seed"])
        if r["case_id"]!=key or r["record_sha256"]!=s["record_sha256"] or r["start_qpos"]!=s["qpos"]:
            raise ValueError("unpaired source")
        yield s


def simulate(args,scenes):
    import numpy as np
    import torch
    from isaacsim.core.api import World
    from isaacsim.core.prims import RigidPrim
    from isaacsim.core.simulation_manager import SimulationManager as sm
    from .usd import install
    world=World(physics_dt=DT,rendering_dt=.02,stage_units_in_meters=1.,backend="torch",device="cuda:0")
    from .passive import cart_lever, resist
    expected={}
    passive=args.contact=="passive"
    bounds={}
    from copy import deepcopy
    from .microphone import refine
    for i,original in enumerate(scenes):
        s=deepcopy(original)
        refine(s,args.shape)
        root="/World/Station_%03d"%i
        offset=np.array([14*(i%8),14*(i//8),0.])
        lever=cart_lever(s) if passive else 0.
        for path,n,xyz,q in install(world.stage,root,s,args.pack,offset,passive):
            if n=="payload" and lever:
                b=next(b for b in s["bodies"] if b["name"]==n)
                bounds[path]=(lever,min(b["inertia"]))
            expected[path]=(s["case_id"],n,xyz,q)
    if args.usd:
        world.stage.GetRootLayer().Export(str(args.out/"stations.usdc"))
    view=world.scene.add(RigidPrim(prim_paths_expr="/World/Station_.*/body_.*",
                                   name="equipment",track_contact_forces=bool(bounds),reset_xform_properties=False))
    world.reset()
    pc=world.get_physics_context()
    flag=pc.use_gpu_pipeline
    backend=dict(dt_s=world.get_physics_dt(), device=sm.get_physics_sim_device(),
                 dynamics=bool(sm.is_gpu_dynamics_enabled()), pipeline=bool(flag() if callable(flag) else flag),
                 broadphase=str(sm.get_broadphase_type()), gpu=torch.cuda.get_device_name(0))
    if not (backend["dynamics"] and backend["pipeline"] and backend["device"].startswith("cuda")
            and backend["broadphase"].lower()=="gpu" and abs(backend["dt_s"]-DT)<1e-8):
        raise RuntimeError(backend)
    index={path:i for i,path in enumerate(view.prim_paths)}
    if not expected or not set(expected).issubset(index):
        raise RuntimeError("missing USD bodies "+str(list(set(expected)-set(index))[:3]))
    selected=torch.tensor([index[path] for path in expected],device="cuda:0")
    pos,rot,vel=[],[],[]
    force_log,torque_log=[],[]
    lever,inertia=np.array([bounds.get(p,(0.,0.)) for p in expected]).T
    for k in range(args.steps+1):
        if k:
            world.step(render=False)
        p,r=view.get_world_poses()
        if p.device.type!="cuda":
            raise RuntimeError("no GPU tensors")
        pos.append(p[selected].cpu().numpy())
        rot.append(r[selected].cpu().numpy())
        vel.append(view.get_velocities()[selected].cpu().numpy())
        loads=np.zeros(len(expected))
        if bounds:
            loads=view.get_net_contact_forces(dt=DT)[selected,2].cpu().numpy()
        torque=resist(vel[-1][:,3:],loads,lever,inertia,DT)
        force_log.append(loads)
        torque_log.append(torque)
        if bounds and k<args.steps:
            view.apply_forces_and_torques_at_pos(torques=torch.as_tensor(torque,dtype=torch.float32,device="cuda:0"),
                                                indices=selected,is_global=True)
    world.stop()
    names=[(key,n) for key,n,_,_ in expected.values()]
    ref=np.array([xyz for _,_,xyz,_ in expected.values()])
    qref=np.array([q for _,_,_,q in expected.values()])
    np.savez_compressed(args.out/"trace.npz",ids=np.array(names),p=pos,r=rot,v=vel,xyz0=ref,quat0=qref,
                        support=force_log,torque=torque_log,lever=lever,inertia_min=inertia)
    meta=dict(kind="paired_reset",shape=args.shape,contact=args.contact,backend=backend,steps=args.steps,task_grade=None,
              inputs=[dict(case_id=s["case_id"],sha256=sha(s)) for s in scenes])
    (args.out/"backend.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    from .review import summarize
    summary=summarize(args.out)
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    print("RESET_DONE",len(scenes),len(names),summary["worst_mm"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--contact",choices=("raw","passive"),default="passive")
    p.add_argument("--shape",choices=("round","source","grille","tail"),default="round")
    p.add_argument("--steps",type=int,default=250)
    p.add_argument("--usd",action="store_true",help="export authored USD before the first step")
    args=p.parse_args()
    if not 1<=args.steps<=5000 or os.environ.get("OMNI_KIT_ACCEPT_EULA")!="YES":
        p.error("check the step count and confirm license acceptance before using Kit")
    args.pack=args.pack.resolve()
    args.out=args.out.resolve()
    scenes=list(read(args.pack))
    if not 1<=len(scenes)<=48:
        p.error("compile 1 to 48 stations at a time")
    args.out.mkdir(parents=True,exist_ok=False)
    sys.argv=sys.argv[:1]
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device="cuda:0").app
    try:
        simulate(args,scenes)
    finally:
        app.close()


if __name__=="__main__":
    main()
