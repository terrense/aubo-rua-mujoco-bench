"""Matched 018 grille and endcap ablation, unmodified gravitational loading."""
from pathlib import Path
import argparse,sys,json
from copy import deepcopy
from .reset import read
from .microphone import refine

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--steps",type=int,default=1000)
    args=parser.parse_args()
    args.out=args.out.resolve();args.pack=args.pack.resolve()
    args.out.mkdir(exist_ok=False,parents=True)
    selected=[s for s in read(args.pack) if s["code"] in ("B01","C01","D01")]
    sys.argv=sys.argv[:1]
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device="cuda:0").app
    try:
        from .usd import install
        from .passive import resist
        from isaacsim.core.api import World
        from isaacsim.core.prims import RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager as sm
        import torch, numpy as np
        world=World(physics_dt=.002,rendering_dt=.02,stage_units_in_meters=1.,backend="torch",device="cuda:0")
        expected={}
        for item in selected:
            for mode in ("source","grille","tail","round"):
                for lever in (.0,.0025):
                    s=deepcopy(item)
                    if not refine(s,mode):raise ValueError(item["case_id"])
                    i=len(expected)
                    delta=np.array([14*((i%5)-2),14*(i//5-2),0.])
                    # Strip arms in the stationary comparison only.
                    s["bodies"]=[dict(b,geoms=[]) if b["name"].startswith(("i10H","i5H")) else b for b in s["bodies"]]
                    for path,name,xyz,q in install(world.stage,"/World/S%d"%i,s,args.pack,delta,True):
                        if name=="payload":expected[path]=(item["case_id"],mode,lever,xyz,q)
        view=world.scene.add(RigidPrim(prim_paths_expr="/World/S.*/body_.*_payload",name="payload",
                                        track_contact_forces=True,reset_xform_properties=False))
        world.reset()
        if not sm.is_gpu_dynamics_enabled() or not sm.get_physics_sim_device().startswith("cuda"):
            raise RuntimeError("device")
        rows=[expected[p] for p in view.prim_paths]
        init=np.array([r[3] for r in rows]); iq=np.array([r[4] for r in rows])
        lever=np.array([r[2] for r in rows])
        ix=torch.arange(len(rows),dtype=torch.int32,device="cuda:0")
        pos=[];rot=[];vel=[];force=[];tau=[]
        for k in range(args.steps+1):
            if k:world.step(render=False)
            p,q=view.get_world_poses()
            pos.append(p.cpu().numpy());rot.append(q.cpu().numpy())
            vel.append(view.get_velocities().cpu().numpy())
            force.append(view.get_net_contact_forces(dt=.002)[:,2].cpu().numpy())
            moment=resist(vel[-1][:,3:],force[-1],lever,8.734475868e-6,.002)
            tau.append(moment)
            view.apply_forces_and_torques_at_pos(torques=torch.as_tensor(moment,dtype=torch.float32,device="cuda:0"),
                                            indices=ix,is_global=True)
        world.stop()
        pos=np.array(pos);rot=np.array(rot);vel=np.array(vel)
        np.savez_compressed(args.out/"trace.npz",p=pos,r=rot,v=vel,xyz0=init,quat0=iq,support=force,torque=tau)
        angle=2*np.degrees(np.arccos(np.clip(np.abs((rot*iq).sum(-1))/np.linalg.norm(rot.astype(float),axis=2),0.,1.)))
        report=[]
        for i,(key,mode,b,xyz,q) in enumerate(rows):
            rel=pos[:,i]-xyz
            res=dict(key=key,shape=mode,lever_m=b,
                     peak_deg=angle[:,i].max(),horizontal_mm=np.linalg.norm(rel[:,:2],axis=1).max()*1000.,
                     last_mm=np.linalg.norm(rel[-1,:2]-rel[-250,:2])*1000.,
                     end_spin=float(np.linalg.norm(vel[-1,i,3:])))
            report.append(res)
            print("MEASURE",key,mode,b,*[round(float(x),5) for x in list(res.values())[3:]],flush=True)
        (args.out/"summary.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    finally:app.close()

if __name__=="__main__":
    main()
