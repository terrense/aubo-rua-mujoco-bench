"""Batch online experts driven only by Isaac Sim PhysX GPU steps."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import json,sys,os,time,struct,subprocess,traceback
from . import DT, ROOT
from .reset import read,sha


def write(path,data):
    path.write_bytes((json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode())


def execute(args,scenes,cpu_env,stack):
    import numpy as np
    import torch
    from .dynamics import Station,Group,host,cuda,ContactBatch
    from .passive import resist
    from isaacsim.core.api import World
    from isaacsim.core.simulation_manager import SimulationManager as sm
    world=World(physics_dt=DT,rendering_dt=.02,stage_units_in_meters=1.,backend="torch",device="cuda:0")
    active={}
    units=[]
    arms,lines={},{}
    rigid=[]
    for i,scene in enumerate(scenes):
        x=(i%5-2) if len(scenes)>4 else i
        y=(i//5-(len(scenes)-1)//10)
        offset=np.array([x*8.,y*6.,0.])
        digest=sha(scene)
        t=Station(world.stage,scene,args.pack,i,offset,args.shape,args.soft_tip)
        t.work=args.out/t.code
        t.work.mkdir()
        t.inputs=dict(sha256=digest,offset_m=offset.tolist(),case_id=scene["case_id"],shape=args.shape)
        write(t.work/"input.json",t.inputs)
        t.records=[];t.points=[];t.details=[];t.loads=[];t.proc=None
        units.append(t)
        active[i]=t
        for path,typ in t.groups.items():
            (lines if typ=="Line" else arms)[path]=(t,typ)
        rigid.extend([p for j,p in t.paths.items() if j])
    world.reset()
    pc=world.get_physics_context()
    flag=pc.use_gpu_pipeline
    meta=dict(dt_s=world.get_physics_dt(),device=sm.get_physics_sim_device(),
              dynamics=bool(sm.is_gpu_dynamics_enabled()),pipeline=bool(flag() if callable(flag) else flag),
              broadphase=str(sm.get_broadphase_type()),gpu=torch.cuda.get_device_name(0),
              shape=args.shape,probe=args.probe,contacts_at="step_start",point_pair=True,soft_tip=args.soft_tip,
              gentle=args.gentle,compliant=args.compliant,brace=args.brace,tasks=[t.code for t in units])
    print("BACKEND",meta,flush=True)
    if not (meta["dynamics"] and meta["pipeline"] and meta["device"].startswith("cuda")
            and meta["broadphase"].lower()=="gpu" and abs(meta["dt_s"]-DT)<1e-8):
        raise RuntimeError(meta)
    write(args.out/"backend.json",meta)
    sim=sm.get_physics_sim_view()
    groups=[Group(sim,arms)]
    if lines:groups.append(Group(sim,lines))
    bodies=sim.create_rigid_body_view(rigid)
    paths={n:i for i,n in enumerate(bodies.prim_paths)}
    if set(paths)!=set(rigid):
        raise ValueError("missing rigid bodies "+str(set(rigid)-set(paths)))
    batch=ContactBatch(sim,units,paths)
    print("VIEWS_READY",len(paths),flush=True)
    for t in units:
        if args.probe:continue
        cmd=[str(args.cpu_python),"-E","-s","-B","-u","-X","utf8","-m","factorybench.expert",
             "--task",t.code,"--out",str(t.work),"--layout",str(t.scene["layout"]),
             "--seed",str(t.scene["seed"]),"--contact-xyz"]
        if args.gentle and t.code in ("C01","C06","D01"):cmd.append("--gentle")
        if args.compliant and t.code=="H04":cmd.append("--compliant")
        if args.brace and t.code.startswith("F"):cmd.append("--brace")
        t.proc=subprocess.Popen(cmd,env=cpu_env,cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                stderr=stack.enter_context((t.work/"expert.log").open("wb")))
        stack.callback(clean,t.proc)
    command=np.zeros((2,len(units),24))
    roll=[t for t in units if t.roll]
    rid=torch.tensor([t.rigid[t.roll[0]] for t in roll],dtype=torch.int32,device="cuda:0")
    torques=np.zeros((len(paths),3))
    rindex={t.i:t.rigid[t.roll[0]] for t in roll}
    def save(t,status):
        if t.records:
            q,v,ctrl,drives=map(np.asarray,zip(*t.records))
            np.savez_compressed(t.work/"physics.npz",q=q,v=v,ctrl=ctrl,drives=drives,
                                contacts=np.asarray(t.points).reshape(-1,7),
                                detail=np.asarray(t.details).reshape(-1,6),roll=np.asarray(t.loads))
        write(t.work/"end.json",dict(status=status,steps=len(t.records),contacts=len(t.points)))
        print("DONE",t.code,status,len(t.records),len(t.points),flush=True)
        t.records.clear();t.points.clear();t.details.clear()
        del active[t.i]
    tf_start=bodies.get_transforms().cpu().numpy().copy()
    start=time.perf_counter()
    for tick in range(args.limit+1):
        current={}
        for i,t in list(active.items()):
            if args.probe:
                if tick>=args.probe:
                    save(t,"probe")
                    continue
                ctrl=t.init[:t.nu]
            else:
                msg=t.proc.stdout.read(1)
                if msg!=b"S":
                    save(t,"end" if msg==b"E" else "exception")
                    continue
                ctrl=np.frombuffer(t.proc.stdout.read(8*t.nu),dtype="<f8")
                if len(ctrl)!=t.nu or not np.isfinite(ctrl).all():raise ValueError(t.code)
            current[i]=ctrl
            t.accelerate(ctrl,command)
        if not active:break
        if tick==args.limit:
            for t in list(active.values()):save(t,"timeout")
            break
        for group in groups:group.drive(command)
        if roll:
            bodies.apply_forces_and_torques_at_position(None,cuda(torques),None,rid,True)
        world.step(render=False)
        tensors=[bodies.get_transforms(),bodies.get_velocities()]
        for g in groups:tensors.extend((g.view.get_dof_positions(),g.view.get_dof_velocities()))
        tensors.extend(batch.view.get_contact_data(DT))
        if tick==0:
            print("BUFFERS",[(str(x.device),tuple(x.shape)) for x in tensors[:12]],flush=True)
            if not all(x.is_cuda for x in tensors):raise RuntimeError("CPU tensors")
        data=host(tensors)
        tf,vel=next(data),next(data)
        for g in groups:g.receive(next(data),next(data))
        batch.unpack(list(data))
        for i,t in active.items():
            points,details,load=t.read(tf,vel,batch.select(t),tf_start)
            if t.roll:
                j=rindex[i];k=t.rigid[t.roll[0]]
                t.loads.append([load,*torques[j],*vel[k,3:]])
                torques[j]=resist(vel[k:k+1,3:],[load],.0025,t.roll[1],DT)[0]
            raw=np.concatenate([t.q,t.v]).astype("<f8")
            if not np.isfinite(raw).all():raise RuntimeError("nonfinite "+t.code)
            if t.proc:
                t.proc.stdin.write(raw.tobytes()+struct.pack("<H",len(points))+np.asarray(points,dtype="<f8").tobytes())
                t.proc.stdin.flush()
            t.records.append((t.q.copy(),t.v.copy(),current[i].copy(),command[:,i].copy()))
            t.points.extend([(tick,*p) for p in points])
            t.details.extend(details)
            if tick==0:
                print("START",t.code,t.q[:8].round(5),t.q[-7:].round(5),points[:2],flush=True)
        tf_start=tf.copy()
        if tick%1000==0 or tick in (40,200):
            print("STEP",tick,round(time.perf_counter()-start,2),
                  {t.code:t.q[-7:-4].round(4).tolist() for t in active.values()},flush=True)
    world.stop()
    write(args.out/"completed.json",dict(cases=[t.code for t in units],elapsed=time.perf_counter()-start))


def clean(p):
    if p.poll() is None:
        p.stdin.close()
        try:p.wait(timeout=5)
        except subprocess.TimeoutExpired:p.terminate()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cpu-python",type=Path,required=True)
    p.add_argument("--tasks",nargs="+",required=True)
    p.add_argument("--shape",choices=["round","grille","tail","source"],default="round")
    p.add_argument("--probe",type=int,default=0)
    p.add_argument("--limit",type=int,default=48000)
    p.add_argument("--gentle",action="store_true",help="lower reference AGV acceleration for fragile freight")
    p.add_argument("--compliant",action="store_true",help="enable contact-feedback admittance on H04")
    p.add_argument("--brace",action="store_true",help="contact-aware reference bracing for F series")
    p.add_argument("--soft-tip",action="store_true",help="F01/02 left elastomer press tool (20 kN/m, 20 Ns/m)")
    a=p.parse_args()
    if os.getenv("OMNI_KIT_ACCEPT_EULA")!="YES":p.error("Kit license not confirmed")
    a.pack=a.pack.resolve();a.out=a.out.resolve();a.cpu_python=a.cpu_python.resolve(strict=True)
    scenes=[s for s in read(a.pack) if s["code"] in a.tasks]
    if sorted(s["code"] for s in scenes)!=sorted(set(a.tasks)):p.error("missing or duplicate scenes")
    a.out.mkdir(parents=True,exist_ok=False)
    cpu_env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    sys.argv=sys.argv[:1]
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device="cuda:0").app
    try:
        with ExitStack() as stack:execute(a,scenes,cpu_env,stack)
    except BaseException:
        traceback.print_exc()
        raise
    finally:app.close()


if __name__=="__main__":main()
