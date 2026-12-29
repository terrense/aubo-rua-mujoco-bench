"""Instrumented PhysX transport for explicit source/variant pairs. Derived from campaign v0.2.1."""
from .plans import transform, read as load_spec
import argparse
from contextlib import ExitStack
from pathlib import Path
import json,sys,os,time,struct,subprocess,traceback
from . import DT, ROOT
from .host import executable_path,cuda_uuid_sha256,sim_versions,gpu_sample
from factorybench.reset import read,sha


def write(path,data):
    path.write_bytes((json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode())


def packed_targets(groups,command,torques):
    """One contiguous upload. Identical float32 targets to Group.drive per articulation."""
    import numpy as np
    parts=[]
    for group in groups:
        f=command[:,group.rows,group.col].copy()
        f[0]-=group.base
        parts.append(f)
    if torques is not None:parts.append(torques)
    return np.concatenate([x.ravel() for x in parts]).astype(np.float32), [x.shape for x in parts]


def upload(groups, command, torque, cuda, cache=None):
    buffer, shapes=packed_targets(groups,command,torque)
    device=None
    start=0
    for k,(group,shape) in enumerate(zip(groups,shapes)):
        end=start+shape[0]*shape[1]*shape[2]
        pair=buffer[start:end].reshape(shape)
        for axis,setter in enumerate((group.view.set_dof_position_targets,group.view.set_dof_velocity_targets)):
            if cache is None or cache.update((k,axis),pair[axis]):
                if device is None:device=cuda(buffer)
                setter(device[start:end].view(shape)[axis],group.ix)
        start=end
    if torque is not None:
        if device is None:device=cuda(buffer)
        return device[start:].view(shapes[-1])


def execute(args,scenes,cpu_env,stack):
    import numpy as np
    import torch
    from factorybench.dynamics import Station,Group,host,cuda,ContactBatch
    from factorybench.passive import resist
    from .roll_gate import Approach, VERSION as ROLL_GATE
    from .transport import TargetCache,Readback,verify_targets
    from isaacsim.core.api import World
    from isaacsim.core.simulation_manager import SimulationManager as sm
    if args.probe:
        from .step_probe import configure
        settings=configure(args)
        write(args.out/"probe-settings.json",settings)
        print("PROBE",settings,flush=True)
    world=World(physics_dt=DT,rendering_dt=.02,stage_units_in_meters=1.,backend="torch",device="cuda:0")
    # Forty-four stations can exceed the default 1024 aggregate broad-phase pairs.
    # Raise only the storage budget, before PhysX allocates the scene.
    pc=world.get_physics_context()
    previous_capacity=int(pc.get_gpu_total_aggregate_pairs_capacity())
    capacity=max(32768,previous_capacity)
    pc.set_gpu_total_aggregate_pairs_capacity(capacity)
    active={}
    units=[]
    arms,lines={},{}
    rigid=[]
    positions=[]
    for i,(original,r) in enumerate(scenes):
        scene,diff=transform(original,r)
        x=(i%5-2) if len(scenes)>4 else i
        y=(i//5-(len(scenes)-1)//10)
        offset=np.array(r["offset"] or [x*8.,y*6.,0.],float)
        if any(np.abs((offset-o)/[8,6,1]).max()<1 for o in positions):raise ValueError("overlap")
        positions.append(offset)
        t=Station(world.stage,scene,args.pack,i,offset,r["shape"],r["soft_tip"])
        t.spec=r
        t.work=args.out/r["episode_id"]
        t.work.mkdir()
        write(t.work/"spec.json",r)
        write(t.work/"transform.json",diff)
        from catalog import resolve
        t.inputs=dict(sha256=sha(original),source_sha256=sha(original),offset_m=offset.tolist(),
                      case_id=scene["case_id"],shape=r["shape"],variant=r["variant"],
                      mass_kg=diff["mass_kg"],controller_t0=0.,world_reset_time_s=None,
                      t0=resolve(t.code,r["layout"],r["seed"])["t0"])
        t.records=[];t.points=[];t.details=[];t.loads=[];t.proc=None
        units.append(t)
        active[i]=t
        for path,typ in t.groups.items():
            (lines if typ=="Line" else arms)[path]=(t,typ)
        rigid.extend([p for j,p in t.paths.items() if j])
    world.reset()
    for t in units:
        t.inputs["world_reset_time_s"]=float(world.current_time)
        t.inputs["world_step_index"]=int(world.current_time_step_index)
        write(t.work/"input.json",t.inputs)
    pc=world.get_physics_context()
    flag=pc.use_gpu_pipeline
    meta=dict(dt_s=world.get_physics_dt(),device=sm.get_physics_sim_device(),
              dynamics=bool(sm.is_gpu_dynamics_enabled()),pipeline=bool(flag() if callable(flag) else flag),
              broadphase=str(sm.get_broadphase_type()),gpu=torch.cuda.get_device_name(0),
              shape=args.shape,probe=args.probe,contacts_at="step_start",point_pair=True,soft_tip=args.soft_tip,
              gentle=args.gentle,compliant=args.compliant,brace=False,tasks=[t.code for t in units],
              episode_ids=[t.work.name for t in units],per_station="spec.json",
              clock="pre-contact, post-q/v, 0-based tick",sim="5.1.0.0")
    meta["timing_probe_ticks"]=args.probe
    meta["gpu_uuid_sha256"]=cuda_uuid_sha256()
    meta["versions"]=sim_versions()
    if meta["gpu_uuid_sha256"]!=gpu_sample()["gpu_uuid_sha256"]:
        raise RuntimeError("CUDA 0 and telemetry identify different GPUs")
    cache=TargetCache() if args.cached else None
    readback=Readback() if args.buffers else host
    meta["transport"]=dict(affinity=args.affinity,cached=bool(cache),buffers=args.buffers,
                           compact=args.compact)
    if args.probe:
        from .step_probe import runtime_settings
        meta["runtime_settings"]=runtime_settings()
    meta.update(roll_gate=ROLL_GATE,original_aggregate_pairs=previous_capacity,
                aggregate_pairs_capacity=int(pc.get_gpu_total_aggregate_pairs_capacity()))
    if meta["aggregate_pairs_capacity"]<capacity:raise RuntimeError("GPU pair limit not applied")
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
        cmd=[str(args.cpu_python),"-E","-s","-B","-u","-X","utf8","-m","paired_isaac.worker","--out",str(t.work)]
        t.proc=subprocess.Popen(cmd,env=cpu_env,cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                stderr=stack.enter_context((t.work/"expert.log").open("wb")))
        stack.callback(clean,t.proc)
    command=np.zeros((2,len(units),24))
    roll=[t for t in units if t.roll]
    rid=torch.tensor([t.rigid[t.roll[0]] for t in roll],dtype=torch.int32,device="cuda:0")
    torques=np.zeros((len(paths),3))
    rindex={t.i:t.rigid[t.roll[0]] for t in roll}
    proximity={t.i:Approach(t) for t in roll if t.is_mic}
    receiver=bodies
    if args.compact:
        if len(roll)!=len(proximity) or len(roll)!=1 or len(units)!=1:
            raise ValueError("compact view requires one 018 station")
        path=roll[0].paths[roll[0].roll[0]]
        receiver=sim.create_rigid_body_view([path])
        if list(receiver.prim_paths)!=[path]:
            raise RuntimeError("torque receiver mismatch")
        rid=torch.tensor([0],dtype=torch.int32,device="cuda:0")
    def save(t,status):
        guard=proximity.pop(t.i,None)
        if guard is not None and not (len(t.records)==len(t.loads)==len(guard.frames)==len(guard.clearances)):
            raise RuntimeError("unpaired rolling guard samples: "+t.code)
        if t.records:
            q,v,ctrl,drives=map(np.asarray,zip(*t.records))
            extra={}
            if (t.work/"sensors.npz").exists():
                with np.load(t.work/"sensors.npz",allow_pickle=False) as z:extra=dict(z)
            if guard is not None:
                extra.update(guard.arrays())
            np.savez_compressed(t.work/"physics.npz",tick=np.arange(len(q),dtype=np.int64),
                                q0=t.q0,v0=t.v0,**extra,q=q,v=v,ctrl=ctrl,drives=drives,
                                contacts=np.asarray(t.points).reshape(-1,7),
                                detail=np.asarray(t.details).reshape(-1,6),roll=np.asarray(t.loads))
        write(t.work/"end.json",dict(status=status,steps=len(t.records),contacts=len(t.points)))
        print("DONE",t.code,status,len(t.records),len(t.points),flush=True)
        t.records.clear();t.points.clear();t.details.clear()
        if t.i in rindex:
            torques[rindex[t.i]].fill(0.)
        del active[t.i]
    tf_start=bodies.get_transforms().cpu().numpy().copy()
    vel0=bodies.get_velocities().cpu().numpy().copy()
    for g in groups:g.receive(g.view.get_dof_positions().cpu().numpy(),g.view.get_dof_velocities().cpu().numpy())
    batch.unpack([x.cpu().numpy() for x in batch.view.get_contact_data(DT)])
    for t in units:
        prev=t.prev.copy()
        t.read(tf_start,vel0,batch.select(t),tf_start)
        t.q0,t.v0=t.q.copy(),t.v.copy()
        t.prev=prev
    start=time.perf_counter()
    stages=[]
    checks=[]
    for tick in range(args.limit+1):
        if args.trace:
            if tick==32:torch.cuda.cudart().cudaProfilerStart()
            if tick==64:torch.cuda.cudart().cudaProfilerStop()
        a=time.perf_counter_ns()
        # Uses only the last completed step's state. No actuator access or
        # simulation until a real command arrives. No record on termination.
        if args.compact:
            measured=proximity[0].measure(tf_start)
        current={}
        for i,t in list(active.items()):
            if args.probe:
                if tick>=args.probe:
                    save(t,"probe")
                    continue
                ctrl=t.init[:t.nu]
                if args.verify_targets:
                    ctrl=ctrl.copy()
                    # Unscored driver test, mixed constant and changing arm targets.
                    ctrl[0]+=.002*np.sin(.025*min(tick,160))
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
        b=time.perf_counter_ns()
        tau=torques if roll else None
        if args.compact:
            j=rindex[0]
            proximity[0].commit(measured,torques[j])
            tau=torques[j:j+1]
        elif roll:
            # Gated only by measured poses already available before integration.
            for i,guard in proximity.items():
                guard.before_step(tf_start,torques[rindex[i]])
        uploaded=upload(groups,command,tau,cuda,cache)
        if roll:receiver.apply_forces_and_torques_at_position(None,uploaded,None,rid,True)
        c=time.perf_counter_ns()
        if args.trace:torch.cuda.nvtx.range_push("world.step")
        if args.probe and (args.api=="tensor" or (args.api=="split" and tick >= args.probe//2)):
            if sim.step(DT) is False:raise RuntimeError("direct tensor step unavailable")
        else:
            world.step(render=False)
        d=time.perf_counter_ns()
        if args.trace:torch.cuda.nvtx.range_pop()
        tensors=[bodies.get_transforms(),bodies.get_velocities()]
        for g in groups:tensors.extend((g.view.get_dof_positions(),g.view.get_dof_velocities()))
        tensors.extend(batch.view.get_contact_data(DT))
        if tick==0:
            print("BUFFERS",[(str(x.device),tuple(x.shape)) for x in tensors[:12]],flush=True)
            if not all(x.is_cuda for x in tensors):raise RuntimeError("CPU tensors")
        e=time.perf_counter_ns()
        data=readback(tensors)
        tf,vel=next(data),next(data)
        for g in groups:g.receive(next(data),next(data))
        batch.unpack(list(data))
        f=time.perf_counter_ns()
        for i,t in active.items():
            points,details,load=t.read(tf,vel,batch.select(t),tf_start)
            raw=np.concatenate([t.q,t.v]).astype("<f8")
            if not np.isfinite(raw).all():raise RuntimeError("nonfinite "+t.code)
            if t.proc:
                t.proc.stdin.write(raw.tobytes()+struct.pack("<H",len(points))+np.asarray(points,dtype="<f8").tobytes())
                t.proc.stdin.flush()
            if t.roll:
                j=rindex[i];k=t.rigid[t.roll[0]]
                t.loads.append([load,*torques[j],*vel[k,3:]])
                torques[j]=resist(vel[k:k+1,3:],[load],t.spec["lever_m"],t.roll[1],DT)[0]
            t.records.append((t.q.copy(),t.v.copy(),current[i].copy(),command[:,i].copy()))
            t.points.extend([(tick,*p) for p in points])
            t.details.extend(details)
            if tick==0:
                print("START",t.code,t.q[:8].round(5),t.q[-7:].round(5),points[:2],flush=True)
        tf_start=tf.copy()
        stages.append((a,b,c,d,e,f,time.perf_counter_ns()))
        if args.verify_targets:
            verify_targets(groups,command)
            checks.append(tick)
        if tick in (100, args.probe//2-1, args.probe-1) or tick%2000==1999:
            times=np.diff(np.array(stages[-200:]),axis=1)/1.e6
            print("MS",tick, np.median(times,axis=0).round(4).tolist(),
                  np.percentile(times.sum(axis=1),[50,95,100]).round(4).tolist(),flush=True)
        if tick%1000==0 or tick in (40,200):
            print("STEP",tick,round(time.perf_counter()-start,2),
                  {t.code:t.q[-7:-4].round(4).tolist() for t in active.values()},flush=True)
    np.savez_compressed(args.out/"step-cost.npz",ns=np.array(stages,dtype=np.int64),
                        names=["enter","receive","drive","step","query","readback","send"])
    world.stop()
    write(args.out/"transport.json",dict(verified_targets=len(checks),
          writes=cache.writes if cache else 2*len(groups)*len(stages),reused=cache.reused if cache else 0))
    write(args.out/"completed.json",dict(cases=[t.code for t in units],elapsed=time.perf_counter()-start))


def clean(p):
    if p.poll() is None:
        p.stdin.close()
        try:p.wait(timeout=5)
        except subprocess.TimeoutExpired:p.terminate()


def compact_station(rows):
    """One torque receiver is valid only for the verified 018 shell."""
    return (len(rows)==1 and rows[0]["code"] in ("B01","D01")
            and rows[0]["assets"]==["018_microphone"]
            and rows[0]["shape"] in ("round","source"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cpu-python",type=Path,required=True)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--ids",nargs="+",required=True)
    p.add_argument("--probe",type=int,default=0,help="diagnostics only, no policy or task grade")
    p.add_argument("--trace",action="store_true",help="unscored Nsight Systems capture during ticks 32..63")
    p.add_argument("--api",choices=("split","world","tensor"),default="split")
    p.add_argument("--dispatcher",action="store_true")
    p.add_argument("--no-stats",action="store_true")
    p.add_argument("--p-cores",action="store_true")
    p.add_argument("--cached",action="store_true")
    p.add_argument("--buffers",action="store_true")
    p.add_argument("--verify-targets",action="store_true")
    p.add_argument("--compact",action="store_true")
    p.add_argument("--threads",type=int,choices=(0,1,2,4,8))
    p.set_defaults(limit=48000)
    a=p.parse_args()
    if a.probe<0 or (a.trace and a.probe<65) or (not a.probe and
            (a.threads is not None or a.dispatcher or a.no_stats or a.api!="split"
             or a.p_cores or a.cached or a.buffers or a.verify_targets or a.compact)):
        p.error("profiling flags require an unscored probe")
    # Optimize only the single-station cells verified with persistent drives.
    # Diagnostic flags cannot be passed through the scored runner.
    if not a.probe and len(a.ids)==1 and a.ids[0].split("-")[0] in ("B01","D01"):
        a.p_cores=a.cached=a.buffers=True
    from .transport import performance_cores
    a.affinity=performance_cores() if a.p_cores else None
    if os.getenv("OMNI_KIT_ACCEPT_EULA")!="YES":p.error("Kit license not confirmed")
    a.pack=a.pack.resolve();a.out=a.out.resolve();a.cpu_python=executable_path(a.cpu_python)
    cases={s["case_id"]:s for s in read(a.pack)}
    plan={x["episode_id"]:x for x in load_spec(a.plan)["episodes"]}
    rows=[plan[k] for k in a.ids]
    if not a.probe:
        a.compact=compact_station(rows)
    if len(set(a.ids))!=len(rows) or len(rows)>48 or (len(rows)>1 and any(r["rho"] for r in rows)):
        raise ValueError("invalid batch")
    for field in ("shape","gentle","compliant","soft_tip"):
        opts={r[field] for r in rows}
        setattr(a,field,opts.pop() if len(opts)==1 else "per_station")
    scenes=[(cases[r["source_case_id"]],r) for r in rows]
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
