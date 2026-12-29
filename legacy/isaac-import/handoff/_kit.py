"""Isolated Isaac Lab 5.1 worker for one trial. Start via run.py."""
import sys,os,json,traceback
from pathlib import Path
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent
root=Path(sys.argv[1]).resolve()
pair=json.loads((root/'run.json').read_bytes())
spec=pair['trial']
args=SimpleNamespace(kind=pair['object'],bay=pair['scene'],y_mm=pair['y_mm'],
                     yaw=pair['yaw_deg'],render=True,rgbd=True)
sys.argv=sys.argv[:1]
from isaaclab.app import AppLauncher
launcher=AppLauncher(headless=True,device="cuda:0",enable_cameras=args.render)
app=launcher.app
import numpy as np
import torch
from pxr import UsdPhysics,PhysxSchema
from isaacsim.core.api import World
from isaacsim.core.prims import Articulation,SingleRigidPrim
from isaacsim.core.simulation_manager import SimulationManager as sm
sys.path.insert(0,str(HERE))
import control,scene,rig,cell,rolling
from driver import Trial
from plant import Disturbance
from gpu_contacts import PairSensors
DT=.002
def write(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")
def cpu(a):return a.detach().cpu().numpy().copy()
def cuda(a):return torch.as_tensor(a,dtype=torch.float32,device='cuda:0')
def check(x,what):
    if not x:raise RuntimeError(what)

class SurfaceMonitor:
    """Preserve surface points and normal impulses returned by the same call as the pad reader."""
    def __init__(self,s):
        self.view=s.view
        self.r=s.sensors.index('/Item')
        self.cols=[s.filters[self.r].index('/Bench/'+p) for p in ('cart','table_A','table_B')]
        self.records=[]
        self.k=-90
        s.view=self
    def get_contact_data(self,dt):
        self.k+=1
        d=self.view.get_contact_data(dt)
        force,pt,norm,sep,cnt,idx=d
        counts=cnt.cpu().numpy()[self.r]
        if any(counts[j] for j in self.cols):
            offsets=idx.cpu().numpy()[self.r]
            f=force.cpu().numpy().reshape(-1)
            xyz=pt.cpu().numpy()
            n=norm.cpu().numpy()
            gap=sep.cpu().numpy().reshape(-1)
            for i,col in enumerate(self.cols):
                start=int(offsets[col])
                for u in range(start,start+int(counts[col])):
                    self.records.append([self.k,i,*xyz[u],*n[u],abs(f[u]),gap[u]])
        return d

def build():
    if args.render:
        import carb
        prefs=carb.settings.get_settings()
        for name in ('ambientOcclusion','reflections','indirectDiffuse','shadows'):
            prefs.set_bool('/rtx/'+name+'/enabled',True)
        prefs.set_int('/rtx/directLighting/sampledLighting/samplesPerPixel',2)
        prefs.set_int('/rtx/post/dlss/execMode',2)
    w=World(physics_dt=DT,rendering_dt=.02,stage_units_in_meters=1.,backend='torch',device='cuda:0')
    cell.create(w.stage,args.kind,args.bay,args.render,args.y_mm,args.yaw)
    roots=rig.build(w.stage,control.q0)
    for prim in list(w.stage.Traverse()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
    item=w.scene.add(SingleRigidPrim(prim_path='/Item',name='mic'))
    arms=w.scene.add(Articulation(prim_paths_expr='/World/i.*H',name='arms'))
    w.reset()
    pc=w.get_physics_context()
    val=pc.use_gpu_pipeline
    backend=dict(physics_dt_s=w.get_physics_dt(),render=args.render,rgbd=args.rgbd,device=sm.get_physics_sim_device(),
                 gpu_dynamics=bool(sm.is_gpu_dynamics_enabled()),pipeline=bool(val() if callable(val) else val),
                 broadphase=str(sm.get_broadphase_type()),dof_device=str(arms.get_joint_positions().device),
                 gpu=torch.cuda.get_device_name(0),pid=os.getpid(),angular_damping=.025,object=args.kind,scene=args.bay,
                 angle_roll_deg=0.,initial_y_offset_mm=args.y_mm,initial_yaw_offset_deg=args.yaw)
    check(backend['gpu_dynamics'] and backend['pipeline'] and backend['device'].startswith('cuda') and
        backend['broadphase'].lower()=='gpu' and backend['dof_device']=='cuda:0' and abs(backend['physics_dt_s']-DT)<1e-8,backend)
    print('BACKEND',backend,flush=True)
    write(root/'backend.json',backend)
    rows=[roots.index(x) for x in arms.prim_paths]
    names=[j[0] for j in rig._load(0)[1]]+['jaw0','jaw1']
    cols=[names.index(j) for j in arms.dof_names]
    row_inv=np.argsort(rows)
    col_inv=np.argsort(cols)
    def order(a):return cpu(a)[row_inv][:,col_inv]
    def internal(a):return cuda(a[rows][:,cols])
    from cameras import PairRecorder
    rec=PairRecorder(w,root,False,True)
    trial=Trial(root,spec)
    try:
        run(trial,w,arms,spec['id'],root,order,internal,rec)
    finally:
        rec.close()
    w.stop()

def run(trial,w,arms,case,dest,order,internal,rec):
    limits=np.array([rig.params(i) for i in range(2)])
    maxeff=order(arms.get_max_efforts())
    check(np.allclose(maxeff,limits[:,:,2],rtol=.0001),"initial force limits")
    sensors=PairSensors(w.stage)
    monitor=SurfaceMonitor(sensors)
    sense=sm.get_physics_sim_view().create_rigid_contact_view(['/World/i10H/jaw0','/World/i10H/jaw1','/World/i5H/jaw0','/World/i5H/jaw1'],max_contact_data_count=128)
    path_order=[list(sense.sensor_paths).index(f'/World/{a}/jaw{j}') for a in ('i10H','i5H') for j in [0,1]]
    if len(sense.sensor_paths)!=4:raise RuntimeError(sense.sensor_paths)
    fseq=[];rseq=[];torques=[];forces=[];table_load=[]
    b=rolling.LEVER_M if args.kind=='mic' else 0.
    torque=np.zeros((1,3),dtype='f4')
    force=torque.copy();com=torque.copy()
    rid=torch.zeros(1,device='cuda:0',dtype=torch.int32)
    body=sm.get_physics_sim_view().create_rigid_body_view(['/Item'])
    phys=arms._physics_view
    ids=torch.arange(2,device='cuda:0',dtype=torch.int32)
    info={name:cpu(getattr(body,'get_'+name)()).tolist() for name in ('masses','coms','inertias')}
    print('RESET',case,info,flush=True)
    records=[];pairs={};contacts=[];last=None
    injection=Disturbance(pair)
    demands=[];caps=[]
    actual=maxeff[1,6:].copy()
    for k in range(-89,8294):
        q,v=injection.step(k,trial)
        demands.append(injection.request)
        if injection.event==k:
            print('DISTURBANCE',pair['fault'],k,flush=True)
            if injection.weak:
                reduced=maxeff.copy()
                reduced[1,6:]=injection.cap(maxeff[1,6:])
                arms.set_max_efforts(internal(reduced))
                sensed=order(arms.get_max_efforts())
                check(np.allclose(sensed,reduced,atol=1e-5),'actuator cap')
                actual=sensed[1,6:].copy()
        caps.append(actual.copy())
        phys.set_dof_position_targets(internal(q),ids)
        phys.set_dof_velocity_targets(internal(v),ids)
        torques.append(torque[0].copy());forces.append(force[0].copy())
        if np.any(torque):
            body.apply_forces_and_torques_at_position(cuda(force),cuda(torque),cuda(com),rid,True)
        w.step(render=False)
        tf=cpu(body.get_transforms())[0]
        speed=cpu(body.get_velocities())[0]
        pos=order(phys.get_dof_positions())
        vel=order(phys.get_dof_velocities())
        tactile=np.linalg.norm(cpu(sense.get_net_contact_forces(DT)),axis=1)
        fseq.append(tactile[path_order].reshape(2,2))
        entry={}
        begin=len(monitor.records)
        for contact_key,mag in sensors.read(k):
            key=pairs.setdefault(contact_key,len(pairs))
            entry[key]=entry.get(key,0.)+mag
        # Constitutive response only. No policy or supervisor receives the solver contact IDs.
        load=sum(abs(pt[7])*pt[8] for pt in monitor.records[begin:])/DT
        table_load.append(load)
        if load and b:
            force,torque,com=rolling.wrench(tf,speed,load,DT,b)
        else:
            torque=np.zeros((1,3),dtype='f4');force=torque.copy()
        contacts.append(entry)
        if k%1000==0 or last!=set(entry):
            print('STEP',case,k,tf[:3].round(6),list(entry),flush=True)
            last=set(entry)
        if k>=0 and k%20==0:rec.capture(k)
        trial.observe(k,tf[:3],tf[[6,3,4,5]],speed[:3],speed[3:],pos,vel,q,v,fseq[-1])
        records.append((k,tf[:3],tf[[6,3,4,5]],speed[:3],speed[3:],pos,vel,q.copy(),v.copy()))
    bits=np.zeros((len(records),len(pairs)),dtype=np.uint8)
    mag=np.zeros_like(bits,dtype='f4')
    for i,entry in enumerate(contacts):
        for col,x in entry.items():bits[i,col]=1;mag[i,col]=x
    data={name:np.asarray(a) for name,a in zip(('tick','xyz','quat','lin','ang','q','v','target','rate'),zip(*records))}
    check(np.array_equal(order(arms.get_max_efforts())[1,6:],actual),'unexpected drive change')
    if injection.weak:arms.set_max_efforts(internal(maxeff))
    np.savez_compressed(dest/'physics.npz',**data,demand=np.asarray(demands),receiver_cap_N=np.asarray(caps),touch=bits,impulse_Ns=mag,pairs=np.array(list(pairs)),
        maxeff=maxeff,limits=limits,sensor_paths=np.asarray(sensors.sensors),filter_paths=np.asarray(sensors.filters),
        jaw_paths=np.asarray(sensors.paths),jaw_contacts=np.asarray(sensors.rows).reshape(-1,13),
        jaw_counts=np.asarray(sensors.counts,dtype=np.int32),
        surface_contacts=np.asarray(monitor.records).reshape(-1,10),tactile_N=np.asarray(fseq),
        normal_N=np.asarray(table_load),torque=np.asarray(torques),force=np.asarray(forces))
    meta=dict(source='Isaac Sim',backend='cuda:0',dt=.002,object=args.kind,scene=args.bay,
        case=case,initial_yaw_offset_deg=args.yaw,body=info,initial_y_offset_mm=args.y_mm,rolling_lever_m=b,
        fault_tick=injection.event,**trial.meta(),force_sensor_paths=[sense.sensor_paths[i] for i in path_order])
    write(dest/'episode.json',meta)

try:
    build()
    print("CAMPAIGN_COMPLETE",root,flush=True)
except BaseException:
    traceback.print_exc()
    raise
finally:
    app.close()
