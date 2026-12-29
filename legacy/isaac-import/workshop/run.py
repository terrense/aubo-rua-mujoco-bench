"""RUA workshop 1.1 skill policy in Isaac Sim 5.1 PhysX GPU.

MuJoCo supplies only the asset schema, kinematic ray query, original skill
programs and independent 19-event judge. No MuJoCo step or payload drive.
"""
import sys,os,argparse,json,time,subprocess,shutil
from pathlib import Path
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent
from inventory import fingerprint
parser=argparse.ArgumentParser()
parser.add_argument('--out',required=True,type=Path)
parser.add_argument('--cpu-python',default=os.environ.get('WORKSHOP_CPU_PYTHON'),
                    help='Python executable in the separate MuJoCo controller environment')
parser.add_argument('--preflight',action='store_true',help='check vendored files and controller, no Kit or GPU')
parser.add_argument('--condition',default='clean',choices=['clean','jam','compound','return_miss'])
parser.add_argument('--render',action='store_true')
parser.add_argument('--quick',action='store_true',help='hardware startup only')
args=parser.parse_args()
if not args.cpu_python:parser.error('Pass --cpu-python or set WORKSHOP_CPU_PYTHON')
cpu_program=shutil.which(args.cpu_python)
if not cpu_program:parser.error('Controller Python executable not found')
cpu_args=[os.path.abspath(cpu_program),'-E','-s','-B','-u','-X','utf8']
cpu_env=dict(os.environ)
preflight=subprocess.check_output([*cpu_args,str(HERE/'preflight.py'),*(['--render'] if args.render else [])],
                                  env=cpu_env)
cpu_config=json.loads(preflight)
ffmpeg=cpu_config.pop('ffmpeg',None)
signature=fingerprint()
if args.preflight:
    print(json.dumps(dict(cpu=cpu_config,checked_files=len(signature)),indent=2))
    raise SystemExit(0)
dest=args.out.resolve()
dest.mkdir(parents=True,exist_ok=False)
sys.argv=sys.argv[:1]
from isaaclab.app import AppLauncher
launcher=AppLauncher(headless=True,device='cuda:0',enable_cameras=args.render)
app=launcher.app
import torch
import numpy as np
from isaacsim.core.api import World
from isaacsim.core.prims import Articulation,SingleRigidPrim
from isaacsim.core.simulation_manager import SimulationManager as sm
sys.path.insert(0,str(HERE))
import struct,platform
import plant,scene,rig
from plant import cpu
write=lambda p,x:(dest/p).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
def gpu(a):return torch.as_tensor(a,dtype=torch.float32,device='cuda:0')

class Model:
    def __init__(self,model):
        self.ngeom=len(model['geom'])
        for name,rows in model.items():
            items=[SimpleNamespace(**{k:np.asarray(v) if type(v)==list else v for k,v in row.items()}) for row in rows]
            named={x.name:x for x in items if x.name}
            setattr(self,name,lambda j,r=items,m=named:m[j] if type(j)==str else r[j])

class Cell:
    def boot(self):
        data=json.loads((dest/'geometry.json').read_bytes())
        self.q=np.asarray(data['q'])
        self.d=SimpleNamespace(qpos=np.asarray(data['qpos']),qvel=np.zeros(30))
        self.m=Model(data['model'])
        self.condition=args.condition
        self.seed=0
        self.ticks=0
        self.world=w=World(physics_dt=.002,rendering_dt=.02,stage_units_in_meters=1.,backend='torch',device='cuda:0')
        roots,names,stat,self.lamps=plant.build(w.stage,self,args.render)
        a=w.scene.add(Articulation(prim_paths_expr='/World/i.*H',name='arms'))
        b=w.scene.add(Articulation(prim_paths_expr='/Line',name='line'))
        item=w.scene.add(SingleRigidPrim(prim_path='/Item',name='payload'))
        w.reset()
        print('RIG',a.prim_paths,a.dof_names,b.dof_names,flush=True)
        pc=w.get_physics_context()
        pipeline=pc.use_gpu_pipeline
        info=dict(gpu=torch.cuda.get_device_name(0),device=sm.get_physics_sim_device(),
                  gpu_dynamics=bool(sm.is_gpu_dynamics_enabled()),pipeline=bool(pipeline() if callable(pipeline) else pipeline),
                  broadphase=str(sm.get_broadphase_type()),dof_device=str(a.get_joint_positions().device),
                  line_device=str(b.get_joint_positions().device),physics_dt_s=w.get_physics_dt(),
                  condition=self.condition,seed=self.seed,render=args.render)
        if not (info['device']==info['line_device']==info['dof_device']=='cuda:0'
                and info['gpu_dynamics'] and info['pipeline'] and info['broadphase'].lower()=='gpu'):
            raise RuntimeError(info)
        info['sha256']=signature
        info.update(cpu=cpu_config,quick=args.quick,track='historical_workshop_1_1',
                    torch_version=torch.__version__,numpy_version=np.__version__)
        info.update(physics='Isaac Sim 5.1 / PhysX GPU',host=platform.platform(),arm_order=a.dof_names,
                    line_order=b.dof_names,arm_effort=cpu(a.get_max_efforts()).tolist(),
                    camera_hz=10 if args.render else 0)
        write('backend.json',info)
        self.a=a._physics_view
        self.b=b._physics_view
        sim=sm.get_physics_sim_view()

        self.body=sim.create_rigid_body_view(['/Item'])
        self.sensors=plant.Sensors(w.stage,stat,sim,self)
        write('ids.json',dict(sensors=self.sensors.names,filters=self.sensors.filters,
                            geom=[self.m.geom(i).name for i in range(self.m.ngeom)]))
        joint=[j[0] for j in rig._load(0)[1]]+['jaw0','jaw1']
        self.order=np.array([roots.index(n)*8+joint.index(j) for n in a.prim_paths for j in a.dof_names]+
                            [16+names.index(n) for n in b.dof_names])
        if sorted(self.order)!=list(range(24)):raise ValueError('wrong ordering')
        self.inv=np.argsort(self.order)
        self.ia=torch.arange(2,device='cuda:0',dtype=torch.int32)
        self.ib=self.ia[:1]



        self.video=None
        if args.render:
            from record import Recorder
            self.video=Recorder(w,self.lamps,dest,ffmpeg)
        self.start=time.perf_counter()
        print('BACKEND',info,flush=True)

    def tick(self,payload):
        pos,vel=payload[:20],payload[20:40]
        self.direction, self.blink=payload[40:]
        d=self.d
        targets=gpu(np.pad(np.stack([pos,vel]),((0,0),(0,4)))[:,self.order].copy())
        self.a.set_dof_position_targets(targets[0,:16].view(2,8),self.ia)
        self.a.set_dof_velocity_targets(targets[1,:16].view(2,8),self.ia)
        self.b.set_dof_position_targets(targets[0,16:].view(1,8),self.ib)
        self.b.set_dof_velocity_targets(targets[1,16:].view(1,8),self.ib)
        self.world.step(render=False)
        self.ticks+=1
        d.time=self.ticks*.002
        obs=self.sensors.sample([self.a.get_dof_positions(),self.b.get_dof_positions(),
                  self.a.get_dof_velocities(),self.b.get_dof_velocities(),self.body.get_transforms(),self.body.get_velocities()])
        d.qpos[:24]=obs[self.inv]
        d.qvel[:24]=obs[24+self.inv]
        d.qpos[-7:]=obs[[48,49,50,54,51,52,53]]
        d.qvel[-6:]=obs[-6:]


        pairs=self.sensors.read(self.ticks,d.qpos)
        if self.ticks%1000==0 or self.ticks in (1,80):
            print('TICK',self.ticks,round(time.perf_counter()-self.start,1),d.qpos[-7:-4].round(5),
                  d.qpos[16:24].round(5),pairs,flush=True)
        if self.video:self.video.capture(self)
        return np.concatenate([d.qpos,d.qvel]).astype('<f8').tobytes()+struct.pack('<H',len(pairs))+np.array(pairs,dtype='<i2').tobytes()

def main():
    command=[*cpu_args,str(HERE/'controller.py'),
             str(dest),args.condition,str(int(args.quick))]
    with subprocess.Popen(command,env=cpu_env,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as c:
        s=Cell()
        try:
            if c.stdout.read(1)!=b'G':raise RuntimeError('No workshop geometry')
            s.boot()
            while True:
                code=c.stdout.read(1)
                if code==b'E':break
                if code!=b'S':raise RuntimeError('Controller failed to produce command')
                payload=np.frombuffer(c.stdout.read(42*8),dtype='<f8')
                c.stdin.write(s.tick(payload));c.stdin.flush()
            if c.wait(timeout=30):raise RuntimeError('Incomplete workshop evidence')
            if fingerprint()!=signature:raise RuntimeError('Code/assets changed during simulation')
            np.save(dest/'contacts.npy',np.asarray(s.sensors.rows,dtype=float).reshape(-1,20))
            if s.video:s.video.close()
            s.world.stop()
        finally:
            if c.poll() is None:c.terminate()
try:
    main()
    print('BELT_DONE',flush=True)
except BaseException:
    traceback.print_exc()
    raise
finally:
    app.close()

