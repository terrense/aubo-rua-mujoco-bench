"""Generate one-skill-at-a-time expert trajectories in MuJoCo. Simulation only."""
import argparse,sys,os,math,json,time
from pathlib import Path
import numpy as np
import mujoco as mj
from oldcell import ITEMS,ARMS,DT,FINGER,OPEN,PICK,GOAL,Z,ik,model_for
from base_expert import Expert

CONDITIONS=('clean','miss','occluded','uncertain')
SEEDS=(0,1,2)

def sample_pose(item,seed):
    """Only seed and object ID change the reset, never route or condition."""
    rng=np.random.default_rng([seed,int(item['object_id'].split('_')[0])])
    return np.array([PICK,0,0])+rng.uniform(-1,1,3)*[.026,.035,24.]

def yaw_deg(quat):
    w,x,y,z=quat
    return math.degrees(math.atan2(2*(w*z+x*y),1-2*(z*z+y*y)))

def plain(a):
    return np.round(a,5).tolist()
class Episode:
    def __init__(self,m,item,route,condition,seed=0,verbose=False):
        self.m=m
        self.d=d=mj.MjData(m)
        self.item=item
        self.condition=condition
        self.seed=seed
        self.camera='overhead'
        self.symptom=None
        self.route=route
        self.verbose=verbose
        self.objname=item['object_id']
        self.height=item['extents'][2]
        self.center_z=Z+self.height*.5
        length=item['extents'][0]
        self.dx=[-.24*length,.24*length]
        self.width=[item['sections'][j][0] for j in [1,3]]
        self.cy=[item['sections'][j][1] for j in [1,3]]
        self.start=[np.array([PICK+self.dx[0],0,Z+.248]),np.array([GOAL-.05,0,Z+.238])]
        self.p=[v.copy() for v in self.start]
        self.angle=[0.,0.]
        self.q=np.r_[ik(0,self.p[0]),OPEN,OPEN,ik(1,self.p[1]),OPEN,OPEN]
        self.kv=-m.actuator_biasprm[:,2]/m.actuator_gainprm[:,0]
        d.qpos[:16]=self.q
        x,y,theta=sample_pose(item,seed)
        a=math.radians(theta)/2
        d.qpos[-7:-5]=x,y
        d.qpos[-4:]=math.cos(a),0.,0.,math.sin(a)
        d.ctrl[:]=self.q
        mj.mj_forward(m,d)
        self.jaws=[[m.geom(a+'_jaw'+str(j)+'_pad').id for j in (0,1)] for a in ARMS]
        self.prop=m.geom('slice0').id
        self.support={m.geom(s).id:s for s in ('cart','table_A','table_B','floor')}
        self.events={}
        self.counts={}
        self.hist=[]
        self.traces=[]
        self.errors=[]
        self.steps=0
        self.prev=None
        self.expert=Expert(route,self.objname)
        self.sequence=['giver','both','receiver','placed'] if route=='direct' else ['giver','on_A','receiver','placed']
        self.stage=0
        self.done=False
        self.overlap=False
        self.direct_touch=False
        self.last_physical='running'
        self.wait(.18)
        self.initial=plain(d.qpos)
        self.initial_pose=[round(float(d.qpos[-7]),7),round(float(d.qpos[-6]),7),round(yaw_deg(d.qpos[-4:]),5)]
    def error(self,reason):
        if reason not in self.errors:self.errors.append(reason)
    def sensor(self):
        m,d=self.m,self.d
        touches=set()
        for a,b in d.contact.geom:
            if a>=self.prop:touches.add(b)
            elif b>=self.prop:touches.add(a)
            elif a!=b:
                self.error('other contact: '+(m.geom(a).name or m.body(m.geom_bodyid[a]).name)+' / '+(m.geom(b).name or m.body(m.geom_bodyid[b]).name))
        ga,gb=self.jaws
        bothA=ga[0] in touches and ga[1] in touches
        bothB=gb[0] in touches and gb[1] in touches
        a=bothA or ga[0] in touches or ga[1] in touches
        b=bothB or gb[0] in touches or gb[1] in touches
        surf=next((self.support[t] for t in touches if t in self.support),'air')
        self.grip=(bothA,bothB)
        self.touch=(a,b)
        self.surf=surf
        xyz=d.qpos[-7:-4]
        if xyz[2]<Z-.06:self.error('object dropped')
        high=surf=='air' and xyz[2]>self.center_z+.035
        quiet=np.dot(d.qvel[-6:-3],d.qvel[-6:-3])<.015**2 and np.dot(d.qvel[-3:],d.qvel[-3:])<.13**2
        self.quiet=bool(quiet)
        inB=abs(xyz[0]-GOAL)<.026 and abs(xyz[1])<.022 and abs(xyz[2]-self.center_z)<.006
        # The target orientation is the identity. Require total error below 3 degrees.
        aligned=abs(d.qpos[-4])>.999657325
        valid=surf=='table_B' and not a and not b and quiet and inB and aligned
        self.final=bool(valid)
        checks={'grip0':bothA,'grip1':bothB,'giver':bothA and not b and high,
                'both':bothA and bothB and high,'receiver':bothB and not a and high,
                'on_A':surf=='table_A' and not a and not b and quiet and abs(xyz[0])<.034 and abs(xyz[1])<.024,
                'placed':valid}
        for k,v in checks.items():self.counts[k]=self.counts.get(k,0)+1 if v else 0
        if bothA and bothB:self.overlap=True
        if self.route=='relay' and self.overlap:self.error('unexpected common hold')
        if self.stage:
            if self.route=='direct' and surf not in ('air','table_B'):
                self.error('intermediate support')
            if self.route=='direct' and self.stage<=2 and not (a or b):
                self.error('loss during transfer')
            if self.route=='relay' and self.stage==1 and surf not in ('air','table_A'):
                self.error('wrong first support')
            if self.stage>=3 and surf not in ('air','table_B'):
                self.error('wrong final support')
        if self.stage<len(self.sequence):
            k=self.sequence[self.stage]
            if self.counts[k]*DT>={'giver':.10,'both':.08,'receiver':.10,'on_A':.24,'placed':.50}[k]:
                self.events[k]=round(d.time,3)
                self.stage+=1
        if self.steps%10==0:
            self.hist.append((d.time,d.qpos.copy(),d.ctrl.copy(),d.qvel.copy(),[int(bothA),int(bothB),{'air':0,'cart':1,'table_A':2,'table_B':3}.get(surf,4),self.stage]))
    def ramp(self,seconds,i=None,pose=None,gap=None,angle=None):
        n=int(round(seconds/DT))
        targets=np.tile(self.q,(n,1))
        if i is not None:
            t=(np.arange(1,n+1)/n)[:,None]
            t=t**3*(10+t*(-15+6*t))
            if pose is not None:
                pose=np.asarray(pose,dtype=float)
                if angle is None:angle=self.angle[i]
                angles=self.angle[i]+(angle-self.angle[i])*t[:,0]
                targets[:,8*i:8*i+6]=ik(i,self.p[i]+(pose-self.p[i])*t,angles)
                self.p[i]=pose
                self.angle[i]=angle
            if gap is not None:
                targets[:,8*i+6:8*i+8]+=t*(gap-self.q[8*i+6])
            vel=np.diff(targets,axis=0,prepend=self.q[None,:])/DT
            self.q=targets[-1].copy()
            targets+=vel*self.kv
        for row in targets:
            self.d.ctrl[:]=row
            mj.mj_step(self.m,self.d)
            self.steps+=1
            self.sensor()
    def wait(self,s):self.ramp(s)
    def move(self,i,p,s=None,angle=None):
        turn=0 if angle is None else abs(angle-self.angle[i])
        duration=s or max(.42,float(np.linalg.norm(self.p[i]-p))/.24,turn/.65)
        self.ramp(duration,i,pose=p,angle=angle)
    def open(self,i):
        self.ramp(.24,i,gap=OPEN)
        self.wait(.12)
    def up(self,i,z=.248):
        self.move(i,[*self.p[i][:2],Z+z])
    def detect(self,i,args,r):
        """Quantised simulated pose sensor. No RGB detector or depth reconstruction."""
        if args["camera"]!=self.camera:raise ValueError('camera selection mismatch')
        self.wait(.25)
        self.contact=None
        cam=self.d.camera(self.camera)
        # Enforce the selected physical camera's frustum. Injected occlusion is
        # a masked detection channel, not a physical obstacle or an RGB render.
        x,y,z=cam.xmat.reshape(3,3).T @ (self.d.qpos[-7:-4]-cam.xpos)
        v=-z*math.tan(math.radians(self.m.camera(self.camera).fovy[0]/2))
        visible=(abs(y)<v and abs(x)<v*16/9)
        if self.condition=='occluded' and i==1 and self.camera=='overhead':
            visible=False
        r.update(camera=self.camera,visible=bool(visible))
        if not visible:
            self.symptom="当前相机未检测到目标"
            return
        seen=np.round(self.d.qpos[-7:-4],3)
        if self.condition=='miss' and i==1 and args['retry']==0:
            seen[1]-=.117
        yaw=round(yaw_deg(self.d.qpos[-4:]),1)
        self.grasp_angle=math.radians(yaw)
        c,s=math.cos(self.grasp_angle),math.sin(self.grasp_angle)
        self.contact=seen+np.array([c*self.dx[i]-s*self.cy[i],s*self.dx[i]+c*self.cy[i],0])
        r.update(estimated_xyz_m=plain(seen),estimated_yaw_deg=yaw,grasp_xyz_m=plain(self.contact))
    def execute(self,act):
        skill,arm,args=act['skill'],act['arm'],act['args']
        i=int(arm=='i5H')
        r={'status':'completed','skill':skill,'arm':arm}
        if skill=='observe':
            self.detect(i,args,r)
        if skill=='switch_view':
            self.wait(.18)
            self.camera=args['camera']
            r.update(camera=self.camera)
        if skill=='pick':
            tgt=self.contact
            if tgt is None:raise ValueError('no target')
            lift=max(tgt[2]+.097,Z+.17)
            self.move(i,[tgt[0],tgt[1],lift],angle=self.grasp_angle)
            self.move(i,tgt,.70)
            self.wait(.08)
            gap=max(.0044,self.width[i]/2+FINGER-.0047)
            self.ramp(.30,i,gap=gap)
            self.wait(.12)
            if self.condition=='uncertain' and i==1 and args['retry']==0:
                r['status']='unknown'
                self.symptom="夹爪闭合回执超时"
            else:
                r['command_gap_mm']=round((gap-FINGER)*2000,1) if gap>=FINGER else 0.
        if skill=='query_gripper':
            self.wait(.12)
            r['two_fingers']=bool(self.grip[i])
            r['opening_mm']=round(float((sum(self.d.qpos[8*i+6:8*i+8])-2*FINGER)*1000),2)
        if skill=='verify_grasp':
            self.wait(.26)
            held=self.counts['grip'+str(i)]*DT>=.10
            r['held']=bool(held)
            if not held:self.symptom="双指未持稳物体，核验抓空"
        if skill=='retreat':
            self.open(i)
            self.up(i)
        if skill in ('present','stage'):
            self.up(i,.204)
            self.move(i,[self.dx[i],self.cy[i],Z+.204],angle=0.)
            if skill=='present':
                self.move(i,[self.dx[i],self.cy[i],self.center_z+.122],.5)
                self.wait(.22)
            else:
                self.move(i,[self.dx[i],self.cy[i],self.center_z],1.)
                self.wait(.12)
                self.open(i)
                self.up(i)
                self.move(i,self.start[i])
        if skill=='release':
            self.open(i)
            self.up(i,.258)
            self.move(i,self.start[i])
        if skill=='deliver':
            self.up(i,.207)
            self.move(i,[GOAL+self.dx[i],self.cy[i],Z+.207],angle=0.)
            self.move(i,[GOAL+self.dx[i],self.cy[i],self.center_z],1.0)
            self.wait(.14)
            self.open(i)
            self.up(i)
            self.wait(.32)
        if skill=='verify_delivery':
            self.wait(.62)
            r['success']=bool(self.stage==4 and self.counts['placed']*DT>=.50 and not self.errors)
        if skill=='finish':
            r.update({'outcome':args['outcome']})
        return r
    def run(self,output=None):
        eid='__'.join([self.objname,self.route,self.condition,f's{self.seed}'])
        for k in range(24):
            obs={'last_result':self.prev,'instruction':f'从小车料筐取出{self.item["label"]}，'+('在空中直接交接' if self.route=='direct' else '经桌面 A 放下再抓取')+'，放稳到桌面 B。'}
            act=self.expert.decide(obs)
            self.symptom=None
            t0=round(self.d.time,3)
            try:r=self.execute(act)
            except ValueError as ex:
                r={'status':'failed','message':str(ex)}
                self.error(str(ex))
            t1=round(self.d.time,3)
            self.prev=r
            evidence=dict(xyz_m=plain(self.d.qpos[-7:-4]),surface=self.surf,two_fingers=list(self.grip),events=self.events.copy(),
                          errors=self.errors.copy(),jaw_m=plain(self.d.qpos[[6,7,14,15]]))
            self.traces.append(dict(step=k+1,t0=t0,t1=t1,observation=obs,action=act,result=r,evidence=evidence))
            if self.symptom:self.traces[-1]['symptom']=self.symptom
            if self.verbose:print(k+1,t1,act['arm'],act['skill'],self.grip,self.surf,plain(self.d.qpos[-7:-4]),self.events,self.errors[:2],flush=True)
            if act['skill']=='finish':break
        ok=self.expert.outcome=='success'
        triggered,recovery=self.recovery()
        record=dict(id=eid,object_id=self.objname,label=self.item['label'],route=self.route,condition=self.condition,
            success=ok,steps=k+1,sim_s=t1,recovered=bool(ok and triggered and recovery),log=f'logs/{eid}.jsonl',
            seed=self.seed,initial_pose=self.initial_pose,triggered=triggered,recovery=recovery,
            final_yaw_deg=round(yaw_deg(self.d.qpos[-4:]),5),
            reason=self.expert.stop_reason,events=self.events.copy(),errors=self.errors,final_xyz_m=plain(self.d.qpos[-7:-4]))
        if output:
            output=Path(output)
            (output/'logs').mkdir(parents=True,exist_ok=True)
            (output/'motion').mkdir(parents=True,exist_ok=True)
            (output/record['log']).write_text(''.join(json.dumps(s,ensure_ascii=False)+'\n' for s in self.traces),encoding='utf8')
            t,q,u,v,c=map(np.asarray,zip(*self.hist))
            np.savez_compressed(output/'motion'/(eid+'.npz'),time=t,qpos=q,ctrl=u,qvel=v,flags=c.astype('uint8'),initial=self.initial)
        return record
    def recovery(self):
        """Post-hoc only: require the symptom, the expected action sequence and held=True."""
        paths={
            'miss':('verify_grasp',['retreat','observe','pick','verify_grasp'],'张开撤离、重新定位、再次抓取并验稳'),
            'occluded':('observe',['switch_view','observe','pick','verify_grasp'],'切换斜视相机、重新检测、抓取并验稳'),
            'uncertain':('pick',['query_gripper','verify_grasp'],'独立查询夹爪开度和接触、核验持稳，无重复抓取'),
        }
        if self.condition not in paths:return False,''
        symptom,skills,desc=paths[self.condition]
        for j,e in enumerate(self.traces[:-1]):
            if 'symptom' not in e or e['action']['arm']!='i5H' or e['action']['skill']!=symptom:continue
            after=self.traces[j+1:j+1+len(skills)]
            if ([a['action']['skill'] for a in after]==skills and
                all(a['action']['arm']=='i5H' and a['result']['status']=='completed' for a in after) and
                after[-1]['result'].get('held') is True):
                return True,desc
            return True,''
        return False,''

def simulate(group):
    item,routes,conditions,seeds,folder,verbose=group
    model=model_for(item)
    results=[]
    for route in routes:
        for seed in seeds:
            for condition in conditions:
                r=Episode(model,item,route,condition,seed,verbose).run(folder)
                results.append(r)
                print(r['id'],r['success'],r['recovered'],r['events'],r['errors'][:2],flush=True)
    return results
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--item',default='all')
    p.add_argument('--route',default='all',choices=['direct','relay','all'])
    p.add_argument('--condition',default='all',choices=[*CONDITIONS,'all'])
    p.add_argument('--seed',default='all',help='default all = 0, 1, 2')
    p.add_argument('--out')
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--verbose',action='store_true')
    a=p.parse_args()
    routes=['direct','relay'] if a.route=='all' else [a.route]
    cs=CONDITIONS if a.condition=='all' else [a.condition]
    seeds=SEEDS if a.seed=='all' else [int(a.seed)]
    jobs=[(item,routes,cs,seeds,a.out,a.verbose) for item in ITEMS if a.item=='all' or a.item in item['object_id']]
    if not jobs:p.error('unknown item')
    if a.out and (Path(a.out)/'results.json').exists():p.error('choose a fresh results folder')
    if a.jobs>1:
        import concurrent.futures as cf
        with cf.ProcessPoolExecutor(max_workers=a.jobs) as pool:groups=list(pool.map(simulate,jobs))
    else:groups=list(map(simulate,jobs))
    result=sum(groups,[])
    if a.out:(Path(a.out)/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print('Passed:',sum(r['success'] for r in result),'/',len(result))
if __name__=='__main__':main()

