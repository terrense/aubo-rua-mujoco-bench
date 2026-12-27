"""Generate one-skill-at-a-time expert trajectories in MuJoCo. Simulation only."""
import argparse,sys,os,math,json,time
from pathlib import Path
import numpy as np
import mujoco as mj
from cell import ITEMS,BASE,HERE,ARMS,DT,FINGER,OPEN,PICK,GOAL,Z,ik,model_for
from rua import Expert
def plain(a):
    return np.round(a,5).tolist()
class Episode:
    def __init__(self,m,item,route,condition,verbose=False):
        self.m=m
        self.d=d=mj.MjData(m)
        self.item=item
        self.condition=condition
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
        self.q=np.r_[ik(0,self.p[0]),OPEN,OPEN,ik(1,self.p[1]),OPEN,OPEN]
        self.kv=-m.actuator_biasprm[:,2]/m.actuator_gainprm[:,0]
        d.qpos[:16]=self.q
        d.ctrl[:]=self.q
        mj.mj_forward(m,d)
        self.jaws=[[m.geom(a+'_jaw'+str(j)+'_pad').id for j in (0,1)] for a in ARMS]
        self.prop=m.geom('slice0').id
        self.support={m.geom(s).id:s for s in ('cart','table_A','table_B','floor')}
        self.events={}
        self.counts={}
        self.hist=[]
        self.traces=[]
        self.missed=False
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
        aligned=abs(d.qpos[-4])>.98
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
        if self.steps%5==0:
            self.hist.append((d.time,d.qpos.copy(),d.ctrl.copy(),d.qvel.copy(),[int(bothA),int(bothB),{'air':0,'cart':1,'table_A':2,'table_B':3}.get(surf,4),self.stage]))
    def ramp(self,seconds,i=None,pose=None,gap=None):
        n=int(round(seconds/DT))
        targets=np.tile(self.q,(n,1))
        if i is not None:
            t=(np.arange(1,n+1)/n)[:,None]
            t=t**3*(10+t*(-15+6*t))
            if pose is not None:
                pose=np.asarray(pose,dtype=float)
                targets[:,8*i:8*i+6]=ik(i,self.p[i]+(pose-self.p[i])*t)
                self.p[i]=pose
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
    def move(self,i,p,s=None):
        duration=s or max(.42,float(np.linalg.norm(self.p[i]-p))/.24)
        self.ramp(duration,i,pose=p)
    def open(self,i):
        self.ramp(.24,i,gap=OPEN)
        self.wait(.12)
    def up(self,i,z=.248):
        self.move(i,[*self.p[i][:2],Z+z])
    def execute(self,act):
        skill,arm,args=act['skill'],act['arm'],act['args']
        i=int(arm=='i5H')
        r={'status':'completed','skill':skill,'arm':arm}
        if skill=='observe':
            self.wait(.25)
            # The observation adapter substitutes a 1 mm quantised pose sensor for vision.
            self.seen=np.round(self.d.qpos[-7:-4],3)
            if i==1 and ((self.condition=='fault' and args['retry']==0) or self.condition=='persistent'):
                self.seen[1]-=.117
            self.contact=self.seen+np.array([self.dx[i],self.cy[i],0])
            r['estimated_xyz_m']=plain(self.seen)
            r['grasp_xyz_m']=plain(self.contact)
        if skill=='pick':
            tgt=self.contact
            lift=max(tgt[2]+.097,Z+.17)
            self.move(i,[tgt[0],tgt[1],lift])
            self.move(i,tgt,.70)
            self.wait(.08)
            gap=max(.0044,self.width[i]/2+FINGER-.0047)
            self.ramp(.30,i,gap=gap)
            self.wait(.12)
            r['command_gap_mm']=round((gap-FINGER)*2000,1) if gap>=FINGER else 0.
        if skill=='verify_grasp':
            self.wait(.26)
            held=self.counts['grip'+str(i)]*DT>=.10
            r['held']=bool(held)
            if not held:self.missed=True
        if skill=='retreat':
            self.open(i)
            self.up(i)
        if skill in ('present','stage'):
            self.up(i,.204)
            self.move(i,[self.dx[i],self.cy[i],Z+.204])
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
            self.move(i,[GOAL+self.dx[i],self.cy[i],Z+.207])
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
        eid='__'.join([self.objname,self.route,self.condition])
        for k in range(24):
            obs={'last_result':self.prev,'instruction':f'从小车料筐取出{self.item["label"]}，'+('在空中直接交接' if self.route=='direct' else '经桌面 A 放下再抓取')+'，放稳到桌面 B。'}
            act=self.expert.decide(obs)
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
            if self.verbose:print(k+1,t1,act['arm'],act['skill'],self.grip,self.surf,plain(self.d.qpos[-7:-4]),self.events,self.errors[:2],flush=True)
            if act['skill']=='finish':break
        ok=self.expert.outcome=='success'
        record=dict(id=eid,object_id=self.objname,label=self.item['label'],route=self.route,condition=self.condition,
            success=ok,steps=k+1,sim_s=t1,recovered=ok and self.missed,log=f'logs/{eid}.jsonl',
            reason=self.expert.stop_reason,events=self.events.copy(),errors=self.errors,final_xyz_m=plain(self.d.qpos[-7:-4]))
        if output:
            output=Path(output)
            (output/'logs').mkdir(parents=True,exist_ok=True)
            (output/'motion').mkdir(parents=True,exist_ok=True)
            (output/record['log']).write_text(''.join(json.dumps(s,ensure_ascii=False)+'\n' for s in self.traces),encoding='utf8')
            t,q,u,v,c=map(np.asarray,zip(*self.hist))
            np.savez_compressed(output/'motion'/(eid+'.npz'),time=t,qpos=q,ctrl=u,qvel=v,flags=c.astype('uint8'),initial=self.initial)
        return record

def simulate(group):
    item,routes,conditions,folder,verbose=group
    model=model_for(item)
    results=[]
    for route in routes:
        for condition in conditions:
            r=Episode(model,item,route,condition,verbose).run(folder)
            results.append(r)
            print(r['id'],r['success'],r['recovered'],r['events'],r['errors'][:2],flush=True)
    return results
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--item',default='all')
    p.add_argument('--route',default='all',choices=['direct','relay','all'])
    p.add_argument('--condition',default='all',choices=['fault','clean','all'])
    p.add_argument('--out')
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--verbose',action='store_true')
    a=p.parse_args()
    routes=['direct','relay'] if a.route=='all' else [a.route]
    cs=['clean','fault'] if a.condition=='all' else [a.condition]
    jobs=[(item,routes,cs,a.out,a.verbose) for item in ITEMS if a.item=='all' or a.item in item['object_id']]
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

