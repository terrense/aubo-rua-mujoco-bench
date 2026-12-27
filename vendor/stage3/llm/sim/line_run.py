"""Conveyor episodes with real contacts, rail cart, pushbuttons and moving carrier."""
from line_cell import *
from line_expert import LineExpert,A,B,S,C
import argparse
import concurrent.futures as cf

CS=['clean','parking','start_miss','stop_miss','camera','jam']
def rnd(x):return np.round(x,6).tolist()
def flat_yaw(q):
    w,x,y,z=q
    return float(math.atan2(2*(w*z+x*y),1-2*(y*y+z*z)))
def sample(item,seed):
    return np.random.default_rng([seed,int(item['object_id'][:3])]).uniform(-1,1,3)*[.026,.035,24.]
class Line:
    def __init__(self,m,item,seed,condition,verbose=False):
        self.m=m
        self.d=d=mj.MjData(m)
        self.item=item
        self.id=item['object_id']
        self.verbose=verbose
        self.seed=seed
        self.condition=condition
        self.expert=LineExpert(self.id)
        self.h=item['extents'][2]/2
        self.dx=np.array([-.24,.24])*item['extents'][0]
        self.sw=[item['sections'][i][0] for i in (1,3)]
        self.cy=[item['sections'][i][1] for i in (1,3)]
        self.p=[np.array([PICK-.06,CARTY,.858,0.]),np.array([*BTN[1][:2],BTN[1][2]+.113,0.])]
        self.q=np.r_[ik(0,self.p[0][:3]),OPEN,OPEN,ik(1,self.p[1][:3]),.006,.006,0.,0.]
        d.ctrl[:]=self.q
        d.qpos[:18]=self.q
        x,y,angle=sample(item,seed)
        self.initial_pose=rnd(np.array([START+x,CARTY+y,angle]))
        half=np.deg2rad(angle)*.5
        d.qpos[-7:]=[START+x,CARTY+y,CARTZ+self.h+.0004,np.cos(half),0,0,np.sin(half)]
        mj.mj_forward(m,d)
        self.kv=-m.actuator_biasprm[:,2]/m.actuator_gainprm[:,0]
        self.pad=[[m.geom(a+'_jaw'+str(j)+'_pad').id for j in (0,1)] for a in ARMS]
        self.cap=[m.geom('cap'+str(i)).id for i in range(2)]
        self.prop=m.geom('slice0').id
        self.support={m.geom(k).id:n for n,k in enumerate(('air','cart','tray','table_B','floor')) if n}
        self.leading=m.geom('rim_x1').id
        self.cam=m.cam('global_cam').id
        self.beam=np.zeros(1,np.int32)
        self.events={}
        self.errors=[]
        self.count=[0,0,0,0]
        self.hist=[]
        self.log=[]
        self.presses=[0,0]
        self.armed=[True,True]
        self.running=False
        self.travel=0.
        self.ticks=0
        self.drive_start=None
        self.signal=False
        self.cam_time=None
        self.block_start=None
        self.ready=False
        self.unloaded=False
        self.safe=False
        self.wait(.16)
    def stamp(self,k):self.events.setdefault(k,round(self.d.time,3))
    def error(self,s):
        if s not in self.errors:self.errors.append(s)
    def mm(self):
        return round(float(TRAY+self.d.qpos[17]),5)
    def parked(self):
        d=self.d
        margin=min(.291-.240-abs(START+d.qpos[16]-PICK),.258-.212)
        return bool(margin>=0 and abs(d.qvel[16])<.005),round(float(margin),5)
    def camera_hits(self,x):
        # Pinhole camera samples a row at the top of the orange leading rim.
        # The first surface hit at this pixel must be that rim, not the payload.
        d=self.d
        origin=d.cam_xpos[self.cam]
        v=np.array([x,0.,TZ+.038])-origin
        R=d.cam_xmat[self.cam].reshape(3,3)
        z=-(R[:,2]@v)
        if z<=0 or abs(R[:,0]@v)>z*math.tan(math.radians(26)):return False
        mj.mj_ray(self.m,d,origin,v/np.linalg.norm(v),None,1,-1,self.beam)
        return bool(self.beam[0]==self.leading)
    def sense(self):
        m,d=self.m,self.d
        touches=set()
        current=[False,False]
        for a,b in d.contact.geom:
            if a>=self.prop:touches.add(b)
            elif b>=self.prop:touches.add(a)
            elif a in self.cap or b in self.cap:
                idx=self.cap.index(a if a in self.cap else b)
                if (a in self.pad[idx] or b in self.pad[idx]):current[idx]=True
                else:self.error('wrong button contact')
            else:self.error('collision: '+(m.geom(a).name or m.body(m.geom_bodyid[a]).name)+' / '+(m.geom(b).name or m.body(m.geom_bodyid[b]).name))
        for i in (0,1):
            depth=d.qpos[18+i]
            if depth<.001 and not current[i]:self.armed[i]=True
            if self.armed[i] and current[i] and depth>=.004:
                self.armed[i]=False
                self.running=not self.running
                self.presses[i]+=1
                self.stamp(('left' if not i else 'right')+'_toggle_'+str(self.presses[i]))
                if self.running:
                    self.drive_start=d.time
                    if not self.unloaded:self.error('start before load')
                else:self.stamp('drive_off')
        g0,g1=self.pad
        ga,gb=g0[0] in touches and g0[1] in touches,g1[0] in touches and g1[1] in touches
        self.grip=[ga,gb]
        self.surf=next((self.support[c] for c in touches if c in self.support),0)
        self.touch=any(p in touches for p in (*g0,*g1))
        x,y,z=d.qpos[-7:-4]
        if z<CARTZ-.045:self.error('object dropped')
        if ga and not self.ready:self.error('pick before parking verified')
        if gb and not self.safe:self.error('receiver reached before safe stop')
        if ga and z>CARTZ+self.h+.045 and self.surf==0:self.stamp('lift_cart')
        if gb and z>TZ+self.h+.045 and self.surf==0:self.stamp('lift_tray')
        if self.running and self.touch:self.error('motion with hand in tray')
        if self.running and self.ticks%5==0:
            if self.cam_time is None and self.camera_hits(.424):
                self.stamp('camera_seen')
                self.cam_time=d.time
                if self.condition!='camera':
                    self.signal=True
                    self.stamp('signal')
        quiet=(d.qvel[-6:-3]@d.qvel[-6:-3]<.015**2 and d.qvel[-3:]@d.qvel[-3:]<.13**2)
        align=abs(d.qpos[-4])>math.cos(math.radians(3)/2)
        load=self.surf==2 and not self.touch and quiet and abs(x-TRAY-d.qpos[17])<.020 and abs(y)<.021 and align
        placed=self.surf==3 and not self.touch and quiet and abs(x-GOAL)<.026 and abs(y)<.022 and abs(z-Z-self.h)<.006 and align
        if self.surf==2 and x>WALL+.035+self.item['extents'][0]*.5:self.stamp('through')
        for i,test in enumerate((ga,gb,load,placed)):
            self.count[i]=(self.count[i]+1 if test else 0)
        if self.count[3]>=250:self.stamp('placed')
        if self.ticks%10==0:
            self.hist.append((d.time,d.qpos.copy(),d.qvel.copy(),d.ctrl.copy(),
                              [int(ga),int(gb),self.surf,int(self.running),*self.presses,int(self.signal)]))
    def tick(self):
        if self.running:
            if self.condition=='jam' and self.travel>=.155:
                if self.block_start is None:self.block_start=self.d.time
            else:self.travel=min(.647,self.travel+SPEED*DT)
        self.d.ctrl[17]=self.travel
        mj.mj_step(self.m,self.d)
        self.ticks+=1
        self.sense()
    def wait(self,t):
        for _ in range(round(t/DT)):self.tick()
    def ramp(self,i,t,pose=None,gap=None):
        n=round(t/DT)
        alpha=np.arange(1,n+1)[:,None]/n
        alpha=alpha**3*(10+alpha*(-15+6*alpha))
        sl=slice(i*8,i*8+8)
        q=self.q[sl]
        target=np.tile(q,(n,1))
        if pose is not None:
            p=self.p[i]+(np.asarray(pose)-self.p[i])*alpha
            target[:,:6]=ik(i,p[:,:3],p[:,3])
            self.p[i]=p[-1].copy()
        if gap is not None:target[:,6:]+=alpha*(gap-q[6:])
        dq=np.diff(target,axis=0,prepend=q[None,:])/DT
        self.q[sl]=target[-1]
        for u in target+dq*self.kv[sl]:
            self.d.ctrl[sl]=u
            self.tick()
    def move(self,i,pose,t=None):
        if t is None:t=max(.4,np.linalg.norm(self.p[i][:3]-pose[:3])/.32,abs(pose[3]-self.p[i][3])/.9)
        self.ramp(i,float(t),pose)
    def up(self,i,z,t=None):
        self.move(i,[*self.p[i][:2],z,self.p[i][3]],t)
    def open(self,i):
        self.ramp(i,.23,gap=OPEN)
        self.wait(.09)
    def dock(self,delta,dur):
        n=round(dur/DT)
        u=np.arange(1,n+1)/n
        goal=self.q[16]+delta*u**3*(10+u*(-15+6*u))
        cmd=goal+np.diff(goal,prepend=self.q[16])/DT*self.kv[16]
        self.q[16]=goal[-1]
        for a in cmd:
            self.d.ctrl[16]=a
            self.tick()
        self.wait(.25)
    def press(self,i):
        x,y,z=BTN[i]
        if i==0 and self.attempt[0]==0:
            self.ramp(0,.21,gap=.006)
            self.move(i,[x,y,z+.113,0])
        self.attempt[i]+=1
        short=self.condition==('start_miss','stop_miss')[i] and self.attempt[i]==1
        self.move(i,[x,y,z+(.022 if short else -.006),0],.29)
        self.wait(.082)
        depth=float(self.d.qpos[18+i])
        self.move(i,[x,y,z+.113,0],.29)
        self.wait(.08)
        return round(1000*depth,2)
    def status(self,i):
        self.wait(.10)
        d=self.d
        v=float(d.qvel[17])
        return dict(green=self.running,stopped=abs(v)<.004,moving=v>.041,speed_mps=round(v,4),reset=self.armed[i])
    def perform(self,a):
        k,arm=a['skill'],a['arm']
        i=int(arm==B)
        d=self.d
        r=dict(arm=arm,skill=k,status='completed')
        if k=='dock':
            self.dock(PICK-START-(.105 if self.condition=='parking' else 0),2.65)
        elif k=='check_dock':
            self.wait(.12)
            self.ready,margin=self.parked()
            r.update(ready=self.ready,margin_m=margin,correction_m=round(float(PICK-START-d.qpos[16]),6))
            if self.ready:self.stamp('parked')
            else:self.issue='车尾越过蓝框边线，禁止俯身'
        elif k=='repark':self.dock(a['args']['correction_m'],1.06)
        elif k=='observe':
            self.wait(.18)
            if (i==0 and not self.ready) or (i==1 and not self.safe):raise ValueError('interlock')
            pos=np.round(d.qpos[-7:-4],3)
            angle=round(flat_yaw(d.qpos[-4:]),4)
            c,s=np.cos(angle),np.sin(angle)
            self.contact=np.r_[pos+[c*self.dx[i]-s*self.cy[i],s*self.dx[i]+c*self.cy[i],0],angle]
            r.update(estimated_xyz_m=rnd(pos),yaw_deg=round(float(np.degrees(angle)),2),grasp_xyz_m=rnd(self.contact[:3]))
        elif k=='pick':
            if i:self.open(i)
            self.move(i,[*self.contact[:2],(.878 if i else .662),self.contact[3]])
            self.move(i,self.contact,.79)
            self.wait(.09)
            gap=max(.0044,self.sw[i]/2+FINGER-.0047)
            self.ramp(i,.31,gap=gap)
            self.wait(.13)
            r.update(command_gap_mm=round(2000*(gap-FINGER),1))
        elif k=='verify_grasp':
            self.wait(.21)
            r['held']=self.count[i]>=50
        elif k in ('load','deliver'):
            destx,destz=(TRAY,TZ) if not i else (GOAL,Z)
            self.up(i,.883)
            self.move(i,[destx+self.dx[i],self.cy[i],.883,0.])
            self.move(i,[destx+self.dx[i],self.cy[i],destz+self.h,0.],1.01)
            self.wait(.12)
            self.open(i)
            self.up(i,.89)
            self.wait(.18)
        elif k=='check_load':
            self.wait(.25)
            self.unloaded=self.count[2]>=120
            r.update(loaded=self.unloaded)
            if self.unloaded:self.stamp('loaded')
        elif k in ('press_start','press_stop'):
            r.update(stroke_mm=self.press(i))
        elif k=='check_run':
            r.update(self.status(0))
            if not self.running:self.issue='按压动作完成，但双灯仍黄且带速为零'
        elif k=='watch':
            # Triggered by optical gate, timeout by odometry, stall by measured lack of motion.
            start=d.time
            while not self.signal and d.time-start<6.7 and self.mm()<.277:
                self.wait(.02)
                if d.time-start>.29 and abs(d.qvel[17])<.002:break
            stalled=abs(float(d.qvel[17]))<.002
            r.update(signal=self.signal,stalled=stalled,belt_mps=round(float(d.qvel[17]),4))
            if not self.signal:self.issue='绿灯亮但编码器停滞' if stalled else '到位通知超时，编码器显示带仍在运行'
        elif k=='query_camera':
            self.wait(.082)
            found=any(self.camera_hits(x) for x in np.arange(.41,.584,.004))
            if found:self.stamp('camera_query')
            r.update(in_zone=bool(found))
        elif k=='check_stop':
            state=self.status(1)
            valid=.253<self.mm()<.405
            self.safe=bool(valid and state['stopped'] and not self.running)
            r.update(**state,in_zone=valid)
            if self.safe:self.stamp('safe_stop')
            if self.running:self.issue='按压后绿灯仍亮，未确认停带'
        elif k=='verify_delivery':
            self.wait(.56)
            order=['parked','lift_cart','loaded','left_toggle_1','through','right_toggle_1','safe_stop','lift_tray','placed']
            times=[self.events.get(key,-1) for key in order]
            ok=times[0]>=0 and all(v>=u for u,v in zip(times,times[1:]))
            ok=ok and ('signal' in self.events or 'camera_query' in self.events)
            r.update(success=bool(ok and self.presses==[1,1] and self.count[3]>=250 and not self.errors and not self.running))
        elif k=='finish':r.update(outcome=a['args']['outcome'])
        return r
    def run(self,out=None):
        self.attempt=[0,0]
        prev=None
        for idx in range(35):
            obs=dict(instruction='停车入框，i10H 将'+self.item['label']+'放入左侧输送盒，按键送过隔墙，i5H 收到到位信号并按停后取出，交付到桌面 B。',last_result=prev)
            act=self.expert.decide(obs)
            t=round(self.d.time,3)
            self.issue=None
            try:r=self.perform(act)
            except ValueError as exc:
                self.error(str(exc))
                r=dict(skill=act['skill'],arm=act['arm'],status='failed',message=str(exc))
            end=round(self.d.time,3)
            ev=dict(xyz_m=rnd(self.d.qpos[-7:-4]),surface=['air','cart','tray','table_B','floor'][self.surf],
                    two_fingers=self.grip.copy(),lights='green' if self.running else 'yellow',button_toggles=self.presses.copy(),
                    tray_x_m=self.mm(),cart_x_m=round(float(START+self.d.qpos[16]),4),events=self.events.copy(),errors=self.errors.copy())
            step=dict(step=idx+1,t0=t,t1=end,observation=obs,action=act,result=r,evidence=ev)
            if self.issue:step['symptom']=self.issue
            self.log.append(step)
            if self.verbose:print(end,act['skill'],ev['xyz_m'],self.surf,ev['tray_x_m'],r,self.errors[:2],flush=True)
            prev=r
            if act['skill']=='finish':break
        eid=f'{self.id}__conveyor__{self.condition}__s{self.seed}'
        success=self.expert.outcome=='success'
        fault=next((j for j,s in enumerate(self.log) if 'symptom' in s),None)
        triggered=fault is not None
        recovery=''
        if triggered and fault+1<len(self.log):
            recovery=dict(repark='小车纠偏后重新验框',press_start='修正下压深度再启动',query_camera='主动查询全局相机',
                          press_stop='重按右侧按钮并核验停带' if self.log[fault]['action']['skill']=='check_stop' else '按停传送带并请求排障').get(self.log[fault+1]['action']['skill'],'')
        row=dict(id=eid,object_id=self.id,label=self.item['label'],route='conveyor',condition=self.condition,seed=self.seed,
                 initial_pose=self.initial_pose,success=success,triggered=triggered,recovered=success and triggered and bool(recovery),
                 recovery=recovery,steps=len(self.log),sim_s=end,reason=act['reason'],events=self.events,errors=self.errors,
                 final_xyz_m=ev['xyz_m'],log=f'logs/{eid}.jsonl')
        if out:
            (out/'logs').mkdir(parents=True,exist_ok=True)
            (out/'motion').mkdir(parents=True,exist_ok=True)
            (out/row['log']).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in self.log),encoding='utf8')
            t,q,v,u,f=map(np.asarray,zip(*self.hist))
            np.savez_compressed(out/'motion'/(eid+'.npz'),time=t,qpos=q,qvel=v,ctrl=u,flags=f.astype('uint8'))
        return row
def worker(job):
    item,seed,conditions,output,verbose=job
    m=model_for(item)
    rows=[]
    for c in conditions:
        row=Line(m,item,seed,c,verbose).run(output)
        print(row['id'],row['success'],row['recovery'],row['errors'][:2],row['events'] if verbose else '',flush=True)
        rows.append(row)
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--item',default='all')
    p.add_argument('--seed',default='all')
    p.add_argument('--condition',default='all',choices=CS+['all'])
    p.add_argument('--verbose',action='store_true')
    p.add_argument('--out',type=Path)
    p.add_argument('--jobs',type=int,default=1)
    a=p.parse_args()
    if a.out and (a.out/'results.json').exists():p.error('use a new output folder')
    jobs=[(item,seed,CS if a.condition=='all' else [a.condition],a.out,a.verbose)
          for item in ITEMS if a.item=='all' or a.item in item['object_id']
          for seed in (range(3) if a.seed=='all' else [int(a.seed)])]
    if not jobs:p.error('unknown item')
    if a.jobs>1:
        with cf.ProcessPoolExecutor(a.jobs) as pool:rows=sum(pool.map(worker,jobs),[])
    else:rows=sum(map(worker,jobs),[])
    if a.out:(a.out/'results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
    print('passed',sum(x['success'] for x in rows),'/',len(rows))
