"""Separate CPU process. Original workshop skills and judge on measured GPU samples."""
from pathlib import Path
import sys, json, struct, math
from types import SimpleNamespace
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'vendor'))
import mujoco as mj
from benchmark.workshop import runtime as rt,judge
from benchmark.workshop.cell import Workcell
from bridge import Finish

def dump_model(m):
    def rows(func,count,attrs):
        return [dict(name=func(i).name,id=i,**{k:getattr(func(i),k).tolist() for k in attrs.split()}) for i in range(count)]
    return dict(geom=rows(m.geom,m.ngeom,'pos quat bodyid contype conaffinity type size rgba'),
                body=rows(m.body,m.nbody,'mass pos inertia ipos iquat'),joint=rows(m.joint,m.njnt,'range'))

def send(b):
    pipe.write(b)
    pipe.flush()

class Cell(Workcell):
    def boot(self):
        self.ray=self.d
        self.d=SimpleNamespace(qpos=self.ray.qpos.copy(),qvel=self.ray.qvel.copy(),ctrl=self.ray.ctrl.copy(),
                               time=0.,contact=SimpleNamespace(geom=[]))
        self.rec=[]
        self._last=self.q.copy()
        spec=dict(model=dump_model(self.m),q=self.q.tolist(),qpos=self.d.qpos.tolist())
        write('geometry.json',spec)
        send(b'G')
    def camera_hits(self,x):
        state=self.d
        self.ray.qpos[:]=state.qpos
        mj.mj_fwdPosition(self.m,self.ray)
        try:
            self.d=self.ray
            return super().camera_hits(x)
        finally:
            self.d=state
    def tick(self):
        if not hasattr(self,'rec'):self.boot()
        if self.direction==1:
            if self.condition=='jam' and self.travel>=.155:
                self.jammed=True
                self.alarm('jam')
                self.stamp('jam')
            else:self.travel=min(.647,self.travel+.104*.002)
        elif self.direction==-1:
            self.travel=max(0.,self.travel-.080*.002)
        d=self.d
        d.ctrl[19]=self.travel
        pos=d.ctrl.copy()
        vel=np.zeros(20)
        vel[:19]=(pos[:19]-self._last[:19])/(.002+self.kv[:19])
        pos[:19]-=self.kv[:19]*vel[:19]
        self._last=pos
        blink=self.active is not None and (d.time-self.alerts[-1]['t0'])%.5<.25
        send(b'S'+np.concatenate([pos,vel,[self.direction,blink]]).astype('<f8').tobytes())
        data=sys.stdin.buffer.read(61*8+2)
        if len(data)!=490:raise EOFError('simulator stopped')
        self.ticks+=1
        d.time=self.ticks*.002
        x=np.frombuffer(data,dtype='<f8',count=61)
        d.qpos[:]=x[:31]
        d.qvel[:]=x[31:]
        n=struct.unpack('<H',data[-2:])[0]
        d.contact.geom=np.frombuffer(sys.stdin.buffer.read(4*n),dtype='<i2').reshape(-1,2)
        self.sense()
        self.rec.append((d.qpos.copy(),d.qvel.copy(),pos,vel,
                         [*self.grip,self.surf,self.direction,*self.presses,self.touch,self.safe]))

def main():
    rt.Workcell=Cell
    adapter=rt.CycleAdapter('018_microphone',0,condition)
    s=adapter.sim
    policy=rt.CyclePolicy('018_microphone')
    policy.reset()
    initial=judge.sample(s,adapter)
    hist=[];rows=[];claimed=None;termination=''
    try:
        for i in range(32 if not quick else 0):
            view=dict(task=adapter.task,sensors=adapter.public(),history=list(hist))
            r=policy.decide(dict(payload=view))
            if isinstance(r,Finish):
                claimed=r.claimed_success
                break
            t0=s.d.time
            print('CALL',r.capability,flush=True)
            try:result,effect=adapter.apply(r.capability)
            except ValueError as exc:
                result=dict(status='rejected',detail=str(exc));effect=False
            hist.append(dict(capability=r.capability,result=result))
            rows.append(dict(step=i+1,observation=view,capability=r.capability,t0=t0,t1=s.d.time,
                            result=result,effect=effect,truth=judge.sample(s,adapter)))
            print('RESULT',s.d.time,r.capability,result,'errors',s.errors,flush=True)
            if s.errors:termination='physical_violation';break
        else:termination='probe' if quick else 'budget'
        score=judge.grade(adapter.audit)
        score['protocol_ok']=bool((score['safe_stop'] and claimed is False if condition=='jam' else
                                    score['cycle'] and claimed is True) and not termination)
        write('case.json',dict(condition=condition,item='018_microphone',seed=0,
                policy='CyclePolicy-scripted',initial=initial,steps=rows,score=score,
                final=judge.sample(s,adapter),sim_s=s.d.time,faults=adapter.faults,events=s.events,
                finish=dict(claimed=claimed,termination=termination),paths=s.nav,alerts=s.alerts))
        print('SCORE',score,flush=True)
    finally:
        q,v,cmd,rate,flags=map(np.array,zip(*s.rec))
        np.savez_compressed(dest/'physics.npz',q=q,v=v,cmd=cmd,rate=rate,flags=flags)





def write(p,x):
    (dest/p).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')

if __name__=='__main__':
    dest=Path(sys.argv[1])
    condition=sys.argv[2]
    quick=sys.argv[3]=='1'
    pipe=sys.stdout.buffer
    sys.stdout=sys.stderr
    main()
    send(b'E')

