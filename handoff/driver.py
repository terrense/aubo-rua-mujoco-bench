"""A local exchange with equal observations and action authority. No teacher fallback."""
from pathlib import Path
import time
from interface import *
from skills import Library
from phase_guard import Guard

def request(folder,payload):
    uid=payload['request_id']
    name=folder/(uid+'.input')
    tmp=folder/(uid+'.pending')
    with tmp.open('xb') as f:f.write(wire(payload))
    tmp.rename(name)
    answer=folder/(uid+'.output')
    start=time.monotonic()
    while not answer.is_file():
        if time.monotonic()-start>270:raise TimeoutError("no serving process")
        time.sleep(.015)
    return read(answer)

class Trial:
    def __init__(self,path,spec):
        self.path=path
        self.spec=spec
        self.guard=Guard()
        self.prechecks=[]
        self.lib=Library(spec['object'])
        self.rows=[]
        self.stop=None
        self.reason=''
        self.status='ok'
    def halt(self,k,reason,status):
        if self.stop is None:
            self.stop=int(k)
            self.status=status
            self.reason=reason
            print('HALT',k,reason,flush=True)
    def targets(self,k):
        if k<=0 or self.stop is not None:return self.lib.last.copy(),np.zeros_like(self.lib.last)
        previous=self.lib.last
        cmd,rate=self.lib.sample(k)
        # Preauthorize load-bearing departures from the last measured window.
        # Keep the normal post-step guard as a second, independent sensor check.
        g=self.guard
        test=None
        if g.phase=='pick' and (rate[0,:6].any() or not np.array_equal(previous[0,:6],cmd[0,:6])):
            test=('lift',50,(0,))
        elif g.phase=='receive' and (rate[0,6]>0 or cmd[0,6]>previous[0,6]):
            test=('giver_release',40,(0,1))
        elif g.phase=='carry' and (rate[1,6]>0 or cmd[1,6]>previous[1,6]):
            test=('receiver_release',40,(1,))
        if test is not None:
            import copy
            check=copy.copy(g)
            check.events=[]
            problem=check._confirm(k,*test)
            self.prechecks.append(dict(**check.events[0],before_command=True))
            if problem:
                self.lib.last=previous
                self.halt(k-1,problem,'precheck')
                return previous.copy(),np.zeros_like(previous)
        return cmd,rate
    def observe(self,k,x,quat,lin,ang,pos,vel,q,v,load):
        if self.stop is not None:return
        issue=self.guard.step(k,pos,vel,q,v,load)
        if issue:
            self.halt(k,issue,'interlock')
            return
        if k!=self.lib.stop or k==8293:return
        sig=state_digest(x,quat,lin,ang,pos,vel,q,v,load)
        src=self.path
        camera=data(src/'rgbd',k)
        payload=obs(self.spec['object'],pos,vel,load,self.lib.history,camera)
        t=time.perf_counter()
        outcome=request(self.path,payload)
        elapsed=1000*(time.perf_counter()-t)
        reply=outcome.get('response')
        row=dict(tick=k,history=list(self.lib.history),state=sig,source=src.name,
                 input_sha256=sha(wire(payload)),request_id=payload['request_id'],latency_ms=elapsed,
                 reply=reply,error=outcome.get('error'),rgb_sha256=sha(camera[0]),depth_sha256=sha(camera[1]))
        if row['error']:
            self.halt(k,'policy_error','error')
        else:
            if reply['request_id']!=payload['request_id'] or reply['evidence']['input_sha256']!=row['input_sha256']:
                raise RuntimeError('unmatched policy receipt')
            issue=self.lib.choose(reply['action'],k,camera,self.guard)
            if issue:self.halt(k,issue,'abort' if issue=='policy_abort' else 'rejected')
        row['accepted']=self.stop is None
        row['scheduled_end']=self.lib.stop
        row['measurement']=self.lib.measurement
        print('DECISION',self.spec['policy'],k,reply['action'] if reply else row['error'],row['accepted'],round(elapsed),flush=True)
        self.rows.append(row)
        with (self.path/'decision.jsonl').open('ab') as f:f.write(wire(row)+b'\n')
    def meta(self):
        return dict(retry_tick=self.lib.retry_tick,trial=self.spec,actions=self.lib.history,policy_status=self.status,reason=self.reason,
                    policy_end_tick=self.stop if self.stop is not None else 8293,events=self.guard.events,
                    measurement=self.lib.measurement,decisions=len(self.rows),prechecks=self.prechecks)
