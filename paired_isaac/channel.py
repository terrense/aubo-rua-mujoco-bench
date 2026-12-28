"""One policy endpoint per station. Decision time is measured independently of physics."""
from __future__ import annotations
import json,time, re
from concurrent.futures import ThreadPoolExecutor
from .plans import canonical, WEIGHTS
from .public import SKILLS

class StopEpisode(Exception):
    pass

class Ledger:
    """A repeated transport request gets the original receipt, never re-execution."""
    def __init__(self,budget):
        self.budget=budget
        self.entries={}
    def accept(self,r):
        if not isinstance(r,dict) or not isinstance(r.get("request_id"),str) or not re.fullmatch("[0-9a-f]{24}",r["request_id"]):
            raise StopEpisode("invalid_request_id")
        key=r["request_id"]
        if key in self.entries:
            old,response=self.entries[key]
            if old!=canonical(r):raise StopEpisode("conflicting_request")
            return False,response
        if len(self.entries)>=self.budget:raise StopEpisode("round_timeout")
        if type(r.get("obs_seq"))!=int or r["obs_seq"]!=len(self.entries):raise StopEpisode("stale_observation")
        op=r.get("op")
        fields={"observe":set(),"act":{"skill","args"},"finish":{"claim"},"abort":{"reason"}}
        if op not in fields or set(r)!={"request_id","obs_seq","op"}|fields[op]:raise StopEpisode("invalid_request")
        if op=="act" and (not isinstance(r["skill"],str) or r["args"]!={}):raise StopEpisode("invalid_action")
        if op in ("finish","abort") and not isinstance(r.get("claim",r.get("reason")),str):raise StopEpisode("invalid_request")
        self.entries[key]=(canonical(r),None)
        return True,None
    def receipt(self,row):
        k=row["request_id"]
        old,out=self.entries[k]
        if out is not None and out!=row:raise StopEpisode("conflicting_receipt")
        self.entries[k]=(old,row)

def decide_online(fn,obs,advance,rho,delay_ms=0,*,pool=None,interrupted=None):
    """Only commit after all due PhysX steps have actually returned.

    The callback and the simulator use the same monotonic time base.  A slow
    solve is charged in full at submission.  Do not include executor creation
    or destruction in the window in which a decision is outstanding.
    """
    now=time.perf_counter_ns
    def call():
        if delay_ms:time.sleep(delay_ms/1000)
        return fn(obs),now()
    owned=None
    if rho and pool is None:
        pool=owned=ThreadPoolExecutor(max_workers=1)
        pool.submit(lambda:None).result()
    trace=[]
    def step():
        begin=now()
        advance(1)
        trace.append([begin,now()])
    start=now()
    try:
        if not rho:
            answer,end=call()
        else:
            future=pool.submit(call)
            while not future.done():
                left=(len(trace)+1)*2_000_000/rho-(now()-start)
                if left>0:
                    # Yield to the policy. Near the release boundary a Windows
                    # timer sleep can overshoot by several hundred microseconds.
                    # Check the monotonic clock again before starting any step.
                    time.sleep(0 if left<=600_000 else min((left-600_000)/1e9, .0003))
                elif not future.done():
                    step()
            answer,end=future.result()
            due=int((end-start)*rho//2_000_000)
            while len(trace)<due:
                step()
        commit=now()
    except StopEpisode as error:
        if interrupted is not None:
            interrupted(start,now(),str(error))
        raise
    finally:
        if owned is not None:owned.shutdown(wait=False,cancel_futures=True)
    return answer,dict(request_ns=start,returned_ns=end,submit_ns=commit,wait_ticks=len(trace),
        latency_ms=(end-start)/1e6,tracking_error_ms=abs(len(trace)*2-(commit-start)*rho/1e6),
        clock_version="wall-v2",tick_timing_ns=trace)

class Channel:
    def __init__(self,expert,spec,replay=None):
        self.expert=expert
        self.spec=spec
        self.ledger=Ledger(spec["budget"])
        self.events=[];self.interactions=[];self.actions=[];self.protection=[]
        self.replay=replay
        self.pool=None
        self.interruption=None
        self.twins="load0" in WEIGHTS.get(spec["variant"],{})
        self.light_index=0 if spec["variant"]=="left_light" else 1 if self.twins else None
        self.mass_ref_g=1000*WEIGHTS[spec["variant"]]["payload"] if spec["variant"] in ("m045","m075") else None
        self.station=None

    def emit(self,tick,kind,value,unit='1',actor='device',phase='post_step'):
        self.events.append(dict(episode_id=self.spec["episode_id"],tick=int(tick),phase=phase,kind=kind,
            actor=actor,source="station" if actor=="device" else "runner",value=value,unit=unit,
            raw_ref="physics.npz#"+str(int(tick)-1) if tick else "physics.npz#q0"))

    def attach(self,s):
        from .device import attach
        self.station=s
        if self.spec["code"].startswith("D"):
            sense=s.sense
            def latch():
                sense()
                k=self.expert.steps-1
                if k>=0:
                    self.expert.arrays['belt_drive'][k]=s.direction
                    self.expert.arrays['jam_alarm'][k]=bool(s.jammed)
            s.sense=latch
        if self.spec["policy"]!="expert":
            attach(s,self.spec["fault"],self.spec["trigger"],self.emit)

    def receipt(self,row):
        self.ledger.receipt(row)
        self.actions.append(row)
        self.emit(row["end_tick"],"receipt",row,actor="executor",phase="return")

    def decide(self,fn,public,advance):
        n=len(self.ledger.entries)
        tick=self.expert.steps
        remaining=self.spec["budget"]-n
        if remaining<=0:raise StopEpisode("round_timeout")
        if tick>=self.spec["deadline"]:raise StopEpisode("physical_timeout")
        obs=json.loads(canonical(dict(public,tick=tick,sampled_tick=tick,delivered_tick=tick,obs_seq=n,
                 remaining_ticks=self.spec["deadline"]-tick,remaining_rounds=remaining)))
        if self.replay is not None:
            if n==len(self.replay) and self.interruption is not None:
                event=self.interruption
                if tick!=event["sampled_tick"] or n!=event["obs_seq"]:
                    raise ValueError("interrupted decision prefix mismatch")
                advance(event["advanced_ticks"]+1)
                raise ValueError("recorded decision interruption did not occur")
            row=self.replay[n]
            if row["obs"]!=obs:raise ValueError("observation replay mismatch")
            request=row["request"]
            advance(row["wait_ticks"])
        else:
            def interrupted(start,end,reason):
                self.emit(self.expert.steps,"decision_interrupted",dict(request_ns=start,
                          interrupted_ns=end,obs_seq=n,sampled_tick=tick,
                          advanced_ticks=self.expert.steps-tick,reason=reason,
                          returned_ns=None,submit_ns=None),actor="runner",phase="terminal")
            request,clock=decide_online(fn,json.loads(canonical(obs)),advance,self.spec["rho"],
                                        self.spec["delay_ms"],pool=self.pool,interrupted=interrupted)
            row=dict(obs=obs,request=request,**clock,submit_tick=self.expert.steps,age_ticks=self.expert.steps-tick)
        self.interactions.append(row)
        fresh,previous=self.ledger.accept(request)
        if not fresh:
            return self.retransmit(previous,fn,public,advance)
        self.emit(self.expert.steps,"request",request,actor="agent",phase="commit")
        if self.expert.steps>=self.spec["deadline"]:raise StopEpisode("physical_timeout")
        return request

    def retransmit(self,previous,fn,public,advance):
        if not previous or len(self.interactions)>self.spec["budget"]*2:raise StopEpisode("transport_error")
        return self.decide(fn,{**public,"receipt":previous},advance)

