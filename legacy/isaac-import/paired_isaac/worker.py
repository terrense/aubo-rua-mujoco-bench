"""Live controller side. No MuJoCo integration. Public decisions are JSON only."""
import sys,traceback,json,argparse
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack,redirect_stdout
import numpy as np
from factorybench.expert import Expert,Pipe,Recording,canonical,engine,mark,require
from .channel import Channel,StopEpisode
from .plans import canonical as dump, write,read
from . import skills

class Logged(Expert):
    def __init__(self,spec,transport,replay=None):
        super().__init__((spec["code"],spec["layout"],spec["seed"]),transport,
                         gentle=spec["gentle"],compliant=spec["compliant"])
        self.spec=spec
        self.channel=Channel(self,spec,replay)
        n=spec["deadline"]
        self.arrays=dict(belt_drive=np.zeros(n,np.int8),rim_hit=np.full(n,-2,np.int32),
                         scan_hit=np.full(n,-2,np.int32),jam_alarm=np.zeros(n,bool))
        self.protecting=False
        self.stall=0

    def scan(self,m,d,*args):
        value=super().scan(m,d,*args)
        if self.steps:
            kind='scan_hit' if np.allclose(args[1],[0,0,-1]) else 'rim_hit'
            self.arrays[kind][self.steps-1]=int(args[-1][0])
        return value

    def forward(self,m,d):
        super().forward(m,d)
        if d is self.live and self.channel.twins:
            for name in ("load0","load1"):d.joint(name+"_free").qpos[2]=.7463
            self._fk(m,d)

    def step(self,m,d):
        if self.steps>=self.spec["deadline"]:raise StopEpisode("physical_timeout")
        s=self.channel.station
        if self.key[0]=="D01" and s is not None and not self.protecting:
            self.stall=self.stall+1 if s.direction and abs(d.qvel[19])<.004 else 0
            if self.stall>=900:
                self.protecting=True
                record=dict(tick=self.steps,reason="powered_stall_900",before=dict(
                    drive=int(s.direction),travel_m=float(d.qpos[19]),speed=float(d.qvel[19])))
                self.channel.protection.append(record)
                self.channel.emit(self.steps,"takeover",record,actor="protection")
                s.press_key(1)
                s.wait(.5)
                record["after"]=dict(tick=self.steps,drive=int(s.direction),travel_m=float(d.qpos[19]),
                                     speed=float(d.qvel[19]))
                self.channel.emit(self.steps,"takeover_end",record["after"],actor="protection")
                raise StopEpisode("protection")
        super().step(m,d)

    def execute(self):
        task=engine(self.key[0])
        c=self.channel
        report=dict(code=self.key[0],layout=self.key[1],seed=self.key[2],case_id=self.case["case_id"],
                    t0=self.case["t0"],controller_t0=0.,status="observed",passed=None,checks={},claim=None)
        with ExitStack() as stack:
            if self.spec["rho"] and c.replay is None:
                from concurrent.futures import ThreadPoolExecutor
                c.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="rfb-policy")
                stack.callback(c.pool.shutdown,wait=False,cancel_futures=True)
                c.pool.submit(lambda:None).result()
            if getattr(self,"instrument",True):
                from .instrument import attach
                attach(stack,self,task)
            if self.spec["profile"]=="loading-poll-125-v1":
                from .cadence import install
                stack.enter_context(install(c))
            if self.spec["policy"]!="expert":
                stack.enter_context(patch.object(task,"run",lambda *key:
                    skills.run(task,key,policy=self.spec["policy"],channel=c)))
            elif self.key[0].startswith("D"):
                previous=task.Station.__init__
                def init(s,*args,**kwargs):
                    previous(s,*args,**kwargs)
                    c.attach(s)
                stack.enter_context(patch.object(task.Station,"__init__",init))
            try:
                raw=super().run()
                data=canonical({k:v for k,v in raw.items() if k not in
                         ("time","qpos","qvel","ctrl","flags","camera","shots")})
                report.update(data)
                try:
                    checks=mark(self.key[0],data["evidence"])
                    report.update(status="graded",checks=checks,passed=all(checks.values()))
                except (KeyError,IndexError,TypeError,ValueError) as exc:
                    if self.spec["policy"]=="expert":raise
                    report.update(legacy_error=str(exc))
            except StopEpisode as exc:
                report.update(termination=str(exc),status="stopped",public_actions=c.actions)
            except Exception as exc:
                traceback.print_exc()
                report.update(status="protocol_error",error=repr(exc))
        report.update(steps=self.steps,points=self.points,sha256=self.samples.hexdigest(),
            gentle=self.gentle,ray_queries=self.rays,protection=c.protection,
            duration_s=self.steps*.002,terminal_tick=self.steps)
        if self.press:report["compliance"]=self.press.report()
        self.transport.complete(self.steps)
        return report

def replay(path):
    path=Path(path)
    rows=[json.loads(line) for line in (path/"public.jsonl").read_bytes().splitlines()]
    expert=Logged(read(path/"spec.json"),Recording(path/"physics.npz"),rows)
    if (path/"events.jsonl").is_file():
        exits=[e["value"] for e in map(json.loads,(path/"events.jsonl").read_bytes().splitlines())
               if e["kind"]=="decision_interrupted"]
        if len(exits)>1:raise ValueError("duplicated decision interruption")
        expert.channel.interruption=exits[0] if exits else None
    with np.load(path/"physics.npz",allow_pickle=False) as z:
        expert.instrument=("hard_side" in z or "scale_sample" in z)
    report=expert.execute()
    require(dump(report)==dump(read(path/"expert.json")),"report divergence")
    require(len(expert.channel.interactions)==len(rows),"extra decision rows")
    with np.load(path/"physics.npz",allow_pickle=False) as z:
        for k,v in expert.arrays.items():require(np.array_equal(v[:expert.steps],z[k]),"sensor mismatch "+k)
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    path=p.parse_args().out
    writer=sys.stdout.buffer
    msg=b"F"
    try:
        with redirect_stdout(sys.stderr):
            expert=Logged(read(path/"spec.json"),Pipe(sys.stdin.buffer,writer,6))
            result=expert.execute()
            write(path/"expert.json",result)
            c=expert.channel
            c.emit(expert.steps,"termination",result.get("termination",result["status"]),actor="runner",phase="terminal")
            for k,items in [("events",c.events),("public",c.interactions)]:
                with (path/(k+".jsonl")).open("xb") as f:
                    for item in items:f.write(dump(item)+b"\n")
            np.savez_compressed(path/"sensors.npz",**{k:v[:expert.steps] for k,v in expert.arrays.items()})
            if result["status"]!="protocol_error":msg=b"E"
    finally:
        writer.write(msg);writer.flush()
    return 0 if msg==b"E" else 1

if __name__=="__main__":sys.exit(main())
