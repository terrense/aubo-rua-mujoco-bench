"""Only the JSONL transport crosses the policy process boundary."""
import os,sys,subprocess,time,json,uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .exchange import BASE,ROOT,RUNS
from .shared.wire import require,identity,encode
from .shared import public


class Client:
    def __init__(self,command=None):
        RUNS.mkdir(exist_ok=True, parents=True)
        safe={k:v for k,v in os.environ.items() if k.upper() in ("SYSTEMROOT","TEMP","TMP","PATH","WINDIR","SYSTEMDRIVE","RUA_CORE_ROOT")}
        script="import sys;sys.path.insert(0,"+repr(str(BASE))+");from shared.public import serve;serve()"
        self.p=subprocess.Popen(command or [sys.executable,"-I","-B","-u","-c",script],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,env=safe,cwd=RUNS)
        self.pool=ThreadPoolExecutor(max_workers=1)
        try:require(self.pool.submit(self.send,{"hello":1}).result(10)=={"ready":True},"client handshake")
        except BaseException:
            self.close()
            raise

    def send(self,obj):
        self.p.stdin.write(encode(obj))
        self.p.stdin.flush()
        line=self.p.stdout.readline(65537)
        require(len(line)<=65536 and line.endswith(b"\n"),"JSONL framing")
        def reject(token):
            raise ValueError("non-finite response")
        return json.loads(line,parse_constant=reject)

    def close(self):
        self.p.kill()
        self.p.wait(timeout=5)
        self.pool.shutdown()
        self.p.stdin.close()
        self.p.stdout.close()


class Gate:
    def __init__(self,env,budget):
        self.env,self.left,self.cache=env,budget,{}

    def submit(self,r,obs):
        key=r.get("request_id")
        if key in self.cache:
            fingerprint,reply=self.cache[key]
            require(identity(r)==fingerprint,"id conflict")
            return reply
        require(self.left>0,"exhausted")
        self.left-=1
        public.validate(r,obs)
        raw=self.env.act(r["skill"],r["args"]) if r["op"]=="act" else {"status":"completed"}
        status=raw.get("status","completed" if raw.get("ok") else "blocked")
        reply={"status":"completed" if status=="completed" else "blocked"}
        if reply["status"]!="completed":reply["error"]="action_unavailable"
        self.cache[key]=(identity(r),reply)
        return reply


class Clock:
    """Only decision waits are scaled. Skill simulation time always costs full ticks."""
    def __init__(self,rate):
        self.rate={"0":0,"1/8":.125,"1/4":.25,"1":1}[rate]
        self.fraction=0.
        self.peak=0.

    def call(self,client,msg,env):
        t0=time.perf_counter_ns()
        self.started=t0
        start=env.tick
        if hasattr(client,'prepare'):client.prepare(msg,env)
        def timed():
            return client.send(msg),time.perf_counter_ns()
        f=client.pool.submit(timed)
        def advance(end):
            wanted=self.fraction+(end-t0)/2_000_000*self.rate
            n=int(wanted)-(env.tick-start)
            self.peak=max(self.peak,n*2)
            if n>0:env.advance(min(n,max(0,env.deadline-env.tick)))
            if env.tick>=env.deadline:raise TimeoutError()
            return wanted
        while not f.done():
            now=time.perf_counter_ns()
            if now-t0>30_000_000_000:raise TimeoutError()
            if self.rate:advance(now)
            if not f.done():time.sleep(.0005)
        result,stamp=f.result()
        wanted=advance(stamp)
        self.fraction=wanted-int(wanted)
        return result,(stamp-t0)/1e6,stamp-t0


def interact(env,c,client):
    clock=Clock(c["clock"])
    env.deadline=c["limit_ticks"]
    mode=c["mode"]
    gate=Gate(env,c["budget"])
    interface=public.interface(c,mode)
    history=[]; public_log=[]; schedule=None
    claim=None; error=None; terminal=None; transport=[]
    def obs():
        return dict(**interface,sensors=public.filter_signals(c["task"],env.observe(),mode),
                    remaining=gate.left,sample_tick=env.tick,delivery_tick=env.tick,obs_seq=len(history))
    while gate.left and env.tick<env.deadline:
        o=obs()
        before=None
        req=None
        submitted=False
        ns=0
        try:
            if schedule is None:
                msg=dict(obs=o,history=history,mode=mode)
                for j in range(9):
                    reply,_,waited=clock.call(client,msg,env)
                    ns+=waited
                    if not isinstance(reply,dict):raise ValueError("not a JSON object")
                    if mode=="open" or reply.get("request_id") not in gate.cache:break
                    cached=gate.submit(reply,o)
                    # Transport retry, already paid for on its original request. Physics
                    # still advances while waiting. Re-deliver the cached receipt.
                    transport.append(dict(at=o["obs_seq"],tick=env.tick,elapsed_ns=waited,
                                          request=reply,reply=cached))
                    msg=dict(msg,retransmission={"request_id":reply["request_id"],"reply":cached})
                else:
                    raise ValueError("retry limit")
                delay=ns/1e6
                if mode=="open":schedule=reply["schedule"]
            else:msg=None
            if schedule is not None:
                reply=schedule[len(history)]
                if len(history):delay=0;ns=0
            if not isinstance(reply,dict):raise ValueError("bad request")
            req=dict(reply)
            req.setdefault("request_id",uuid.uuid4().hex)
            req.setdefault("obs_seq",o["obs_seq"])
            before=env.tick
            if req["request_id"] in gate.cache:raise ValueError("schedule cannot contain a retry")
            public.validate(req,o)
            submitted=True
            result=gate.submit(req,o)
            if req["op"]=="finish":claim=req["claim"]
            if req["op"]=="abort":error="abort"
        except TimeoutError:
            error="deadline" if env.tick>=env.deadline else "policy_timeout"
            if not submitted:
                ns+=time.perf_counter_ns()-clock.started
        except (TypeError,ValueError,IndexError,KeyError,BrokenPipeError):
            if submitted:raise
            error="invalid_request"
        if error and error!="abort":
            terminal=dict(obs=o,tick=before if before is not None else env.tick,end_tick=env.tick,
                          request=req if submitted else None,elapsed_ns=ns,reason=error)
            break
        step=dict(obs=o,request=req,reply=result,tick=before,end_tick=env.tick)
        history.append(step)
        public_log.append(dict(**step,latency_ms=delay,elapsed_ns=ns,age_ticks=before-o["sample_tick"],
                               visible_to_client=msg is not None))
        if error or claim:break
    if not error and not claim:error="budget" if gate.left==0 else "deadline"
    return dict(history=history,public_log=public_log,claim=claim,termination=error,
                peak_lag_ms=clock.peak,end_tick=env.tick,schedule=schedule,
                terminal_attempt=terminal,transport=transport)
