"""Fail-closed, instrument-only D01 development protocol. Private harness; not deployed to the guest."""
import argparse
import gzip
import json
import secrets
import random
import sys
import subprocess
import time
import traceback
from pathlib import Path

from . import sensor_broker as broker
from . import sensor_grade as judge
from .sensor_plant import Plant
from .sensor_jail import BASE,probe
from .sensor_wire import transition,interpret
from .client import Gate,Clock
from .live import source,token_input,probe as provider_probe
from .runner import (matrix,select,public,clean,summarize,RUNS,uid,exclusive,freeze,
                     sha,identity,read,write,encode,lines,records,require,rev,physical,mj)
from .shared.wire import verify

REV="rfb-sensor-D01-v1"
MODES=["rule","delegated","default"]
RATES=["0","1/8","1/4","1"]


def plan(contract):
    entries=list(matrix(contract,"belt",1,RATES,MODES,48))
    random.Random(60619).shuffle(entries)
    require(len(entries)==36 and len({(r["variant"],r["mode"],r["clock"]) for r in entries})==36,"matrix")
    for c in entries:
        c["protocol"]=REV
        c["permissions"]=identity([REV,c["mode"],c["control"],public.interface(c,c["mode"])])
        c["controller_hash"]=identity([c["controller_hash"],sha((BASE/"sensor_plant.py").read_bytes()),
                                       sha((BASE/"sensor_device.py").read_bytes())])
    return entries


def observation(c,env,i):
    obj=dict(**public.interface(c,c["mode"]),sensors=env.observe(),remaining=c["budget"]-i,
             sample_tick=env.tick,delivery_tick=env.tick,obs_seq=i)
    broker.validate_obs(obj,c["mode"])
    return obj


def interact(env,c,peer):
    clock=Clock(c["clock"])
    env.deadline=c["limit_ticks"]
    gate=Gate(env,c["budget"])
    h=[]
    error=terminal=claim=None
    while gate.left and env.tick<env.deadline:
        o=observation(c,env,len(h))
        req=start=None
        submitted=False
        ns=0
        try:
            a,_,ns=clock.call(peer,o,env)
            req=dict(a,obs_seq=len(h),request_id="op-"+str(len(h)))
            start=env.tick
            try:public.validate(req,o)
            except (ValueError,KeyError,TypeError):
                error="invalid_request"
                break
            submitted=True
            receipt=gate.submit(req,o)
        except TimeoutError:
            error="deadline" if env.tick>=env.deadline else "policy_timeout"
            if not submitted:ns=time.perf_counter_ns()-clock.started
            break
        h.append(dict(obs=o,request=req,reply=receipt,tick=start,end_tick=env.tick,elapsed_ns=ns))
        if a["op"]=="finish":
            claim=a["claim"]
            break
    if error:
        terminal=dict(obs=o,tick=start if start is not None else env.tick,end_tick=env.tick,
                       request=req if submitted else None,elapsed_ns=ns,reason=error)
    elif not claim:error="budget" if not gate.left else "deadline"
    return dict(history=h,claim=claim,termination=error,peak_lag_ms=clock.peak,end_tick=env.tick,
                schedule=None,terminal_attempt=terminal,transport=[])


def fixture_provider():
    # Isolated transport qualification only. Never a live fallback. Deliberately
    # withhold the reference policy source from the guest's RUA package.
    from .sensor_reference import choose
    seen=[]
    def respond(body):
        msg=json.loads(body["messages"][1]["content"])
        if msg["op"]=="propose":
            answer=dict(options=[dict(skill="inspect",args={}),dict(skill="wait",args={"ticks":5})])
        else:
            o=msg["view"]["obs"]
            a=choose(o,seen,"delegated" if "arm_monitor" in o["tools"] else "rule")
            if a["op"]=="act":
                seen.append(dict(skill=a["skill"],args=a["args"],before=o["sensors"]))
                answer=dict(capability="cell."+a["skill"],arguments=a["args"])
            else:answer=dict(finish=True,claimed_success=a["claim"]=="delivered",reason=a["claim"])
        return dict(raw=json.dumps(answer),model="fixture",id="fixture",usage={})
    return respond


def episode(root,c,kind,key=None):
    start=time.perf_counter()
    d=root/"episodes"/c["episode_id"]
    d.mkdir(parents=True)
    write(d/"case.json",c)
    env=Plant(c)
    write(d/"initial.json",physical(env))
    provider=(lambda body:broker.invoke(key,body)) if kind=="hosted" else (
                fixture_provider() if kind=="fixture" else None)
    p=broker.Peer(d,kind,c["mode"],public.interface(c,c["mode"])["tools"],provider)
    try:
        out=clean(interact(env,c,p))
    finally:
        try:p.close()
        finally:
            lines(d/"frames.jsonl",p.frames)
            lines(d/"calls.jsonl",p.calls)
            write(d/"runtime.json",p.jail.ready)
    # No terminal result or score exists until the policy is dead.
    write(d/"outcome.json",out)
    raw=clean(env.evidence())
    (d/"signals.json.gz").write_bytes(gzip.compress(encode(raw),compresslevel=1,mtime=0))
    score=judge.grade(c,raw,out)
    auth=judge.authority(c,raw,out)
    write(d/"score.json",score)
    write(d/"authority.json",auth)
    info={k:c[k] for k in ("episode_id","mode","clock","variant","seed","layout","task")}
    info.update(score)
    info.update(seconds=round(time.perf_counter()-start,3),calls=len(p.calls),
                proposals=sum(t["kind"]=="propose" for t in p.calls),
                decisions=sum(t["kind"]=="decision" for t in p.calls))
    return info


def batch(root,cases,kind,key=None):
    out=root/kind
    out.mkdir()
    lines(out/"plan.jsonl",cases)
    rows=[]
    for i,c in enumerate(cases):
        try:r=episode(out,c,kind,key)
        except Exception:
            (out/"fault.txt").write_text(traceback.format_exc(),encoding="utf8")
            raise
        with (out/"episodes.jsonl").open("ab") as f:f.write(encode(r))
        print(kind,i+1,c["mode"],c["clock"],c["variant"],r["valid"],r["passed"],r.get("reason"),
              r.get("authority_reason"),r["calls"],r["seconds"],flush=True)
        rows.append(r)
        if kind!="hosted":require(r["valid"] and r["passed"],"reference or transport qualification failed")
    write(out/"summary.json",summarize(rows))
    return rows


def sources():
    source()
    files=list(BASE.glob("sensor_*.py"))+list((BASE/"shared").glob("*.py"))
    files+=[BASE/n for n in ("client.py","runner.py","live.py","live_policy.py","conveyor.py","exchange.py")]
    files+=list((BASE.parents[1]/"tests").glob("test_sensor*.py"))
    files += [BASE.parents[1]/"llm"/"upstream"/"sources.json"]
    for d in ("stage3","workshop","stage2"):
        files+=list((BASE.parent/d).glob("*.py"))
    return {x.relative_to(BASE.parents[1]).as_posix():sha(x.read_bytes()) for x in files}


def set_identities(cases,kind,src):
    for c in cases:
        c["policy_hash"]=identity([REV,c["mode"],kind,identity(src)])
        c["policy_family"]=kind


def check_preflight(root,contract,src):
    digest=verify(root)
    cfg=read(root/"run.json")
    require(cfg["protocol"]==REV and cfg["contract"]==contract.name and cfg["sources"]==src
            and cfg["batches"]==["reference","fixture"],"invalid qualification or code drift")
    tests=read(root/"tests.json")
    require(tests["ok"] and tests["n"]>=36 and not tests["skipped"],"missing tests")
    controls=read(root/"isolation.json")
    require(len(controls)==2 and all(q["checks"] and all(q["checks"].values()) for q in controls),"jail")
    expected=plan(contract)
    for kind,n in (("reference",36),("fixture",3)):
        x=read(root/(kind+"-audit.json"))
        rows=records(root/kind/"episodes.jsonl")
        require(x["kind"]==kind and x["n"]==len(x["replay"])==len(rows)==n and
                all(r["valid"] and r["passed"] and r["authority_valid"] for r in rows),"qualification")
        if kind=="reference":
            require(all(all(a[t]==b[t] for t in ("task","seed","layout","mode","clock","variant",
                     "permissions","limit_ticks","budget","controller_hash","contract_sha256"))
                    for a,b in zip(records(root/kind/"plan.jsonl"),expected)),"matrix drift")
    return digest


def tests(root):
    import unittest
    suite=unittest.defaultTestLoader.discover(str(BASE.parents[1]/"tests"),"test_sensor*.py")
    with (root/"tests.txt").open("w",encoding="utf8") as log:
        result=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    info=dict(ok=result.wasSuccessful(),n=result.testsRun,skipped=len(result.skipped))
    write(root/"tests.json",info)
    print("tests",info,flush=True)
    require(info["ok"] and info["n"]>=36 and not info["skipped"],"test failure")


def experiment(contract,gate=None):
    from .sensor_audit import audit
    live=gate is not None
    src=sources()
    gate_id=check_preflight(gate,contract,src) if live else None
    cases=plan(contract)
    tag=uid("sensor-deepseek" if live else "sensor-gate")
    tmp=RUNS/("."+tag)
    tmp.mkdir()
    dest=RUNS/tag
    kinds=["hosted"] if live else ["reference","fixture"]
    cfg=dict(protocol=REV,contract=contract.name,run=tag,gate=gate_id,batches=kinds,
             sources=src,commit=rev(),python=sys.version.split()[0],mujoco=mj.__version__,
             api=broker.SETTINGS if live else None,order=60619,policy_calls=48,proposal_calls=1,
             panels_hz=100,panel_delay_ms=10,step_ms=2,lag_limit_ms=250,
             world="current episode public transitions only",hosted_bundle=identity(broker.pack("hosted")))
    write(tmp/"run.json",cfg)
    print(tag,identity(src),flush=True)
    key=None
    if live:
        key=token_input()
        provider_probe(key)
    with exclusive():
        write(tmp/"isolation.json",probe(tmp))
        if not live:tests(tmp)
        for kind in kinds:
            data=cases if kind!="fixture" else [dict(x) for x in cases if x["mode"]=="rule" and x["clock"]=="0"]
            set_identities(data,kind,src)
            batch(tmp,data,kind,key)
    require(src==sources(),"source drift during run")
    for kind in kinds:
        evidence=audit(tmp,kind,3)
        write(tmp/(kind+"-audit.json"),evidence)
        print("audit",kind,evidence["n"],evidence["frames"],evidence["calls"],flush=True)
    require(src==sources(),"source drift during review")
    freeze(tmp,dest)
    if not live:check_preflight(dest,contract,src)
    print(dest,verify(dest),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract",required=True)
    g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--qualify",action="store_true")
    g.add_argument("--live-after",type=Path,metavar="QUALIFIED_RUN")
    a=parser.parse_args()
    experiment(select(a.contract),a.live_after)
