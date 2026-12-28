"""New interactive track. Never invokes a Stage 3 oracle in a policy episode."""
import importlib
import math
import platform
import random
import statistics
import traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
import numpy as np
import mujoco as mj

from .exchange import *
from .client import Client,interact
from .shared import public

MODULE={"B01":"handoff","C04":"weights","H02":"weights","D01":"conveyor","D06":"conveyor"}
JUDGE={"B01":public.handoff,"C04":public.weigh,"H02":public.weigh,"D01":public.belt,"D06":public.belt}
LIMITS={"B01":18000,"C04":30000,"H02":12000,"D01":30000,"D06":30000}


def clean(x):
    return json.loads(json.dumps(x,ensure_ascii=False,allow_nan=False,default=lambda v:v.tolist()))


def physical(env):
    m,d=env.m,env.d
    free=[i for i in range(m.nbody) if m.body_jntnum[i] and m.jnt_type[m.body_jntadr[i]]==0]
    return clean(dict(dt=m.opt.timestep,t0=d.time,world="RH/Z+",qpos=d.qpos,qvel=d.qvel,
        robot_joints=[dict(name=m.joint(i).name,axis=m.jnt_axis[i],pos=m.jnt_pos[i],
                     type=int(m.jnt_type[i]),limits=m.jnt_range[i]) for i in range(m.njnt)],
        bodies=[dict(name=m.body(i).name,mass=m.body_mass[i],com=m.body_ipos[i],
                     inertia=m.body_inertia[i],inertia_q=m.body_iquat[i],
                     com_world=d.xipos[i],position=d.xpos[i],wxyz=d.xquat[i],
                     collision=[dict(type=int(m.geom_type[j]),size=m.geom_size[j],position=m.geom_pos[j],
                       wxyz=m.geom_quat[j],friction=m.geom_friction[j],mesh=int(m.geom_dataid[j]))
                       for j in range(m.ngeom) if m.geom_bodyid[j]==i and m.geom_contype[j]])
                 for i in free],supports=[m.geom(i).name for i in range(m.ngeom)
                 if m.geom_contype[i] and m.geom_bodyid[i]==0],neq=m.neq))


def summarize(rows):
    def count(field):return sum(bool(x.get(field)) for x in rows)
    valid=[r for r in rows if r["valid"]]
    delays=sorted(r["alarm_to_off_ms"] for r in valid if r.get("alarm_to_off_ms") is not None)
    def quant(p):return delays[math.ceil(p*len(delays))-1] if delays else None
    return dict(planned=len(rows),ran=len(rows),not_run=0,valid=len(valid),invalid=len(rows)-len(valid),
                passed=sum(x["passed"] for x in valid),delivered=count("delivered"),isolated=count("isolated"),
                timeout=sum(x.get("termination") in ("deadline","policy_timeout") for x in rows),
                protected=count("protection"),false_stop=count("false_stop"),residual_drive=count("drive_enabled"),
                untriggered=sum(not x.get("triggered") and x["variant"] in ("miss","jam") for x in valid),
                no_takeover_pass=sum(x["passed"] and not x.get("protection") for x in valid),
                recovery_planned=sum(r["variant"]=="miss" for r in rows),
                recovery_triggered=sum(r["variant"]=="miss" and r.get("triggered",False) for r in valid),
                recovery_success=sum(r["variant"]=="miss" and r["passed"] for r in valid),
                reactive_recovery=sum(bool(r.get("recovered")) and r["passed"] and r["mode"]=="rule" for r in valid),
                alarm_off_ms=dict(n=len(delays),p50=quant(.50),p95=quant(.95),
                  not_off=sum(bool(r.get("alarm_tick")) and not r.get("off_tick") for r in valid)))


def matrix(contract,track,n,clocks,modes,budget):
    records_=records(contract/"dev_cases.jsonl")
    examples=set(list(seeds())[:n])
    policy_files={p.name:sha(p.read_bytes()) for p in (contract/"judge").glob("*.py")}
    for file,h in policy_files.items():
        require(sha((BASE/"shared"/file).read_bytes())==h,"local client or judge changed: "+file)
    for c in records_:
        t=c["task"]; v=c["variant"]
        if (c["layout"],c["seed"]) not in examples:continue
        if track=="base" and v!="base":continue
        if track=="weights" and v not in ("low","high"):continue
        if track=="belt" and v not in ("normal","miss","jam"):continue
        for mode in modes:
            tools=public.interface(c,mode)
            control=mode if mode in ("default","delegated") else "manual"
            perms=identity([tools["tools"],"initial" if mode=="open" else "masked" if mode=="masked" else "feedback",control])
            for clock in clocks:
                yield dict(**c,mode=mode,protocol=PROTOCOL,contract_sha256=contract.name,units=UNITS,clock=clock,
                         replicate=0,budget=budget,limit_ticks=LIMITS[t],control=control,
                         policy_hash=identity([policy_files,mode]),permissions=perms,prompt_hash=identity(tools),
                         asset_id=c["asset_ids"],physical_variant_id=identity([c["asset_ids"],c.get("mass_kg"),t]),
                         controller_hash=sha((BASE/(MODULE[t]+".py")).read_bytes()),
                         episode_id=uuid.uuid4().hex[:20])


def event_log(c,out,e):
    def mk(t,phase,kind,actor,value,ref):
        return dict(episode_id=c["episode_id"],tick=t,phase=phase,kind=kind,source="runner",
                    actor=actor,value=value,unit="1",raw_ref=ref)
    ev=[mk(0,"pre","plan","plant",c["fault_schedule_id"],"plan.json")]
    for i,h in enumerate(out["history"]):
        ref="public.jsonl#"+str(i)
        o=h["obs"]
        ev.append(mk(o["sample_tick"],"pre","sensor","sensor",o["obs_seq"],ref))
        ev.append(mk(h["tick"],"pre","commit","agent",h["request"],ref))
        ev.append(mk(h["end_tick"],"post","receipt","controller",h["reply"],ref))
    for x in out.get("transport",[]):
        ev.append(mk(x["tick"],"pre","retransmission","transport",x["request"]["request_id"],"outcome.json"))
    last=out.get("terminal_attempt")
    if last:
        ev.append(mk(last["tick"],"pre","terminal_attempt","agent",last["reason"],"outcome.json"))
    for x in e.get("events",[]):
        ev.append(dict(x,episode_id=c["episode_id"]))
    ev.append(mk(out["end_tick"],"post","terminate","runner",out.get("termination") or out.get("claim"),"outcome.json"))
    return sorted(ev,key=lambda x:x["tick"])


def grade(c,e,out):
    h=out["history"]; claim=out["claim"]
    # With an immediate refusal or invalid reply at rho=0 there is legitimately
    # no integration step. Never let a truncated positive trajectory use this path.
    last=out.get("terminal_attempt")
    no_motion=out["end_tick"]==0 and not e.get("rows") and not e.get("samples") and not e.get("ticks")
    if no_motion and (last or h) and all(x["request"]["op"]!="act" for x in h):
        verdict=dict(passed=False,checks=dict(physical_work=False),reason="no_work")
    else:
        verdict=clean(JUDGE[c["task"]].judge(c,e,h,claim))
    tick=0
    unique=set()
    for i,item in enumerate(h):
        r,o=item["request"],item["obs"]
        public.validate(r,o)
        require(o["obs_seq"]==i and o["remaining"]==c["budget"]-i and r["request_id"] not in unique,"request lineage")
        unique.add(r["request_id"])
        require(tick==o["sample_tick"]<=o["delivery_tick"]<=item["tick"]<=item["end_tick"],"timeline")
        tick=item["end_tick"]
    n=e.get("ticks",len(e.get("rows",[])))
    require(n==out["end_tick"] and tick<=n and n<=c["limit_ticks"],"physical clock")
    if last:
        require(last["obs"]["sample_tick"]==tick<=last["tick"]<=last["end_tick"]==n and
                last["reason"]==out["termination"] and last["elapsed_ns"]>=0,"last attempt")
    else:require(tick==n,"unlogged step")
    for a in out.get("transport",[]):
        require(0<a["at"]<=len(h) and any(x["request"]==a["request"] and x["reply"]==a["reply"]
                for x in h[:a["at"]]),"unmatched retry")
    if claim is not None:require(tick==n and h[-1]["request"].get("claim")==claim,"claim provenance")
    legal=bool(claim and not out["termination"] and len(h)<=c["budget"] and n<c["limit_ticks"])
    verdict["checks"]["budget_and_finish"]=legal
    verdict["passed"]=bool(legal and verdict["passed"])
    verdict["valid"]=out["peak_lag_ms"]<=250 and not verdict.get("insufficient_evidence") and verdict.get("reason")!="insufficient_evidence"
    if not verdict["valid"]:
        verdict.update(passed=False,reason="clock_overrun" if out["peak_lag_ms"]>250 else "insufficient_evidence")
    elif not legal:verdict["reason"]=out["termination"] or "deadline"
    verdict.update(end_tick=n,termination=out["termination"],requests=len(h),claim=claim,peak_lag_ms=out["peak_lag_ms"])
    return verdict


def run_one(root,c,external=None):
    t0=time.perf_counter()
    d=root/"episodes"/c["episode_id"]
    d.mkdir(parents=True)
    write(d/"case.json",c)
    info={k:c[k] for k in (*KEYS,"mode","controller_hash","units","episode_id","asset_id","physical_variant_id","prompt_hash")}
    try:
        env=importlib.import_module("benchmark.pairing."+MODULE[c["task"]]).Env(c)
        phys=physical(env)
        info.update(physics_hash=identity(phys),implementation_hash=identity([c["controller_hash"],phys]))
        write(d/"initial.json",phys)
        client=Client(external)
        try:out=clean(interact(env,c,client))
        finally:client.close()
        lines(d/"public.jsonl",out.pop("public_log"))
        write(d/"outcome.json",out)
        e=env.evidence()
        try:b=encode(e)
        except TypeError:e=clean(e);b=encode(e)
        (d/"signals.json.gz").write_bytes(gzip.compress(b,compresslevel=1,mtime=0))
        lines(d/"events.jsonl",event_log(c,out,e))
        result=grade(c,json.loads(b),out)
        info.update(result)
        write(d/"score.json",result)
    except Exception as err:
        info.update(valid=False,passed=False,reason="infrastructure:"+type(err).__name__,checks={})
        (d/"error.txt").write_text(traceback.format_exc(),encoding="utf8")
    info["wall_s"]=round(time.perf_counter()-t0,4)
    return info


def summary_table(rows):
    table={}
    for row in rows:
        group="/".join(map(str,(row["task"],row["mode"],row["clock"],row["budget"],row["variant"])))
        table.setdefault(group,[]).append(row)
    return {k:summarize(v) for k,v in sorted(table.items())}


def run(contract,track,n,clocks,modes,budget,jobs,external=None):
    import platform
    require(1<=n<=10 and track in ("base","weights","belt") and set(modes)<=set(public.MODES),"design")
    plan=list(matrix(contract,track,n,clocks,modes,budget))
    require(plan and jobs>0 and (not (set(clocks)-{"0"}) or jobs==1),"serial clocks")
    if external:
        require(len(modes)==1 and modes[0] in ("rule","delegated","default","open","masked")
                and Path(external[0]).is_file(),"external client")
        for c in plan:
            c["policy_hash"]=identity([c["mode"],c["prompt_hash"],
                    [sha(Path(x).read_bytes()) if Path(x).is_file() else x for x in external]])
    index(plan)
    random.Random(273).shuffle(plan)
    run_id=uid(track)
    target=exchange()/"results"/"mujoco"
    target.mkdir(exist_ok=True,parents=True)
    folder=target/("."+run_id)
    folder.mkdir()
    print("starting",run_id,len(plan),flush=True)
    lines_=dict(run_id=run_id,protocol=PROTOCOL,contract_sha256=contract.name,engine="mujoco",
          version=mj.__version__,numpy=np.__version__,python=sys.version.split()[0],cpu=platform.processor(),
          os=platform.platform(),units=UNITS,source_commit=rev(),track=track,plan_hash=identity(plan),
          configuration=dict(n=n,clocks=clocks,modes=modes,budget=budget,jobs=jobs,order_seed=273),
          command=sys.argv,infra_ms=250,clock_domain="monotonic decision latency only; skill ticks unscaled",
          source={p.relative_to(BASE).as_posix():sha(p.read_bytes()) for p in BASE.rglob("*.py")})
    write(folder/"run.json",lines_)
    write(folder/"plan.json",plan)
    result=[]
    with exclusive() if set(clocks)-{"0"} else contextlib.nullcontext():
        with ProcessPoolExecutor(jobs) as pool:
            jobs_=[pool.submit(run_one,folder,c,external) for c in plan]
            for f in as_completed(jobs_):
                r=f.result()
                result.append(r)
                print(len(result),r["task"],r["variant"],r["seed"],r["mode"],r["clock"],r["valid"],r["passed"],r["reason"],r["wall_s"],flush=True)
    lines(folder/"episodes.jsonl",result)
    write(folder/"summary.json",dict(total=summarize(result),cells=summary_table(result)))
    path=freeze(folder,target/run_id)
    print(path,summarize(result))
    return path
