"""Check manifest, request lineage, raw physical regrades and paired denominators."""
from collections import defaultdict
from .runner import *
from .shared.wire import checked_run
from .shared import intervals
from .authority import verify_authority

def report_dir(prefix):
    p=RUNS/uid(prefix)
    p.mkdir(exist_ok=False)
    return p


def regrade(root):
    cfg,rows,source=checked_run(root)
    contract=select(cfg["contract_sha256"])
    selftest(contract)
    for f in (contract/"judge").glob("*.py"):
        require((BASE/"shared"/f.name).read_bytes()==f.read_bytes(),"use exact judge version")
    plans=read(root/"plan.json")
    require(identity(plans)==cfg["plan_hash"],"plan hash")
    plan=index(plans)
    specs={x["case_id"]:x for x in records(contract/"dev_cases.jsonl")}
    dest=report_dir("regrade")
    result=[]
    agency=[]
    for r in rows:
        ep=r["episode_id"]
        require(ep.isalnum() and len(ep)==20,"episode id")
        d=root/"episodes"/ep
        c=read(d/"case.json")
        require(c==plan[key(r)] and all(c[k]==v for k,v in specs[c["case_id"]].items()),"case lineage")
        interface=public.interface(c,c["mode"])
        require(identity(interface)==c["prompt_hash"],"observation track")
        if (d/"error.txt").exists():
            result.append(dict(id=ep,insufficient_evidence=True,reason=r["reason"]))
            continue
        require(identity(read(d/"initial.json"))==r["physics_hash"],"initial physics")
        out=read(d/"outcome.json")
        events=records(d/"events.jsonl")
        raw=json.loads(gzip.decompress((d/"signals.json.gz").read_bytes()))
        require(events==event_log(c,out,raw),"event timing")
        log=records(d/"public.jsonl")
        require(len(log)==len(out["history"]),"missing turns")
        elapsed=0; charged=0
        rho={"0":0,"1/8":.125,"1/4":.25,"1":1}[c["clock"]]
        for i,(pub,h) in enumerate(zip(log,out["history"])):
            elapsed+=pub["elapsed_ns"]
            charged+=pub["age_ticks"]
            require(charged==int(elapsed*rho/2000000),"round clock mismatch")
            # No future state, judge field or answer can be forwarded.
            o=h["obs"]
            require(o==dict(**interface,sensors=public.filter_signals(c["task"],o["sensors"],c["mode"]),
                          remaining=c["budget"]-i,obs_seq=i,sample_tick=o["sample_tick"],delivery_tick=o["sample_tick"]),"client projection")
            require(pub["elapsed_ns"]>=0 and abs(pub["elapsed_ns"]/1e6-pub["latency_ms"])<1e-4,"wall time")
            if c["mode"]=="open":
                selected={k:v for k,v in h["request"].items() if k not in ("request_id","obs_seq")}
                require(out["schedule"][i]==selected,"feedback in scheduled policy")
            require(all(pub[k]==v for k,v in h.items()),"different client observation")
            require(pub["age_ticks"]==h["tick"]-h["obs"]["sample_tick"] and
                    pub["visible_to_client"]==(c["mode"]!="open" or not i),"decision time")
        require(sum(step["age_ticks"] for step in log)==int(elapsed*rho/2000000),"waiting clock mismatch")
        if out["end_tick"] and c["task"] in ("D01","D06"):
            actor=verify_authority(c,raw,out)
            agency.append(dict(id=ep,variant=c["variant"],mode=c["mode"],seed=c["seed"],
                               clock=c["clock"],budget=c["budget"],**actor))
        score=grade(c,raw,out)
        require(score==read(d/"score.json") and all(r.get(k)==v for k,v in score.items()),"verdict mismatch "+ep)
        result.append(dict(id=ep,passed=score["passed"],match=True,valid=score["valid"]))
    lines(dest/"authority.jsonl",agency)
    write(dest/"summary.json",dict(authority_checked=len(agency),authority_invalid=sum(not x["valid"] for x in agency),source=source,run_id=cfg["run_id"],count=len(rows),
            matched=sum(r.get("match",False) for r in result),results=result))
    print(dest,len(rows),sum(r.get("match",False) for r in result), "authority errors",sum(not x["valid"] for x in agency),flush=True)
    require(all(x["valid"] for x in agency),"check physical authority mismatches in "+str(dest))
    return dest


def strata(r):
    return tuple(r[k] for k in ("contract_sha256","policy_hash","permissions","replicate","controller_hash",
                                "prompt_hash","limit_ticks"))


def groups(rows):
    buckets=defaultdict(list)
    for r in rows:
        buckets[r["task"],r["group_id"],r["mode"],r["clock"],r["budget"],r["variant"]=="base",strata(r)].append(r)
    totals=defaultdict(list)
    for (t,g,m,clock,budget,baseline,config),rs in buckets.items():
        paired=rs[0]["variant"]!="base"
        scales=paired and t in ("H02","C04")
        needed=({"low","high"} if scales else {"normal","miss","jam"}) if paired else {"base"}
        ok=len(rs)==len(needed) and set(r["variant"] for r in rs)==needed and all(r["valid"] for r in rs)
        totals[f"{t}/{m}/{clock}/{budget}/"+("base" if baseline else "paired")].append(dict(group_id=g,configuration=identity(config),complete=ok,
            passed=ok and all(r["passed"] for r in rs),
            both_decisions_correct=bool(scales and ok and all(r["choice"]==r["target"] for r in rs)),
            flipped=bool(scales and ok and len({r["choice"] for r in rs})==2 and all(r["choice"] is not None for r in rs))))
    return {t:dict(denominator=len(items),valid_complete=sum(x["complete"] for x in items),
             all_pass=sum(x["passed"] for x in items),both_correct=sum(x["both_decisions_correct"] for x in items),
             flipped=sum(x["flipped"] for x in items),groups=items) for t,items in totals.items()}


def aggregate(paths):
    dest=report_dir("analysis")
    all_=[]; provenance={}; probes=[]
    for root in paths:
        cfg,rows,src=checked_run(root)
        provenance[cfg["run_id"]]=src
        all_.extend(rows)
        if cfg["track"]=="weights":
            by=defaultdict(list)
            for r in rows:
                h=records(root/"episodes"/r["episode_id"]/"public.jsonl")
                prefix=[]
                for step in h:
                    o=step["obs"]
                    visible=any(o["sensors"].get(k)!=None for k in ("scale_N","scale_kg"))
                    if visible:break
                    prefix.append([o,step["request"].get("skill"),step["reply"]])
                    if step["request"].get("skill")=="read_scale":break
                semantic=[[{k:v for k,v in o.items() if k not in ("sample_tick","delivery_tick")},act,reply]
                              for o,act,reply in prefix]
                by[r["group_id"],r["mode"],r["clock"],r["budget"],strata(r)].append(
                    (identity(prefix),identity(semantic)))
            probes.extend(dict(group=g,mode=m,clock=rho,budget=budget,configuration=identity(config),
                        equal=len(x)==2 and x[0][0]==x[1][0],semantic_equal=len(x)==2 and x[0][1]==x[1][1])
                          for (g,m,rho,budget,config),x in by.items())
    index(all_)
    require(len({r["contract_sha256"] for r in all_})==1,"mixed contracts")
    write(dest/"report.json",dict(sources=provenance,summary=summarize(all_),cells=summary_table(all_),
              groups=groups(all_),weight_prefix=probes))
    print(dest,summarize(all_))


def compare_runs(left,right):
    result=compare(left,right)
    dest=report_dir("compare")
    lines(dest/"differences.jsonl",result.pop("rows"))
    write(dest/"summary.json",result)
    print(dest,result)


def doctor():
    import importlib.metadata as md
    print(sys.version,rev(),exchange())
    for name in ("mujoco","numpy","Pillow","imageio-ffmpeg"):
        print(name,md.version(name))
    print("READY contracts",[x.parent.name for x in (exchange()/"contracts").glob("*/READY")])
    print("Isaac candidates",[x.parent.name for x in (exchange()/"results"/"isaac").glob("*/READY")])
