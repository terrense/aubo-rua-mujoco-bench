"""Private, explicit development manifests. No stochastic choices in the executor."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import hashlib, json, itertools, math, re
from . import ROOT, PROTOCOL
from catalog import resolve

PILOT = ("B01","C04","D01","D06","H02")
SEEDS = [(l,1000+12*l+i) for l in range(5) for i in range(2)]
WEIGHTS = {"m045":{"payload":.045}, "m075":{"payload":.075},
           "left_light":{"load0":.078,"load1":.151},"right_light":{"load0":.151,"load1":.078}}
BASE = "d86f5886f9c66f6ce7fab74f0701491116a20c76"
def canonical(x):
    return json.dumps(x,allow_nan=False,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()

def digest(x):
    return hashlib.sha256(canonical(x)).hexdigest()

def read(p):return json.loads(Path(p).read_bytes())
def write(p,x):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("xb") as f:f.write(canonical(x)+b"\n")

def manifest(case):
    c=dict(case)
    for k in ("code","layout","seed","variant","replicate"):
        if k not in c: raise ValueError("missing "+k)
    code=c["code"]
    if not all(type(c[k]) is int for k in ("layout","seed","replicate")) or not 0<=c["replicate"]<=100000:
        raise ValueError("invalid ordinal")
    src=resolve(code,c["layout"],c["seed"])
    cfg=dict(fault="normal",shape="round",lever_m=.0025,policy="expert",rho=0.,budget=48,
             deadline=30000,gentle=True,compliant=True,soft_tip=True,trigger=.155,
             offset=None,delay_ms=0.,purpose="pilot",review="provisional",profile="public-v1")
    if set(c)-set(cfg)-{"code","seed","layout","replicate","variant"}:raise ValueError("unknown field")
    r={**cfg,**c}
    if r["variant"] not in {"base",*WEIGHTS} or (r["variant"]!="base" and
       code!=("C04" if "payload" in WEIGHTS[r["variant"]] else "H02")):
        raise ValueError("variant mismatch")
    if r["fault"] not in ("normal","short","jam") or (r["fault"]!="normal" and code!="D01"):
        raise ValueError("fault scope")
    if (r["policy"] not in ("expert","feedback","open_loop","masked","category") or
        r["shape"] not in ("source","round") or r["lever_m"] not in (0.,.0025)
        or r["rho"] not in (0,.125,.25,1) or not .050<=r["trigger"]<.235 or
        type(r["deadline"])!=int or not 0<r["deadline"]<=48000 or type(r["budget"])!=int or
        r["budget"] not in (32,48,64) or not 0<=r["delay_ms"]<10000):
        raise ValueError("invalid plan")
    if r["offset"] is not None and (len(r["offset"])!=3 or not all(math.isfinite(x) for x in r["offset"])
        or r["offset"][2]!=0.):raise ValueError("offset")
    if any(type(r[x])!=bool for x in ("gentle","soft_tip","compliant")):raise ValueError("boolean parameter")
    if r["purpose"] not in ("pilot","weights","recovery","fixture","mic"):raise ValueError("unknown track")
    if r["policy"]!="expert" and code not in PILOT:raise ValueError("no public interface")
    if r["policy"]=="expert" and (r["fault"]!="normal" or r["rho"] or r["variant"]!="base"):
        raise ValueError("unsupported expert condition")
    if r["profile"] not in ("public-v1","loading-poll-125-v1"):raise ValueError("unsupported action profile")
    r["assets"]=src["assets"]
    r["source_case_id"]=src["case_id"]
    r["group_id"]=digest([PROTOCOL,src["case_id"]])
    r["fault_schedule_id"]=r["fault"]+("-"+str(round(1000*r["trigger"])) if r["fault"]=="jam" else "")
    r["case_id"]=digest([r["group_id"],r["variant"],r["fault_schedule_id"]])
    r["episode_id"]=code+"-"+digest(r)[:20]
    return r

def validate(rows):
    plan=[manifest(c) for c in rows]
    if not plan or len({r["episode_id"] for r in plan})!=len(plan):raise ValueError("empty or duplicate run key")
    return plan

def condition(code,l=0,seed=1000,variant="base",**options):
    return dict(code=code,layout=l,seed=seed,variant=variant,replicate=0,**options)

def matrix(name):
    small=name.endswith("-small")
    groups=SEEDS[:1] if small else SEEDS
    if name.startswith("expert"):
        return [condition(c,l,s) for c in PILOT for l,s in groups]+[condition(c) for c in ("A04","H06","D03")]
    if name.startswith("public"):
        return [condition(c,l,s,policy="feedback") for c in PILOT for l,s in groups]
    if name.startswith("weights"):
        policies=["feedback"] if "feedback" in name else ["open_loop","masked","category"] if "controls" in name else ["feedback","open_loop","masked","category"]
        return [condition("C04" if "payload" in w else "H02",l,s,k,policy=p,purpose="weights")
                for l,s in groups for p in policies for k,w in WEIGHTS.items()]
    if name.startswith("recovery") or name.startswith("timing"):
        clocks=[0.,.125,.25,1.] if name.startswith("timing") else [0.,1.]
        budgets=[32,48,64] if name.startswith("timing") else [48]
        return [condition("D01",l,s,fault=f,policy=p,rho=r,budget=b,trigger=round(.155+.004*(i%5),3),purpose="recovery")
                for i,(l,s) in enumerate(groups) for r,b,p,f in itertools.product(clocks,budgets,("feedback","open_loop"),("normal","short","jam"))]
    if name=="mic":
        return [condition(c,l,s,shape=shape,lever_m=lever,gentle=gentle,purpose="mic")
             for c in ("B01","D01") for l,s in [(0,1000),(1,1010)]
             for shape,lever,gentle in itertools.product(("source","round"),(0.,.0025),([True] if c=="B01" else [False,True]))]
    if name=="fixture":
        return [condition(c,purpose="fixture",**{k:v}) for c,k in (("F02","soft_tip"),("H04","compliant")) for v in (True,False)]
    raise ValueError(name)

def pack(keys,out):
    from factorybench.compile import convert,mj
    out=Path(out)
    (out/"meshes").mkdir(exist_ok=False,parents=True)
    entries=[convert((k,out)) for k in sorted(set(keys))]
    ref={r["case_id"]:r["sha256"] for r in read(ROOT/"evidence/starts.json")["starts"]}
    if any(item["sha256"]!=ref[item["case_id"]] for item in entries): raise ValueError("source scene hash")
    write(out/"manifest.json",dict(format="rua-factorybench/paired-0.2",compiler=mj.__version__,audit_only=False,starts=entries))

def transform(original,r):
    """Called only after source digest and catalog verification; returns private audit diff."""
    from factorybench.reset import sha
    from functools import lru_cache
    if original["case_id"]!=r["source_case_id"] or sha(original)!=pins()[original["case_id"]]:
        raise ValueError("unverified source")
    scene=deepcopy(original)
    bodies={b["name"]:b for b in scene["bodies"]}
    loads=WEIGHTS.get(r["variant"],{})
    changed=[]
    if 'load0' in loads:
        box=deepcopy(next(b for n,b in bodies.items() if n in loads and b["geoms"][0]["kind"]=="box"))
        for n in loads:
            b=bodies[n]
            old=deepcopy(b)
            j=b["joints"][0]
            g=next(g for g in b["geoms"] if any(g["mask"]))
            visual=next(g for g in b["geoms"] if not any(g["mask"]))
            for k in ("mass","inertia","axes","com","geoms"):
                b[k]=deepcopy(box[k])
            for t,source in zip(b["geoms"],[g,visual]):
                t.update(id=source["id"],name=source["name"])
            b["xyz"][2]=j["anchor"][2]=scene["qpos"][j["q_index"]+2]=box["xyz"][2]
            changed.append(dict(body=n,old=old,new=b))
    # The v0.2.1 shell selector includes *source* mass. Resolve the collision proxy
    # before changing a 62 g microphone, otherwise both branches silently get a different shell.
    if "payload" in loads and "018_microphone" in r["assets"]:
        from factorybench.microphone import refine
        before=deepcopy(bodies["payload"]["geoms"])
        if not refine(scene,r["shape"]):raise ValueError("018 shell identity")
        changed.append(dict(field="payload.geoms",old=before,new=bodies["payload"]["geoms"]))
    for n,m in loads.items():
        b=bodies[n]
        if "load0" not in loads:changed.append(dict(body=n,old=deepcopy(b),new=b))
        b["inertia"]=[float(x*m/b["mass"]) for x in b["inertia"]]
        b["mass"]=m
    if r["fault"]=="jam":
        j=next(j for j in bodies["carrier"]["joints"] if j["name"]=="belt_x")
        if not j["limits"] or not j["limits"][0]<r["trigger"]<j["limits"][1]: raise ValueError("belt range")
        changed.append(dict(field="carrier.belt_x.limits",old=j["limits"],new=[j["limits"][0],r["trigger"]]))
        j["limits"]=changed[-1]["new"]
    masses={n:b["mass"] for n,b in bodies.items() if any(j["kind"]=="free" for j in b["joints"])}
    return scene,dict(source_sha256=sha(original),transformed_sha256=sha(scene),changes=changed,mass_kg=masses)

from functools import lru_cache
@lru_cache(maxsize=1)
def pins():
    return {r["case_id"]:r["sha256"] for r in read(ROOT/"evidence/starts.json")["starts"]}

def plan_run(root,rows,*,resume=False):
    root=Path(root)
    normalized=validate(rows)
    file=root/"plan.json"
    plan=dict(protocol=PROTOCOL,base=BASE,status="provisional",episodes=normalized)
    if root.exists():
        if not resume or not file.is_file() or read(file)!=plan: raise FileExistsError("refuse plan conflict")
    else:
        root.mkdir(parents=True)
        write(file,plan)
    if not (root/"pack/manifest.json").exists():
        import uuid
        temp=root/("compiling-"+uuid.uuid4().hex[:10])
        pack([(x["code"],x["layout"],x["seed"]) for x in normalized],temp)
        temp.rename(root/"pack")
    from factorybench.reset import read as read_pack,sha
    expected={r["source_case_id"] for r in normalized}
    actual={s["case_id"]:sha(s) for s in read_pack(root/"pack")}
    if set(actual)!=expected or any(pins()[k]!=v for k,v in actual.items()):raise ValueError("unverified cached pack")
    return normalized

