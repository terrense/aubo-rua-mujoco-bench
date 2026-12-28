"""Engine-neutral interchange, standard library only. No score is read from a receipt."""
import hashlib
import json
import math
from pathlib import Path

PROTOCOL = "rfb-paired-v1"
UNITS = ["m","kg","s","rad","N","WXYZ"]
KEYS = ("protocol","contract_sha256","task","layout","seed","variant","fault_schedule_id","replicate",
        "spec_hash","policy_hash","permissions","clock","budget","limit_ticks","group_id","case_id")
FIELDS = ("episode_id","tick","phase","kind","source","actor","value","unit","raw_ref")


def encode(x):
    return (json.dumps(x,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(",",":"))+"\n").encode()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def identity(x):
    return sha(encode(x))


def write(path,x):
    path.write_bytes(encode(x))


def lines(path,rows):
    path.write_bytes(b"".join(map(encode,rows)))


def read(path):
    return json.loads(path.read_bytes())


def records(path):
    return [json.loads(x) for x in path.read_bytes().splitlines() if x]


def require(condition,msg):
    if not condition:
        raise ValueError(msg)


def sums(root):
    entries=[]
    for p in sorted(root.rglob("*"), key=lambda p:p.relative_to(root).as_posix()):
        require(not p.is_symlink(),"link in package")
        if p.is_file() and p not in (root/"SHA256SUMS",root/"READY") and "__pycache__" not in p.parts:
            entries.append(sha(p.read_bytes())+"  "+p.relative_to(root).as_posix()+"\n")
    return "".join(entries).encode()


def verify(root,contract=False,ready=True):
    root=Path(root)
    b=(root/"SHA256SUMS").read_bytes()
    require(sums(root)==b,"integrity mismatch")
    digest=sha(b)
    if ready:
        require((root/"READY").read_text().strip()==digest,"not READY")
    if contract:
        require(root.name==digest or not ready,"contract key")
        m=read(root/"manifest.json")
        require(m["protocol"]==PROTOCOL and m["units"]==UNITS,"incompatible version/units")
    return digest


def key(r):
    for f in KEYS:
        require(f in r and r[f] is not None,"missing key "+f)
    require(r["protocol"]==PROTOCOL and r["units"]==UNITS,"protocol/units")
    require(all(type(r[k]) is int and r[k]>=0 for k in ("layout","seed","replicate","budget","limit_ticks")),"key type")
    require(r["clock"] in ("0","1/8","1/4","1"),"clock")
    return tuple(r[k] for k in KEYS)


def index(rows):
    out={}
    for r in rows:
        k=key(r)
        require(k not in out,"duplicate pair key")
        out[k]=r
    return out


def checked_run(path):
    path=Path(path)
    filehash=verify(path)
    cfg=read(path/"run.json")
    require(cfg["protocol"]==PROTOCOL and cfg["units"]==UNITS,"protocol/units")
    rows=records(path/"episodes.jsonl")
    plan=read(path/"plan.json")
    require(len(rows)==len(plan) and set(index(rows))==set(index(plan)),"plan coverage")
    for r in rows:
        require(r["contract_sha256"]==cfg["contract_sha256"],"wrong contract")
        require(type(r["valid"]) is bool and type(r["passed"]) is bool,"untyped outcome")
    return cfg,rows,filehash


def compare_rows(left,right):
    a,b=index(left),index(right)
    result=[]
    cells={"both":0,"mujoco_only":0,"isaac_only":0,"neither":0,"unpaired":0,"invalid":0}
    for k in sorted(set(a)|set(b)):
        x,y=a.get(k),b.get(k)
        r=x or y
        dif=[]
        if x is None or y is None:
            cell="unpaired"
            reason="missing_isaac" if x else "missing_mujoco"
            near=[u for u in (right if x else left) if all(u[f]==r[f] for f in
                  ("task","layout","seed","variant","replicate"))]
            if near:
                dif=min(([f for f in KEYS if u[f]!=r[f]] for u in near),key=len)
                reason="different:"+",".join(dif)
        elif not (x["valid"] and y["valid"]):
            cell,reason="invalid","insufficient_evidence_or_infra"
        else:
            cell=("both" if y["passed"] else "mujoco_only") if x["passed"] else ("isaac_only" if y["passed"] else "neither")
            for f in ("implementation_hash","controller_hash","physics_hash","asset_id","physical_variant_id",
                      "delivered","isolated","drive_enabled","end_tick","alarm_off_ms","checks"):
                if f not in x or f not in y or x.get(f)!=y.get(f):
                    dif.append(f)
            reason=next((c for c in sorted(set(x["checks"])|set(y["checks"]))
                         if x["checks"].get(c)!=y["checks"].get(c)),None)
        cells[cell]+=1
        result.append(dict(zip(KEYS,k),cell=cell,reason=reason,differences=dif,
                           mujoco=x and x.get("episode_id"),isaac=y and y.get("episode_id"),
                           observations=[{f:z.get(f) for f in ("end_tick","alarm_off_ms","reason","checks")} if z else None for z in (x,y)]))
    return {"cells":cells,"rows":result}


def window(x):
    return .253<x<.405


def status(x,v,drive,rim):
    return dict(motion_stopped=abs(v)<.004,drive_enabled=bool(drive),
                rim_visible=bool(rim),center_in_pick_window=window(x))


def selftest(root):
    from .intervals import evaluate
    expected=read(root/"expected.json")
    result={}
    import gzip
    for f in sorted((root/"fixtures").glob("*.json.gz")):
        v=json.loads(gzip.decompress(f.read_bytes()))
        y=evaluate(v["task"],v["data"])
        require(encode(y)==encode(expected[v["id"]]),"fixture "+v["id"])
        result[v["id"]]=y["passed"]
    require(result and set(result)==set(expected),"fixture coverage")
    return result


def compare(left,right=None):
    c,x,h=checked_run(left)
    require(c["engine"]=="mujoco","expect mujoco on left")
    y=[]; z=None
    if right:
        d,y,z=checked_run(right)
        require(d["engine"]=="isaac" and d["contract_sha256"]==c["contract_sha256"],"contract/engine")
    return dict(sources=[h,z],**compare_rows(x,y))
