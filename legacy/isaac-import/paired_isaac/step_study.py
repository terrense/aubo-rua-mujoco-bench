"""Reconstruct transport equivalence, driver timings and unscored single-site probes."""
from pathlib import Path
import argparse
import numpy as np
from .exchange import hashfile,require,safe_id
from .plans import read,write
from .clock_breakdown import COLUMNS,stats


def driver_table(files):
    rows=[]
    match=None
    for path in files:
        v=read(path)
        key=tuple(v[k] for k in ("gpu_uuid_sha256","gpu_name","ptx_sha256","driver_api_version",
                                 "batch","warmup","unit","cuda_launch_blocking"))
        if match is None:match=key
        require(key==match and v["scope"]=="diagnostic_only" and v["unit"]=="us_per_operation",
                "unmatched driver comparison")
        require(set(v["timings"])=={"launch_sync","batch_sync","empty_sync","batch_event","batch_submit"}
                and all(s["n"]==500 and 0<=s["p50"]<=s["p95"] for s in v["timings"].values()),
                "invalid driver samples")
        rows.append(dict(file=path.name,sha256=hashfile(path),
                         **{k:x for k,x in v.items() if k!="gpu_uuid_sha256"}))
    require([(x["platform"],x["wsl"]) for x in rows]==[
        ("Windows",False),("Linux",True),("Linux",True),("Windows",False)],
        "expected Windows/WSL/WSL/Windows")
    return rows


def compare_arrays(a,b):
    expected={"tick","q0","v0","q","v","ctrl","drives","contacts","detail","roll",
              "roll_clearance_m","roll_blocked","roll_jaws"}
    with np.load(a,allow_pickle=False) as x,np.load(b,allow_pickle=False) as y:
        require(set(x.files)==set(y.files)==expected,"missing physics arrays")
        different=[]
        for k in sorted(expected):
            left,right=x[k],y[k]
            if not (left.dtype==right.dtype and left.shape==right.shape and
                    np.isfinite(left).all() and left.tobytes()==right.tobytes()):
                different.append(k)
        return dict(checked=sorted(expected),byte_differences=different,
                    ticks=len(x["tick"]),contact_rows=len(x["contacts"]),
                    moving=bool(np.ptp(x["ctrl"][:,0])>0))


def summarize(folder):
    backend=read(folder/"backend.json")
    episode,=backend["episode_ids"]
    station=folder/safe_id(episode)
    settings=read(folder/"probe-settings.json")
    tel=folder.with_suffix(".telemetry.json")
    telemetry=read(tel)
    n=backend["probe"]
    require(n==backend["timing_probe_ticks"]==420 and backend["pipeline"] and backend["dynamics"]
            and backend["dt_s"]==.002 and backend["tasks"]==["D01"] and backend["broadphase"]=="GPU"
            and settings["api"]=="world" and not settings["trace"]
            and read(station/"end.json")["status"]=="probe" and (folder/"completed.json").is_file()
            and telemetry["process_code"]==0 and not telemetry["terminal_errors"]
            and telemetry["samples"][0]["util_pct"]<=25,"invalid characterization")
    path=folder/"step-cost.npz"
    with np.load(path,allow_pickle=False) as a:
        ns=a["ns"]
        require(ns.shape==(n,7) and np.all(np.diff(ns.ravel())>=0) and a["names"].tolist()==COLUMNS,
                "invalid probe timeline")
    phase=np.diff(ns[64:],axis=1)/1e6
    counters=folder/"transport.json"
    config=backend.get("transport",dict(affinity=None,buffers=False,cached=False))
    return station/"physics.npz",dict(name=folder.name,physics_sha256=hashfile(station/"physics.npz"),
              spec_sha256=hashfile(station/"spec.json"),backend_sha256=hashfile(folder/"backend.json"),
              cost_sha256=hashfile(path),telemetry_sha256=hashfile(tel),transport=config,
              counters=read(counters) if counters.is_file() else None,
              requested_threads=settings["requested_threads"],settings=backend["runtime_settings"],
              step_ms=stats(phase[:,2]),tick_ms=stats(phase.sum(axis=1)),
              phase_medians_ms=dict(zip(COLUMNS[1:],np.median(phase,axis=0).tolist())))


def study(root,prefix):
    tags=("base-01","nostats-01","dispatch-01","th1-01","th0-01","base-02","equal-01",
          "equal-base","opt-01","pcore-01","buf-01","opt-02")
    traces={}
    rows=[]
    for t in tags:
        path,row=summarize(root/(prefix+t))
        traces[t]=path
        rows.append(row)
    require(len({r["spec_sha256"] for r in rows})==1,"unmatched condition")
    for r in rows:
        is_check=r["name"].startswith(prefix+"equal-")
        require((r["counters"] or {}).get("verified_targets",0)==(420 if is_check else 0),
                "target verification mismatch")
    equal=compare_arrays(traces["equal-base"],traces["equal-01"])
    require(equal["moving"] and equal["ticks"]==420 and equal["contact_rows"]>0,
            "empty movement comparison")
    return dict(scope="non-scoring sequential diagnostics, no policy, no timing qualification",
                excluded_initial_ticks=64,characterization=rows,drive_equivalence=equal,
                hold_equivalence=compare_arrays(traces["base-01"],traces["opt-01"]),
                driver=driver_table([root/(prefix+"driver-"+k+".json")
                                     for k in ("native1","wsl1","wsl2","native2")]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,default=Path("runs"))
    p.add_argument("--prefix",default="step5-")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=study(a.runs,a.prefix)
    write(a.out,result)
    for key in ("drive_equivalence","hold_equivalence"):
        print(key,result[key])
    if result["drive_equivalence"]["byte_differences"] or result["hold_equivalence"]["byte_differences"]:
        raise SystemExit(1)
