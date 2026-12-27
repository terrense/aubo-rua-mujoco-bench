"""Regrade archived witnesses, remove one required signal, and compile the offline gallery."""
import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path
import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from .run import DEST, SEEDS, CODES, record_path, engine, mark, digest, save, load, FAMILIES


def invalidate(code,e):
    """Counterexamples in evidence space only. Never call these simulated trials."""
    if code[0] in "CD":
        freight_fault(code,e)
    elif code[0] in "BF":
        if code in ('B01','B02'):
            for row in e['samples']:
                row[1]=0 # remove donor grip
        elif code=='B03':
            e['segments'][1]['valid_grip']=False
        elif code=='B04':
            e['read_deg'] *= -1
        elif code=='B05':
            for row in e['segments']:row['second_grip']=False
        elif code=='B06':
            for row in e['segments']:row['over_goal']=False
        else:
            column = dict(F01=0,F02=1,F03=11,F04=16,F05=5,F06=17)[code]
            for row in e['samples']:row[1+column]=0
    elif code[0] in "EG":
        for obj in e['objects'].values():
            obj['final'][0] += .080
    elif code=="A01":
        e["displacement"]=.023
    elif code=="A02":
        e["second_gap"]=.017
    elif code=="A03":
        e["grips"].reverse()
    elif code=="A04":
        e["skew_s"]=.095
    elif code=="A05":
        e["yaw_error"]=.44
    elif code=="A06":
        e["open_before"]=.015
    elif code=="H01":
        e["read_m"]=0.
    elif code=="H02":
        e["kept_delta"]=.1
    elif code=="H03":
        e["scan_alignment"]=0.
    elif code=="H04":
        e["hard"]=1-e["hard"]
    elif code=="H05":
        e["z"][0]+=.015
    elif code=="H06":
        e["hold_s"]=.05


def freight_fault(c,e):
    if c=='C01': e['position'][0] += .03
    if c=='C02': e['drives'][-1]['surface'] = 2
    if c=='C03': e['angles_deg'] -= 90
    if c=='C04': e['mass_g'] = 45 if e['mass_g'] > 60 else 84
    if c=='C05': e['grips'][-1]['time']=e['drives'][1]['time']-.1
    if c=='C06': e['rack_clear_s']=0.
    if c=='D01': e['optical']=False
    if c=='D02': e['home_approach'][-1]=2
    if c=='D03': e['scan']['reads']=249
    if c=='D04': e['sort_rgb']=[1,0,0] if e['sort_rgb'][1]>e['sort_rgb'][0] else [0,1,0]
    if c=='D05': e['sensor_events']['rework_through'] = e['sensor_events']['return_stop']+.01
    if c=='D06': e['withdraw'][1][0] = .55


def audit_task(root, code):
    poses=set()
    starts=set()
    cases=[]
    module=engine(code)
    for seed in SEEDS:
        path=record_path(root,code,seed)
        r=load(path)
        if (r["code"],r["seed"],r["task"])!=(code,seed,module.TASKS[code]):
            raise ValueError(f"{path}: stale template")
        checks=mark(code,r["evidence"])
        if checks!=r["checks"] or r["passed"]!=all(checks.values()):
            raise ValueError(f"{path}: incorrect verdict")
        altered=deepcopy(r["evidence"])
        invalidate(code,altered)
        errors=[label for label,ok in mark(code,altered).items() if not ok]
        if r["passed"] and not errors:
            raise ValueError(f"{path}: accepted corrupted witness")
        with np.load(path.with_suffix(".npz"),allow_pickle=False) as src:
            a=dict(src)
        time=a["time"]
        q=a["qpos"]
        if (digest(a)!=r["trajectory_sha256"] or len(time)!=r["frames"] or np.any(np.diff(time)<=0)
                or abs(time[-1]-time[0]-r["duration_s"])>1e-5 or not np.isfinite(q).all()
                or len(q)!=len(time) or np.ptp(q[:,:16],axis=0).max()<.01):
            raise ValueError(f"{path}: motion not reproducible")
        poses.add(tuple(np.round(q[0],7)))
        starts.add(json.dumps(r["initial"],sort_keys=True))
        cases.append({**{k:r[k] for k in ("seed","initial","checks","duration_s","passed","trajectory_sha256")},
                      "rejected_by":errors})
        if seed==11:
            m=module.model(code,seed)
            if m.neq or m.nq!=q.shape[1] or abs(m.opt.timestep-.002)>1e-8:
                raise ValueError(f"{code}: model contract")
            events=[[round(max(0,t-time[0]),4), text] for t,text in r["events"]]
    if len(poses)!=len(SEEDS) or len(starts)!=len(SEEDS):
        raise ValueError(f"{code}: duplicate initial state")
    return dict(code=code, family=FAMILIES[code[0]], **r["task"], events=events, cases=cases)


def media(job):
    import imageio_ffmpeg as ff
    root,t=job
    code=t["code"]
    path=root / "videos" / (code+".mp4")
    poster=root / "posters" / (code+".jpg")
    if not poster.is_file() or not poster.stat().st_size:
        raise ValueError(code+" missing poster")
    n,sec=ff.count_frames_and_secs(str(path))
    if abs(n-((t["cases"][0]["duration_s"]+1)*15+1))>1.1 or abs(n/15-sec)>.1:
        raise ValueError(f"{code} unexpected film duration {n} {sec}")
    return dict(code=code,frames=n,duration_s=round(n/15,4),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def build(root,check_films):
    tasks=[audit_task(root,c) for c in CODES]
    if len({t["goal"] for t in tasks})!=48:
        raise ValueError("duplicate work order")
    rows=[dict(code=t["code"],family=t["family"],title=t["title"],arms=t["arms"],agv=t["agv"],
               seed=x["seed"],passed=x["passed"],sim_s=x["duration_s"],criteria=len(x["checks"]),
               negative_rejected=bool(x["rejected_by"]),state_sha256=x["trajectory_sha256"])
          for t in tasks for x in t["cases"]]
    report=dict(tasks=len(tasks),cases=len(rows),passed=sum(x["passed"] for x in rows),
                distinct_resets_per_task=len(SEEDS),negative_rejected=sum(x["negative_rejected"] for x in rows),
                one_active_arm=sum("i5H" not in t["arms"] for t in tasks),active_agv=sum(t["agv"] for t in tasks),
                rule_only=True, seeds=SEEDS)
    print(report,flush=True)
    if check_films:
        with ThreadPoolExecutor(2) as ex:
            films=list(ex.map(media,[(root,t) for t in tasks]))
        print(len(films),"films",sum(t["frames"] for t in films),"decoded frames",flush=True)
        save(root/"media.json",films)
    save(root/"catalog.json",dict(summary=report,tasks=tasks))
    with (root/"results.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    data=json.dumps(tasks,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    template=Path(__file__).with_name("view.html").read_text(encoding="utf-8")
    (root/"index.html").write_bytes((template.replace("@@DATA@@",data)+"\n").encode())
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEST)
    p.add_argument("--films",action="store_true")
    args=p.parse_args()
    build(args.root,args.films)
