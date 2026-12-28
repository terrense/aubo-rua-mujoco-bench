"""Small human and machine indexes. All experiment directories remain read-only."""
from .audit import *
import argparse,csv
from collections import Counter


def paired_delta(rows,mode,other,seed=49):
    # Cluster whole sibling sets. Descriptive resampling interval, not a power claim.
    a={}; b={}
    for r in rows:
        if not r["valid"]:continue
        if r["mode"] not in (mode,other):continue
        d=a if r["mode"]==mode else b
        d.setdefault(r["group_id"],{})[(r["variant"],r["clock"])]=int(r["passed"])
    values=[]
    for g in sorted(a.keys()&b.keys()):
        if a[g].keys()!=b[g].keys():continue
        values.append(statistics.mean(a[g][k]-b[g][k] for k in a[g]))
    if not values:return None
    rng=random.Random(seed)
    ci=None
    if len(values)>=5:
        dist=sorted(statistics.mean(rng.choices(values,k=len(values))) for _ in range(2000))
        ci=[dist[49],dist[1949]]
    return dict(baseline=other,clusters=len(values),gap=statistics.mean(values),bootstrap95=ci)


def summary(rows):
    applicable=[r for r in rows if r["valid"]]
    def n(f):return sum(bool(f(x)) for x in applicable)
    normal=n(lambda r:r["variant"] in ("normal","miss"))
    jam=n(lambda r:r["variant"]=="jam" or r["task"]=="D06")
    def ratio(k,d):return {"k":k,"n":d,"fraction":k/d if d else None}
    summary_valid=summarize(applicable)
    summary_valid.update(planned=len(rows),ran=len(rows),invalid=len(rows)-len(applicable))
    miss=n(lambda r:r["variant"]=="miss")
    assignments=sum(r["variant"]=="miss" for r in rows)
    return dict(**summary_valid,
         failure_reasons=dict(Counter(r["reason"] for r in applicable if not r["passed"])),
         protection_reasons=dict(Counter("alarm_deadline" if r.get("alarm_tick") else "tray_limit"
                                   for r in applicable if r.get("protection"))),
         no_guard_rate=ratio(summary_valid["no_takeover_pass"],len(applicable)),
         without_automation=ratio(n(lambda r:r["passed"] and r.get("stop_actor") not in
                                    ("default","delegated","protection")),len(applicable)),
         residual_drive_rate=ratio(n(lambda r:r.get("drive_enabled")), n(lambda r:r.get("drive_enabled") is not None)),
         recovery_allocated=assignments,
         recovery_valid_pass=ratio(n(lambda r:r["variant"]=="miss" and r["passed"]),miss),
         trigger_rate=ratio(n(lambda r:r["variant"]=="miss" and r.get("triggered")),miss),
         peak_lag_ms=max((r.get("peak_lag_ms",0) for r in rows),default=0),
         compliant=ratio(n(lambda r:r["passed"]),len(applicable)),
         delivered_rate=ratio(n(lambda r:r.get("delivered")),len(applicable)-jam),
         isolation_rate=ratio(n(lambda r:r.get("isolated")),jam),
         premature_stop_rate=ratio(n(lambda r:r.get("false_stop")),normal),
         triggered_miss_reactive=ratio(n(lambda r:r.get("recovered") and r["passed"] and r["mode"]=="rule"),
             n(lambda r:r["variant"]=="miss" and r.get("triggered") and r["mode"]=="rule")),
         invalid_by_reason={k:sum(not r["valid"] and r["reason"]==k for r in rows)
                            for k in {r["reason"] for r in rows if not r["valid"]}},
         stop_actors={k:n(lambda r:r.get("stop_actor")==k) for k in ("agent","delegated","default","protection")},
         decisions=max((r.get("requests",0) for r in rows),default=0))


def split(rows):
    import itertools
    def cell(r):return tuple(r[k] for k in ("task","variant","mode","clock","budget"))
    return itertools.groupby(sorted(rows,key=cell),key=cell)


def collect(paths,output):
    all_rows=[]; batch=[]; timings=defaultdict(list)
    for path in paths:
        cfg,rows,h=checked_run(path)
        batch.append(dict(id=cfg["run_id"],digest=h,config=cfg["configuration"],track=cfg["track"],
                          command=cfg["command"],summary=summary(rows)))
        for r in rows:
            if not r["valid"]:continue
            file=path/"episodes"/r["episode_id"]/"public.jsonl"
            what=(r["task"],r["variant"],r["mode"],r["clock"],str(r["budget"]))
            timings["/".join(what)].extend((e["latency_ms"],e["age_ticks"]*2)
                       for e in records(file) if e["visible_to_client"])
        all_rows.extend(rows)
    index(all_rows)
    require(len({x["contract_sha256"] for x in all_rows})==1,"mixed version")
    cells=defaultdict(list)
    for x in all_rows:
        t=x["task"]
        suite="legacy_task" if x["variant"]=="base" else "controlled"
        label="/".join([t,suite,x["clock"],str(x["budget"])])
        cells[label].append(x)
    def dist(values):
        v=sorted(values)
        return dict(n=len(v),p50=v[math.ceil(.50*len(v))-1],p95=v[math.ceil(.95*len(v))-1],max=v[-1])
    durations={k:dict(round_trip_ms=dist(u[0] for u in seq),age_ms=dist(u[1] for u in seq))
               for k,seq in timings.items() if seq}
    results={}
    for label,rows in cells.items():
        for mode in {r["mode"] for r in rows}:
            require(len({strata(r) for r in rows if r["mode"]==mode})==1,"split distinct policies first")
        results[label]={k:summary([r for r in rows if r["mode"]==k]) for k in sorted({r["mode"] for r in rows})}
        results[label]["paired_differences"]=[delta for m in ("open","masked","delegated","default")
              if (delta:=paired_delta(rows,"rule",m))]
    output.mkdir(parents=True,exist_ok=False)
    write(output/"metrics.json",dict(batches=batch,unit="within-backend policy episode",
          cells=results,complete_sets=groups(all_rows),timing=durations,
          disaggregated={"/".join(map(str,k)):summary(list(it)) for k,it in split(all_rows)}))
    keys=("episode_id","task","layout","seed","variant","mode","clock","budget","valid","passed","reason",
          "requests","delivered","isolated","stop_actor","protection","drive_enabled","triggered","recovered",
          "alarm_to_off_ms","peak_lag_ms","end_tick","choice","target")
    with (output/"episodes.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,keys,extrasaction="ignore",lineterminator="\n")
        w.writeheader()
        w.writerows(all_rows)
    print(output,len(all_rows))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("paths",nargs="+",type=Path)
    a=p.parse_args()
    collect(a.paths,a.out)