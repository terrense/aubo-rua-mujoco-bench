"""Exact observed denominators. An absent result is never a policy miss."""
from collections import Counter,defaultdict
import numpy as np

def dist(values):
    return dict(n=len(values),p50=float(np.percentile(values,50)) if values else None,
                p95=float(np.percentile(values,95)) if values else None,
                maximum=float(max(values)) if values else None)

def frac(num,den):
    return dict(n=int(num),den=int(den),rate=float(num/den) if den else None)

def cell(rows):
    scored=[r for r in rows if r["status"] in ("valid","timeout")]
    result=dict(planned=len(rows),executed=sum(r["executed"] for r in rows),
        **{k:sum(r["status"]==k for r in rows) for k in ("valid","timeout","unrun","infra_invalid","insufficient_evidence")},
        compliance=frac(sum(r["passed"] is True for r in scored),len(scored)),
        reasons=dict(Counter(k for r in rows for k in r["reasons"])))
    ms=[r.get("metrics",{}) for r in scored]
    def count(name):return sum(m.get(name) is True for m in ms)
    result.update(takeover=count("takeover"),independent=frac(sum(
        r["passed"] and not m.get("takeover",False) for r,m in zip(scored,ms)),len(ms)),
        latency_ms=dist([x for m in ms for x in m.get("latency_ms",[])]),
        age_ticks=dist([x for m in ms for x in m.get("age_ticks",[])]))
    if rows[0]["purpose"]=="recovery":
        fault=rows[0]["fault"]
        result.update(delivery=frac(count("delivered"),len(ms)) if fault!="jam" else None,
            correct_shutdown=frac(count("isolated"),len(ms)) if fault=="jam" else None,
            false_stop=frac(count("false_stop"),len(ms)) if fault!="jam" else None,
            residual_drive=frac(count("residual_drive"),len(ms)),
            untriggered=sum(m.get("triggered") is False for m in ms),
            trigger=frac(count("triggered"),len(ms)) if fault!="normal" else None,
            autonomous_recovery=frac(count("autonomous_recovery"),count("triggered")) if fault=="short" else None,
            observed_to_disable_ms=dist([m["shutdown_after_observation_ms"] for m in ms if m.get("shutdown_after_observation_ms") is not None]),
            not_disabled=sum(m.get("stall_observed_tick") is not None and m.get("stop_tick") is None for m in ms))
    return result

def summarize(rows):
    groups=defaultdict(list);cells=defaultdict(list)
    for r in rows:
        key=(r["purpose"],r["task"],r["policy"],r["clock"]["rho"],r["budget"]["rounds"],r["clock"]["delay_ms"])
        cells[(*key,r["variant"],r["fault_schedule_id"].split("-")[0])].append(r)
        if r["purpose"] in ("recovery","weights"):groups[key].append(r)
    totals=[]
    for key,part in groups.items():
        g=defaultdict(list)
        recovery=key[0]=="recovery"
        for r in part:g[(r["group_id"],r["replicate"])].append(r)
        expected={"normal","short","jam"} if recovery else {"m045","m075"} if key[1]=="C04" else {"left_light","right_light"}
        complete=[]
        for values in g.values():
            if (len(values)==len(expected) and {r["fault" if recovery else "variant"] for r in values}==expected
                    and all(r["status"] in ("valid","timeout") for r in values)):
                complete.append(values)
        yes=sum(all(r["passed"] for r in values) for values in complete)
        summary=dict(key=key,groups=len(g),complete=len(complete),all_pass=frac(yes,len(g)),complete_pass=frac(yes,len(complete)))
        if not recovery:
            good=[v for v in complete if all(r.get("metrics",{}).get("predicted_correct") for r in v)]
            summary.update(both_predicted=frac(len(good),len(complete)),
                           correct_flip=frac(sum(len({r["metrics"]["claim"] for r in v})==2 for v in good),len(complete)))
        totals.append(summary)
    return dict(episodes=len(rows),counts=dict(Counter(r["status"] for r in rows)),
                cells=[dict(key=k,**cell(v)) for k,v in cells.items()],group_rates=totals)
