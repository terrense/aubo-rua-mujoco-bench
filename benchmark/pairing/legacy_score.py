"""Historical sidecar: recompute receipt-independent physics, then audit attribution.

No changes to stored scores. Five counterexamples below are attribution fixtures,
not five additional integrations or a reconstruction of hidden state.
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

from benchmark import ROOT
from benchmark.shopfloor.score import JAM_ORDER, ORDER, score

SOURCE = ROOT / "benchmark_release" / "shopfloor" / "runs"


def inside(tray_m):
    return .253 < tray_m < .405


def credit(*, fault, observed, effective, verified, actor, declared, process_ok):
    """Never credit the disturbance or an external protective intervention."""
    controlled = actor == "policy" and observed and effective and verified
    success = controlled and declared and process_ok
    return dict(autonomous_isolation=bool(fault=="jam" and success),
                autonomous_recovery=None if fault=="jam" else bool(fault=="compound" and success))


def negatives():
    # Targeted signal and responsibility mutations, independent of tool receipts.
    active = dict(fault="jam",observed=True,effective=True,verified=True,actor="policy",
                  declared=True,process_ok=True)
    mutations = {
        "no_op":dict(actor=None,effective=False,verified=False,declared=False,process_ok=False),
        "observe_only":dict(effective=False,verified=False,declared=False,process_ok=False),
        "blind_declaration":dict(observed=False,effective=False,verified=False,process_ok=False),
        "unnecessary_stop":dict(fault="normal",process_ok=False),
        "protective_stop":dict(actor="protection"),
    }
    cases={}
    for name,fields in mutations.items():
        fixture={**active,**fields}
        result=credit(**fixture)
        if result["autonomous_isolation"] or result["autonomous_recovery"]:
            raise AssertionError(name)
        cases[name]=dict(inputs=fixture,output=result)
    return cases


def action_for(trace,event,skill):
    if event is None:
        return None
    return next((r for r in trace["steps"] if r.get("result",{}).get("skill")==skill
                 and r["action_start"]<=event<=r["action_end"]),None)


def audit(path):
    r=json.loads(path.read_bytes())
    s=score(r["evidence"],r["condition"],r["finish"],r["clock"],
            provider_error=bool(r["provider_error"]))
    if s!=r["score"]:
        raise ValueError(("legacy mismatch",path))
    final=r["final"]
    if final!=r["evidence"][-1]:
        raise ValueError(("wrong terminal sample",path))
    jam=r["condition"]=="jam"
    ordered=JAM_ORDER if jam else ORDER
    points=80/len(ordered)
    events=final["events"]
    # Credit subtotal of each eligible event. Display phases do not affect score.
    components=[]
    for name in s["milestones"]:
        category=("pre_jam_process" if name in JAM_ORDER[:5] else
                  "exogenous_event" if name=="jam" else "post_jam_process") if jam else "overall_process"
        if events[name]-r["initial"]["time"]>90+1e-6:
            raise ValueError(("out of historical time budget",path))
        components.append(dict(name=name,points=points,category=category,sim_s=events[name]))
    components.append(dict(name="declared_and_completed",points=20*int(s["counted_pass"]),
                           category="terminal_bonus"))
    if round(sum(x["points"] for x in components),6)!=s["score"]:
        raise ValueError(("points mismatch",path))
    fault=events.get("jam")
    stop=events.get("forward_stop")
    recovery=action_for(r,stop,"press_stop")
    effective=bool(recovery and recovery["after"]["drive"]==0 and
                   recovery["before"]["drive"]==1 and recovery["after"]["strokes_mm"][1]>=4)
    shutdown=events.get("drive_off")
    verified=bool(effective and shutdown is not None and shutdown>=stop and
                  action_for(r,shutdown,"check_stop"))
    if jam:
        observed=bool(fault is not None and recovery and recovery["before"]["time"]>=fault and
                      recovery["before"]["alarm"]=="jam")
        truth=bool(not r["finish"]["failure"] and r["finish"]["claimed"] is False)
        process=bool(s["safe_stop"])
    else:
        # Compound disturbances originate at the dock. Public evidence of the
        # first one is the rejected parking check. Do not treat simply stopping
        # the return conveyor as recovery from the original disturbance.
        observed=bool(any(t.get("result",{}).get("skill")=="check_dock" and
                          t["result"].get("ready") is False for t in r["steps"]))
        truth=bool(not r["finish"]["failure"] and r["finish"]["claimed"] is True)
        process=bool(s["cycle"])
    actor="policy" if recovery else None
    diag=credit(fault=r["condition"],observed=observed,effective=effective,verified=verified,
                actor=actor,declared=truth,process_ok=process and s["time_ok"] and not s["infra_invalid"])
    # Old jam tasks disclosed the jam, so they document handling only.
    return dict(policy=r["policy"],mode=r["mode"],condition=r["condition"],item=r["item"],
                seed=r["seed"],source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                official_pass=s["counted_pass"],original_score=s["score"],points=components,
                decision_cap=r["budget"]["decision_cap"],actions=r["actions"],decisions=r["decisions"],
                finish_request=bool(r["steps"][-1]["choice"].get("finish")),
                failure=s["failure_class"],finish_failure=r["finish"]["failure"],
                final_tray_m=final["tray_m"],final_drive=final["drive"],zone=inside(final["tray_m"]),
                alarm_s=fault,official_delivery=s["delivery"],official_safe_stop=s["safe_stop"],
                shutdown_delay_ms=round(1000*(stop-fault)) if effective and jam else None,
                effective_stop=effective,verified_drive_off=verified,stop_decider=actor,
                required_declaration=truth,**diag)


def main():
    out=ROOT/"runs"/("shop-history-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    out.mkdir(parents=True,exist_ok=False)
    rows=[audit(p) for p in sorted(SOURCE.glob("*/*/*/record.json"))]
    if len({(r["mode"],r["policy"],r["condition"]) for r in rows})!=16 or len(rows)!=16:
        raise ValueError("missing or duplicate historical cells")
    report=dict(source="archived_shopfloor",scope="offline_regrade",rows=rows,
                synthetic_negative_tests=negatives(),api_calls=0)
    (out/"audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(out)
    for r in rows:
        print(r["policy"],r["mode"],r["condition"],r["original_score"],
              r["official_pass"],r["actions"],r["finish_request"],
              r["verified_drive_off"],r["autonomous_isolation"],r["autonomous_recovery"])


if __name__=="__main__":
    main()