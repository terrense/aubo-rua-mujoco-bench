"""Normalize an Isaac tape. Source intervals are half-open, integer, local ticks."""
from __future__ import annotations
import json
from pathlib import Path
from .plans import canonical

PHASES={"pre_step","post_step","commit","return","terminal","reset","sample","deliver"}
def validate(event,n):
    required={"episode_id","tick","phase","kind","source","actor","value","unit","raw_ref"}
    if not required<=event.keys():raise ValueError("missing event field")
    if type(event["tick"])!=int or not 0<=event["tick"]<=n:raise ValueError("event tick")
    if event["phase"] not in PHASES:raise ValueError("unknown event phase")
    for k in required-{"tick","value"}:
        if type(event[k])!=str or not event[k]:raise ValueError("invalid event "+k)
    if event["value"] is None:raise ValueError("null event payload")
    canonical(event)

def convert(folder,spec,row):
    """Original controller events stay separate from independently reconstructed facts."""
    n=row["steps"]
    eid=row["episode_id"]
    out=[]
    def add(tick,phase,kind,value,source,actor,ref,unit="1"):
        out.append(dict(episode_id=eid,tick=tick,phase=phase,kind=kind,value=value,source=source,
                        actor=actor,raw_ref=ref,unit=unit))
    add(0,"reset","schedule",dict(fault=spec["fault"],variant=spec["variant"],
        travel_m=spec["trigger"] if spec["fault"]=="jam" else None,preauthorized=[]),
        "manifest","environment","spec.json")
    for name in ("events","public"):
        for i,data in enumerate((folder/(name+".jsonl")).read_bytes().splitlines()):
            x=json.loads(data)
            if name=="events":
                out.append(x)
            else:
                o=x["obs"]
                for phase,k in (("sample","sampled_tick"),("deliver","delivered_tick")):
                    add(o[k],phase,"observation",o["obs_seq"],"sensors","environment",f"public.jsonl#{i}")
                add(x["submit_tick"],"return","policy_wait",dict(elapsed_ms=x["latency_ms"],
                        observation_age_ticks=x["age_ticks"],clock_error_ms=x["tracking_error_ms"]),
                    "monotonic","runner",f"public.jsonl#{i}")
    for event in row["events"]:
        a,b=event["start"],event["end"]
        if not 0<=a<b<=n:raise ValueError("invalid independent interval")
        add(a,"pre_step",event["kind"],[a,b],"independent","physics",f"physics.npz#[{a},{b})","tick")
    if spec["purpose"]=="recovery":
        m=row["metrics"]
        for index,kind,source,actor in (
            ("first_start_tick","start_effect","switch","device"),
            ("stall_tick","powered_stall_start","drive","physics"),
            ("stop_tick","disable_effect","switch","device"),
            ("short_end_tick","short_return","switch","physics"),
            ("stall_observed_tick","visible_stall","sensor","agent"),
            ("miss_observed_tick","visible_miss","sensor","agent"),
            ("stop_observed_tick","stop_readback","sensor","agent")):
            t=m.get(index)
            if t is None:continue
            visible=source=="sensor"
            # Reconstruction uses step indices except for post-decision sample ticks and exclusive ends.
            tick=int(t) if visible or index=="short_end_tick" else int(t)+1
            add(tick,"sample" if visible else "post_step",kind,True,source,actor,
                "public.jsonl#tick="+str(tick) if visible else "physics.npz#"+str(tick-1))
    for event in out:
        validate(event,n)
        if event["episode_id"]!=eid:raise ValueError("mismatched event origin")
    return sorted(out,key=lambda event:event["tick"])

