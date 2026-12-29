"""First recorded difference, by channel. Only for eligible, authenticated pairs."""
from collections import defaultdict
from .exchange import canonical, jsonl, require


def _normalize(value):
    # Nonces identify transmissions locally, never a physical difference.
    if isinstance(value, dict):
        return {k:_normalize(v) for k,v in value.items() if k != "request_id"}
    if isinstance(value, list):
        return [_normalize(v) for v in value]
    return value


def _timeline(events):
    if not isinstance(events,list) or not events:
        raise ValueError("aligned event traces required")
    rows=[]
    for event in events:
        if not isinstance(event,dict) or not isinstance(event.get("kind"),str):
            raise ValueError("invalid event")
        tick=event.get("tick",event.get("start"))
        if type(tick) is not int or tick<0:
            raise ValueError("unknown event time")
        item={k:_normalize(event[k]) for k in ("kind","phase","actor","value","unit") if k in event}
        if "start" in event or "end" in event:
            end=event.get("end")
            if event.get("start")!=tick or type(end) is not int or end<=tick:
                raise ValueError("bad half-open interval")
            rows.append(dict(item,tick=tick,edge="begin"))
            rows.append(dict(item,tick=end,edge="end"))
        else:
            rows.append(dict(item,tick=tick))
    return sorted(rows,key=lambda x:(x["tick"],canonical(x)))


def first(a,b):
    try:
        x,y=_timeline(a),_timeline(b)
    except (ValueError,TypeError):
        return dict(stage="undetermined",need="aligned private event streams and sensor timestamps")
    for i in range(max(len(x),len(y))):
        left=x[i] if i<len(x) else None
        right=y[i] if i<len(y) else None
        if canonical(left)!=canonical(right):
            tick=min(r["tick"] for r in (left,right) if r is not None)
            return dict(stage="first_recorded_event_difference",event_index=i,tick=tick,
                        time_ms=2*tick,isaac=left,mujoco=right)
    return dict(stage="no_difference_in_recorded_events")


def _traces(folder,eid):
    result=defaultdict(list)
    standard=folder/"standard-events.jsonl"
    if standard.exists():
        for event in jsonl(standard):
            require(event["episode_id"]==eid,"trace episode mismatch")
            category={"agent":"decision","executor":"execution","device":"device","physics":"physics",
                      "protection":"protection","runner":"clock"}.get(event["actor"])
            if not category or event["source"]=="independent":
                continue
            if event["kind"]=="policy_wait":
                # Compare only the actual effect on the simulated timeline.
                event=dict(event,value={"observation_age_ticks":event["value"]["observation_age_ticks"]})
            result[category].append(event)
    public=folder/"public.jsonl"
    if public.exists() and public.stat().st_size:
        for item in jsonl(public):
            obs=item["obs"]
            for k,t in (("sample","sampled_tick"),("deliver","delivered_tick")):
                result["sensor"].append(dict(tick=obs[t],kind=k,value=obs["sensors"]))
    return result


def aligned(a,b,paths):
    parts={"independent":first(a.get("events"),b.get("events"))}
    try:
        left,right=(_traces(paths[r["source_sha256"]]/"episodes"/r["episode_id"],r["episode_id"])
                    for r in (a,b))
    except (KeyError,TypeError,ValueError,AttributeError,OSError):
        parts["auxiliary"]=dict(stage="undetermined",need="matching standard event and public sensor schemas")
    else:
        for k in sorted(left.keys()|right.keys()):
            parts[k]=first(left.get(k),right.get(k))
    onsets=[v["tick"] for v in parts.values() if "tick" in v]
    earliest=min(onsets) if onsets else None
    return dict(first_observed_tick=earliest,
                channels=[k for k,v in parts.items() if earliest is not None and v.get("tick")==earliest],
                streams=parts, scope="first differing recorded event in comparable channels, not root cause")

