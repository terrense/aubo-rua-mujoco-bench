"""Read-only paired belt audit. No simulator, policy calls or trusted score inputs."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
import gzip
import json
import math
import sys

from .exchange import RUNS,freeze,uid
from .shared import belt
from .shared.wire import identity,lines,read,records,require,sha,verify,write,index,UNITS

VARIANTS=("normal","miss","jam")
PAIR=("group_id","layout","seed","replicate","mode","clock","budget","permissions",
      "policy_hash","controller_hash","contract_sha256","limit_ticks")
WALL={"latency_ms","elapsed_ns","age_ticks"}
TIMES=WALL|{"tick","end_tick","sample_tick","delivery_tick"}
TRANSPORT={"request_id"}


def strip(obj,keys):
    if isinstance(obj,dict):
        return {k:strip(v,keys) for k,v in obj.items() if k not in keys}
    if isinstance(obj,list):
        return [strip(x,keys) for x in obj]
    return obj


def delta(a,b,path=""):
    """Enumerate every field of the first differing decision, not just one bit."""
    if type(a) is type(b) and isinstance(a,dict):
        for k in sorted(a.keys()|b.keys()):
            if k in a and k in b:
                yield from delta(a[k],b[k],path+"."+k)
            else:
                yield dict(field=(path+"."+k).lstrip("."),left=a.get(k),right=b.get(k),missing=True)
    elif type(a) is not type(b) or a!=b:
        yield dict(field=path.lstrip("."),left=a,right=b)


def first(a,b):
    for i,(x,y) in enumerate(zip(a,b)):
        changes=list(delta(x,y))
        if changes:
            return dict(common_steps=i,first_index=i,fields=changes)
    n=min(len(a),len(b))
    return dict(common_steps=n,first_index=n if len(a)!=len(b) else None,
                fields=[],different_length=len(a)!=len(b))


def delivered_views(h):
    """Only group-visible frames, paired with NEW history available at that point."""
    out=[]
    cursor=0
    for i,x in enumerate(h):
        if not x["visible_to_client"]:
            continue
        out.append({"obs":x["obs"],"received_since_previous":[
            {k:h[j][k] for k in ("request","reply","tick","end_tick")}
            for j in range(cursor,i)]})
        cursor=i
    return out


def compare_steps(a,b):
    x=a["public"]; y=b["public"]
    left=delivered_views(x); right=delivered_views(y)
    fields={}
    for name,u,v,keys in (
        ("harness_raw",x,y,set()),
        ("client_raw",left,right,set()),
        ("client_without_ids",left,right,TRANSPORT),
        ("client_without_ids_and_ticks",left,right,TRANSPORT|TIMES),
        ("sensors_only",[r["obs"]["sensors"] for r in left],
                        [r["obs"]["sensors"] for r in right],set()),
        ("commands",[r["request"] for r in x],[r["request"] for r in y],TRANSPORT),
        ("receipts",[r["reply"] for r in x],[r["reply"] for r in y],set())):
        fields[name]=first(strip(u,keys),strip(v,keys))
    sensor=fields["sensors_only"]
    k=sensor["first_index"]
    same=bool(left and right and left[0]==right[0])
    visible=None
    if k is not None and sensor["fields"]:
        visible=dict(index=k,changes=sensor["fields"],
            left_sample=left[k]["obs"]["sample_tick"],right_sample=right[k]["obs"]["sample_tick"],
            same_prior_commands=fields["commands"]["common_steps"]>=k,
            same_prior_receipts=fields["receipts"]["common_steps"]>=k,
            same_prior_client_after_id_drop=fields["client_without_ids"]["common_steps"]>=k,
            same_prior_client_after_id_and_time_drop=fields["client_without_ids_and_ticks"]["common_steps"]>=k)
    return dict(left=a["episode_id"],right=b["episode_id"],
                variants=[a["variant"],b["variant"]],same_initial_observation=same,
                same_sampled_physics=a["initial_hash"]==b["initial_hash"],
                visible_frames=[len(left),len(right)],first_visible_sensor_difference=visible,
                differences=fields)


def physical(c,e,h):
    """Independently locate triggers and causes from the raw rows and issued requests."""
    rows=e["rows"]
    require(rows and len(rows)==e["tick"] and e["columns"]==belt.COLUMNS,"signal shape")
    edges=[]; maximum=0; stuck=0; stall=None; hit=None; guard=None; lock=None
    crossing=None; dwell=0; authorization=None; active=0; trigger=None; dropped=False
    start=rows[0][1]
    actions=[]
    for p in h:
        req=p["request"]; skill=req.get("skill",req["op"])
        if skill not in ("observe","wait"):
            i,j=p["tick"],p["end_tick"]
            require(0<=i<=j<=len(rows),"request clock")
            item=dict(command=strip(req,TRANSPORT),commit=i,completed=j,
                      decision_sample=p["obs"]["sample_tick"],visible=p["visible_to_client"],
                      scheduled=not p["visible_to_client"])
            if skill in ("press_start","press_stop"):
                line=int(skill=="press_stop")
                a=rows[i:j]
                item.update(max_stroke_m=max((r[4+line] for r in a),default=None),
                            contact_ticks=sum(bool(r[6]&(1<<line)) for r in a),
                            drive_edges=[r[0] for r in a if r[3]!=(rows[r[0]-2][3] if r[0]>1 else 0)],
                            completed_receipt=p["reply"].get("status")=="completed")
                if line==0:
                    item["wrist_excursion_m"]=max((r[22] for r in a),default=0)-min((r[22] for r in a),default=0)
            if skill=="arm_monitor":
                authorization=dict(tick=i,args=req["args"])
            actions.append(item)
    for k,row in enumerate(rows,1):
        r=belt.Row(*row)
        require(r.tick==k and all(math.isfinite(v) for v in row),"time base")
        if r.drive!=active:
            pressed=bool((r.caps&1 and r.left_m>=.004) if r.drive else (r.caps&2 and r.right_m>=.004))
            edges.append(dict(tick=k,enabled=bool(r.drive),actor=belt.ACTORS[r.actor],contact_and_stroke=pressed,
                              tray_m=r.tray_x,v_mps=r.belt_v,protected=bool(r.protected)))
            active=r.drive
        if active and not crossing and r.tray_x-start>=c.get("jam_m",.155):
            crossing=k
        if not hit and r.rim==1 and active:
            hit=k
        if not guard and r.protected:
            guard=k
        if not lock and r.lockout:
            lock=k
        if active and r.surf!=2:
            dropped=True
        stuck=stuck+1 if active and r.surf==2 and abs(r.belt_v)<.004 else 0
        maximum=max(stuck,maximum)
        if stuck>=150 and stall is None:
            stall=k
        steady=(r.surf==2 and not r.fingers and not r.drive and abs(r.belt_v)<.004 and
                r.linear<.015 and r.angular<.13 and r.up>.995 and abs(r.x-r.tray_x)<.020 and
                abs(r.y)<.021 and abs(r.qw)>math.cos(math.radians(1.5)))
        dwell=dwell+1 if steady else 0
    starts=[x for x in actions if x["command"].get("skill")=="press_start"]
    off=next((x for x in edges if not x["enabled"]),None)
    short=bool(starts and starts[0]["max_stroke_m"] is not None and starts[0]["max_stroke_m"]<.004
               and starts[0]["wrist_excursion_m"]>.06 and not starts[0]["drive_edges"])
    sample=lambda test: next((p["obs"]["sample_tick"] for p in h if p["visible_to_client"] and test(p["obs"])),None)
    if c["variant"]=="jam" and crossing and stall and crossing<=stall:
        trigger=crossing
        cue=sample(lambda o:o["sample_tick"]>=crossing and o["sensors"]["motion_stopped"] and o["sensors"]["drive_enabled"])
        decision=next((a for a in actions if a["command"].get("skill")=="press_stop"),None)
    elif c["variant"]=="miss" and short:
        # No edge is a negative observation, so certify it only at stroke completion.
        trigger=starts[0]["completed"]
        cue=sample(lambda o:o["sample_tick"]>=trigger and not o["sensors"]["drive_enabled"])
        decision=starts[1] if len(starts)>1 else None
    else:
        cue=sample(lambda o:o["sensors"]["optical_latched"])
        decision=next((a for a in actions if a["command"].get("skill")=="press_stop"),None)
    triggered_locally=next((t for t in e["events"] if t["kind"]=="trigger"),None)
    autonomous=bool(cue is not None and decision and decision["visible"] and decision["decision_sample"]>=cue)
    alarm_sample=sample(lambda o:o["sensors"]["stall_alarm"])
    response=("protection" if guard else "feedback_after_cue" if autonomous else
              "first_frame" if decision and decision["scheduled"] else
              triggered_locally["actor"] if triggered_locally else "no_observed_response")
    result=dict(trigger_tick=trigger,first_cue_tick=cue,first_action_after_cue=decision if autonomous else None,
                reaction=response,ever_unseated_in_motion=dropped,first_alarm_visible_tick=alarm_sample,
                alarm_from_motion_tick=stall,alarm_after_150_stopped_ticks=bool(stall and rows[stall-1][25]),
                max_stalled_ticks=maximum,short_stroke=short,first_rim_tick=hit,actor_edges=edges,
                lockout_tick=lock,protected_tick=guard,arm_monitor=authorization,triggered_locally=triggered_locally,
                before_protection=(dict(drive=rows[guard-2][3],v_mps=rows[guard-2][2],x_m=rows[guard-2][1])
                                   if guard and guard>1 else None),
                alarm_to_off_ms=(off["tick"]-stall)*2 if off and stall and off["tick"]>stall else None,
                end=dict(tick=r.tick,x_m=r.tray_x,v_mps=r.belt_v,drive=bool(r.drive),surface=r.surf,
                         in_window=.253<r.tray_x<.405,settled_ticks=dwell,
                         wrists_clear=r.left_x<-.75 and r.right_x>.75 and min(r.left_z,r.right_z)>1.1),
                actions=actions)
    return result


def corrupt(c,e,h,claim):
    """Evidence-space counterexamples, never reported as new physical trials."""
    tests={}
    def reject(kind,signals,report):
        r=belt.judge(c,signals,h,report)
        tests[kind]=dict(rejected=not r["passed"],reason=r["reason"])
    reject("false_declaration",e,"delivered" if claim=="isolated" else "isolated")
    reject("missing_tick",dict(e,rows=e["rows"][1:]),claim)
    edge=next((i for i,v in enumerate(e["rows"]) if v[3]),None)
    if edge is not None:
        raw=list(e["rows"])
        raw[edge]=raw[edge].copy()
        raw[edge][4]=.00399
        reject("unchanged_receipt_but_no_stroke",dict(e,rows=raw),claim)
    reject("no_verified_stop",dict(e,verified_tick=0),claim)
    raw=list(e["rows"])
    raw[-1]=raw[-1].copy()
    raw[-1][3]=1
    reject("residual_enable",dict(e,rows=raw),claim)
    return tests


def collect(path,c,negative_done):
    folder=path/"episodes"/c["episode_id"]
    ref=dict(episode_id=c["episode_id"],variant=c["variant"],mode=c["mode"],
             layout=c["layout"],seed=c["seed"],clock=c["clock"],budget=c["budget"],group_id=c["group_id"])
    if not all((folder/name).is_file() for name in ("signals.json.gz","public.jsonl","initial.json","outcome.json")):
        return dict(**ref,valid=False,passed=False,reason="insufficient_evidence")
    require(read(folder/"case.json")==c,"unexpected episode configuration")
    e=json.loads(gzip.decompress((folder/"signals.json.gz").read_bytes()))
    h=records(folder/"public.jsonl")
    info=read(folder/"outcome.json")
    require(all(x["visible_to_client"]==(i==0 or c["mode"]!="open") for i,x in enumerate(h)),"visibility")
    require(info["history"]==[{k:x[k] for k in ("obs","request","reply","tick","end_tick")} for x in h],"history mismatch")
    require(e["tick"]==info["end_tick"] and e["tick"]<=c["limit_ticks"],"timeline")
    for i,r in enumerate(h):
        require((h[i-1]["end_tick"] if i else 0)==r["obs"]["sample_tick"]<=r["obs"]["delivery_tick"]
                <=r["tick"]<=r["end_tick"]<=e["tick"],"decision timeline")
        require(r["obs"]["obs_seq"]==i and r["obs"]["remaining"]==c["budget"]-i,"budget trace")
    claim=h[-1]["request"].get("claim") if h and h[-1]["request"]["op"]=="finish" else None
    verdict=belt.judge(c,e,h,claim)
    valid=not verdict.get("insufficient_evidence") and info["peak_lag_ms"]<=250
    if verdict.get("insufficient_evidence"):
        return dict(**ref,valid=False,passed=False,reason="insufficient_evidence")
    facts=physical(c,e,h)
    ok_final=(not info["termination"] and claim and len(h)<=c["budget"] and e["tick"]<c["limit_ticks"])
    passed=bool(valid and ok_final and verdict["passed"])
    reason="clock_overrun" if not valid else (info["termination"] or "finish") if not ok_final else verdict["reason"]
    key=(c["variant"],c["mode"])
    counter={}
    if passed and key not in negative_done:
        counter=corrupt(c,e,h,claim)
        negative_done.add(key)
    return dict(**ref,public=h,initial_hash=identity(read(folder/"initial.json")),valid=valid,
                passed=passed,reason=reason,claim=claim,physical=facts,verdict=verdict,negatives=counter)


def analyze(root):
    root=Path(root)
    source=verify(root)
    cfg=read(root/"run.json")
    require(cfg["engine"]=="mujoco" and cfg["units"]==UNITS,"not a MuJoCo run")
    require(cfg["source"]["shared/belt.py"]==sha(Path(belt.__file__).read_bytes()),"judge hash changed")
    plan=read(root/"plan.json")
    require(identity(plan)==cfg["plan_hash"] and set(index(plan))==set(index(records(root/"episodes.jsonl"))),"plan mismatch")
    rows=[c for c in plan if c["task"]=="D01" and c["variant"] in VARIANTS]
    require(bool(rows),"no paired D01 episodes")
    require(len({c["episode_id"] for c in rows})==len(rows),"duplicate episode")
    groups=defaultdict(dict)
    episodes=[]
    seen=set()
    for c in rows:
        group=groups[tuple(c[k] for k in PAIR)]
        require(c["variant"] not in group,"duplicate branch")
        group[c["variant"]]=record=collect(root,c,seen)
        episodes.append(record)
    triples=[]
    for key,group in groups.items():
        wanted={k:group[k] for k in VARIANTS if k in group and "public" in group[k]}
        comparisons=[compare_steps(a,b) for a,b in combinations(wanted.values(),2)]
        complete=len(wanted)==3 and all(r["valid"] for r in wanted.values())
        initial_match=all(u["same_initial_observation"] and u["same_sampled_physics"] for u in comparisons)
        triples.append(dict(**dict(zip(PAIR,key)),branches={k:v["episode_id"] for k,v in wanted.items()},
                            missing_or_invalid=[k for k in VARIANTS if k not in wanted or not wanted[k]["valid"]],
                            valid_complete=complete,initial_match=initial_match if complete else None,
                            all_passed=complete and initial_match and all(z["passed"] for z in wanted.values()),
                            pairs=comparisons))
    for row in episodes:
        row.pop("public",None)
    neg=[n for row in episodes for n in row.get("negatives",{}).values()]
    def summary(subset):
        good=[r for r in subset if r["valid"]]
        return dict(planned=len(subset),valid=len(good),passed=sum(r["passed"] for r in good),
                    short=sum(r["physical"]["short_stroke"] for r in good),
                    protected=sum(r["physical"]["protected_tick"] is not None for r in good),
                    residual_enabled=sum(r["physical"]["end"]["drive"] for r in good),
                    feedback_retry_and_delivery=sum(r["variant"]=="miss" and r["passed"] and
                         r["physical"]["reaction"]=="feedback_after_cue" and r["verdict"]["stop_actor"]=="agent" for r in good),
                    response=Counter(r["physical"]["reaction"] for r in good),
                    stop_actor=Counter(r["verdict"]["stop_actor"] for r in good))
    combo=lambda r:"/".join(str(r[f]) for f in ("mode","clock","budget","variant"))
    pairs=[u for g in triples if g["valid_complete"] for u in g["pairs"]]
    distinguish=[p["first_visible_sensor_difference"] for p in pairs if p["first_visible_sensor_difference"]]
    report=dict(**summary(episodes),groups=len(triples),
                complete_valid_groups=sum(t["valid_complete"] for t in triples),
                same_start_groups=sum(t["initial_match"] is True for t in triples),
                passed_groups=sum(t["all_passed"] for t in triples),
                complete_group_pairs=len(pairs),
                first_divergence_by_view={key:Counter(
                  str(p["differences"][key]["first_index"]) for p in pairs) for key in (
                  "harness_raw","client_raw","client_without_ids","client_without_ids_and_ticks",
                  "sensors_only","commands","receipts")},
                distinguishable=len(distinguish),
                same_action_prefix=sum(d["same_prior_commands"] and d["same_prior_receipts"] for d in distinguish),
                same_client_prefix_after_ids=sum(d["same_prior_client_after_id_drop"] for d in distinguish),
                same_client_prefix_after_ids_and_ticks=sum(d["same_prior_client_after_id_and_time_drop"] for d in distinguish),
                negative_attempts=len(neg),negative_rejected=sum(v["rejected"] for v in neg),
                cells={k:summary([r for r in episodes if combo(r)==k]) for k in sorted(set(map(combo,episodes)))})
    runid=uid("diagnose-belt")
    stage=RUNS/("."+runid)
    stage.mkdir(parents=True)
    write(stage/"run.json",dict(run_id=runid,source_run=cfg["run_id"],source_sha256=source,
            contract_sha256=cfg["contract_sha256"],judge_sha256=cfg["source"]["shared/belt.py"],
            analysis_sha256=sha(Path(__file__).read_bytes()),type="offline-only",command=sys.argv))
    write(stage/"plan.json",rows)
    write(stage/"summary.json",report)
    lines(stage/"episodes.jsonl",episodes)
    lines(stage/"groups.jsonl",triples)
    note="""# 三支输送对照诊断

只复核已有记录。先验证源目录 READY、清单和当前纯判分脚本摘要，再读取原始逐步物理量与客户端轨迹。不执行模拟器或策略，不以成功回执、score.json 或原始成绩决定通过。

- groups.jsonl 是三支逐对比较。下标从 0 开始。harness_raw 保留请求 ID、时间和延迟；client_raw 重建策略在每个决策点收到的新增历史与当前观测；client_without_ids 只去掉请求 ID，保留仿真 tick。client_without_ids_and_ticks 还去掉时刻，只作语义诊断。实时下帧龄变化可能有物理后果。每个视图分别输出完全相同前缀长度和首次不同的所有字段。
- sensors_only 仅比较真正发给策略的传感器。首帧开环只能看到第 0 帧，后续调度记录不算策略可见。first_visible_sensor_difference 给两侧采样时刻及之前的动作、回执是否相同。没有新传感差异时不推断策略能识别变体。即使动作相同，实时返回延迟不同仍可能改变物理路径。
- episodes.jsonl 中 physical 是由时间轴直接重建的驱动沿、键帽接触、行程、撤离和报警。短行程的 trigger_tick 记首次按压动作完成，表示已证实未启带；堵转记前进量越过阈值，停滞满 150 步另列；正常不设故障时间。response 按可见性、动作时序、预授权及保护来源区分。feedback_after_cue 仅代表观察后提交相关动作，不能证明策略内部推理。预授权触发和显式重试可能出现在同一回合，需同时看 stop_actor。
- 每种变体与模式取首条有效通过记录做证据反例，保留原回执。反例不是仿真回合。所有工单按原预算、原物理时限和时钟有效性分别验收，组通过要求三支齐全、初始观测和实测初态相同且全部合规。
"""
    (stage/"README.md").write_text(note,encoding="utf8")
    dest=freeze(stage,RUNS/runid)
    print(dest,flush=True)
    print({k:v for k,v in report.items() if isinstance(v,int)},flush=True)
    return dest


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    analyze(p.parse_args().run)
