"""Render paired D01 language-model episodes offline from a sealed local run.

Usage: python -B -m benchmark.pairing.live_report RUN NEW_OUTPUT_DIRECTORY
Only model-facing requests and explicit public response fields enter the page.
"""
import argparse
import csv
import gzip
import json
import math
import re
from collections import Counter
from pathlib import Path

from .authority import verify_authority
from .shared.belt import COLUMNS, GUARD_TICKS, STALL_TICKS
from .shared.wire import KEYS, read, records, require, verify, write

CLOCKS = ("0", "1/8", "1/4", "1")
MODES = ("rule", "delegated", "default")
VARIANTS = ("normal", "miss", "jam")
# Empirical press-to-edge delay in 30 historical public-rule trials, rho=1.
# This constant is used only for a labelled estimate, never to assign credit.
PRESS_MS = 234


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def delta(a, b):
    return 2 * (b - a) if number(a) and number(b) else None


def obj(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


def label(value):
    return value if isinstance(value, str) and re.fullmatch(r"[\w.:-]{1,96}", value) else None


def response(value):
    data = obj(value)
    result = {k: data[k] for k in ("capability", "arguments", "finish", "claimed_success") if k in data}
    if isinstance(data.get("reason"), str):
        result["reason"] = data["reason"][:240]
    return result


def turns(public, outcome, inference, warnings):
    """Pair by client index, never substitute a simulator frame for a missing model input."""
    h = list(public or outcome.get("history") or [])
    last = outcome.get("terminal_attempt")
    if last:
        h.append(dict(last, terminal=True))
    sent = {}
    for i, f in enumerate(inference, 1):
        k = f.get("index", i)
        if type(k) is not int or not 1 <= k <= 1024 or k in sent:
            warnings.append("inference_index")
            continue
        sent[k] = f
    if len(h) != len(sent):
        warnings.append("inference_alignment")
    seq = []
    for k in range(1, max(len(h), max(sent, default=0)) + 1):
        a = h[k-1] if k <= len(h) else {}
        f = sent.get(k, {})
        req = obj(f.get("request"))
        payload = obj(obj(req.get("view")).get("payload"))
        view = obj(payload.get("obs")) or payload
        obs = obj(a.get("obs"))
        mismatch = any(key in view and key in obs and view[key] != obs[key]
                       for key in ("sensors", "sample_tick", "obs_seq"))
        if mismatch:
            warnings.append("model_observation_mismatch")
        sample = view.get("sample_tick", obs.get("sample_tick"))
        action = obj(a.get("request"))
        latency = a.get("latency_ms")
        if not number(latency) and number(a.get("elapsed_ns")):
            latency = a["elapsed_ns"] / 1e6
        answer = response(f.get("response"))
        waited = f.get("wait_s")
        seq.append(dict(index=k, request=req, answer=answer, returned=f.get("model_returned"),
                        invalid_json=bool(f.get("invalid_json")), error=bool(f.get("error")),
                        wait_ms=round(waited*1000, 3) if number(waited) else None,
                        latency_ms=round(latency, 3) if number(latency) else None,
                        usage={u:v for u,v in obj(f.get("usage")).items() if number(v)},
                        sample=sample, tick=a.get("tick"), end=a.get("end_tick"),
                        age_ms=delta(sample, a.get("tick")), terminal=bool(a.get("terminal")),
                        actions={key:action[key] for key in ("op", "skill", "args", "claim") if key in action},
                        receipt=a.get("reply"), sensors={} if mismatch else obj(view.get("sensors")),
                        matched=not mismatch and bool(req) and bool(a)))
    return seq


def physical(raw, out, c, steps, warnings):
    """Separate physical, client-visible and administrative events. No re-scoring."""
    rows = raw.get("rows") or []
    if not rows or raw.get("columns") != COLUMNS:
        warnings.append("no_physical_trace")
        return {}
    auth = verify_authority(c, raw, out)
    if not auth["valid"]:
        warnings.append("authority:" + auth["reason"])
    pos = {k:i for i,k in enumerate(COLUMNS)}
    def at(t, key):
        if type(t) is int and 0 < t <= len(rows):
            return rows[t-1][pos[key]]
        return None
    def first(test):
        return next((r[0] for r in rows if test(r)), None)
    def event(name):
        return next((x.get("tick") for x in raw.get("events", []) if x.get("kind") == name), None)
    edges = auth.get("edges", [])
    offs = [e for e in edges if not e["enabled"]]
    stop = offs[-1] if offs else {}
    off = stop.get("tick")
    alarm = first(lambda r: r[pos["alarm"]])
    guard = first(lambda r: r[pos["protected"]])
    beam = first(lambda r: r[pos["rim"]] == 1 and r[pos["drive"]])
    gate = first(lambda r: beam and r[0] >= beam and r[pos["drive"]] and .253 < r[pos["tray_x"]] < .405)
    jam = c.get("variant") == "jam"
    cue = alarm if jam else gate
    block = event("block")
    def visible(s):
        v = s["sensors"]
        if not s["matched"] or not number(s["sample"]) or not cue or s["sample"] < cue:
            return False
        return v.get("stall_alarm") if jam else v.get("optical_latched") and v.get("center_in_pick_window")
    seen = next((s for s in steps if visible(s)), {})
    t = seen.get("sample")
    active = bool(t and seen["sensors"].get("drive_enabled") and at(t,"drive"))
    # When the plant has already stopped, no unobserved time is inferred.
    margin = None
    method = None
    if active:
        if jam:
            margin = delta(t, alarm + GUARD_TICKS)
            method = "alarm_deadline"
        elif guard and guard > t:
            margin = delta(t, guard)
            method = "observed_guard"
        elif (at(t,"belt_v") or 0) > .004:
            margin = round(1000 * (.390 - at(t,"tray_x")) / at(t,"belt_v"))
            method = "constant_speed"
    commits = [s for s in steps if s["actions"].get("skill") == "press_stop"]
    request = next((s for s in commits if visible(s)), None)
    command = stop.get("command_index")
    action = steps[command] if type(command) is int and 0 <= command < len(steps) else {}
    sa = action.get("sample")
    before_alarm = bool(jam and block is not None and number(sa) and block <= sa and
                        (not alarm or sa < alarm) and action["sensors"].get("drive_enabled") and
                        action["sensors"].get("motion_stopped") and not action["sensors"].get("stall_alarm"))
    route = ("guard" if guard else stop.get("actor") if stop.get("actor") in ("default","delegated")
             else "pre_alarm_signal" if before_alarm else "after_alarm" if jam and action and visible(action)
             else "after_window" if action and visible(action) else "other_stop" if off else "no_stop")
    phase = None
    if guard:
        for s in steps:
            a, b, d = s["sample"], s["tick"], s["end"]
            if all(map(number, (a, b, d))) and a < guard <= d:
                phase = "decision" if guard <= b else s["actions"].get("skill","execution")
                break
    # Count the continuous terminal interval, not the retract receipt.
    clear = 0
    for r in reversed(rows):
        if not (off and r[0] > off and r[pos["left_x"]] < -.75 and r[pos["right_x"]] > .75
                and min(r[pos["left_z"]], r[pos["right_z"]]) > 1.1):
            break
        clear += 1
    spare = margin - PRESS_MS if margin is not None else None
    age = seen.get("age_ms")
    first_press = request and request["tick"]
    return dict(authority_valid=auth["valid"], stop_actor=stop.get("actor"), response_path=route,
                start_count=sum(e["enabled"] for e in edges), stop_count=len(offs), press_requests=len(commits),
                stop_blocked=sum(obj(s["receipt"]).get("status") == "blocked" for s in commits),
                first_off=offs[0]["tick"] if offs else None, off=off, protection=bool(guard), guard=guard,
                guard_phase=phase, residual_drive=bool(rows[-1][pos["drive"]]), arm=event("arm"),
                trigger=event("trigger"), short=auth.get("miss_tick"), short_seen=auth.get("miss_seen_tick"),
                retry=auth.get("retry_tick"), retry_feedback=auth.get("retry_after_feedback"),
                retry_effective=auth.get("retry_effective"), block=block,
                stall_begin=alarm - STALL_TICKS + 1 if alarm else None, alarm=alarm, beam=beam, gate=gate,
                cue=cue, cue_seen=t, cue_step=seen.get("index"), cue_powered=active if t is not None else None,
                cue_age_ms=age, cue_to_seen_ms=delta(cue, t), available_ms=spare, window_method=method,
                left_on_return_ms=round(spare-age) if number(spare) and number(age) else None,
                first_stop_after_cue=first_press, seen_to_command_ms=delta(t,first_press),
                stop_motion=stop.get("motion_start"), motion_to_off_ms=delta(stop.get("motion_start"),off),
                alarm_to_off_ms=delta(alarm,off) if off and alarm and off >= alarm else None,
                cue_to_off_ms=delta(cue,off) if off and cue and off >= cue else None,
                recheck=event("stop_recheck"), lockout=event("lockout"), clear_ms=2*clear)


def episode(root, row, plan):
    eid = row["episode_id"]
    require(re.fullmatch(r"[A-Za-z0-9_-]{1,100}", eid), "episode id")
    d = root / "episodes" / eid
    warnings = []
    def load(name, reader=read, default=None):
        try:
            return reader(d/name)
        except (ValueError, OSError, EOFError):
            warnings.append(name)
            return default
    raw = load("signals.json.gz", lambda f: json.loads(gzip.decompress(f.read_bytes())), {})
    c = dict(plan, **(load("case.json", default={}) or {}))
    h = load("public.jsonl", records, [])
    events = load("events.jsonl", records, [])
    out = load("outcome.json", default={})
    grade = load("score.json", default={})
    sent = load("inference.jsonl", records, [])
    steps = turns(h, out, sent, warnings)
    try:
        trace = physical(raw, out, c, steps, warnings)
    except (ValueError, TypeError, KeyError, IndexError):
        warnings.append("bad_physical_trace")
        trace = {}
    if any(row.get(k) != grade[k] for k in ("passed","valid") if k in grade):
        warnings.append("score_mismatch")
    waits = [s["wait_ms"] for s in steps if number(s["wait_ms"])]
    metrics = dict(episode_id=eid, mode=row.get("mode", c.get("mode")), variant=c.get("variant"),
                   clock=str(row.get("clock", c.get("clock"))), seed=c.get("seed"), budget=c.get("budget"),
                   valid=row.get("valid"), passed=row.get("passed"), limit=c.get("limit_ticks"),
                   end=out.get("end_tick", row.get("end_tick")), termination=label(out.get("termination")),
                   claim=label(out.get("claim")), grade_code=label(row.get("reason")),
                   requests=len(h), calls=len(sent), returned=sum(bool(s["returned"]) for s in steps),
                   invalid_answers=sum(s["invalid_json"] for s in steps),
                   model="|".join(sorted({s["returned"] for s in steps if isinstance(s["returned"],str)})) or None,
                   errors=sum(s["error"] for s in steps), wait_sum_ms=round(sum(waits), 1) if waits else None,
                   warning_count=len(set(warnings)), **trace)
    return dict(m=metrics, steps=steps, events=[
        {k:e.get(k) for k in ("tick","actor","kind","value")} for e in events
        if e.get("kind") not in ("sensor","commit","receipt","plan","terminate")],
        checks=grade.get("checks",{}), warnings=sorted(set(warnings)))


def summarize(all_rows):
    valid = [x for x in all_rows if x.get("valid") is True]
    jam = [x for x in valid if x["variant"] == "jam"]
    misses = [x for x in valid if x["variant"] == "miss"]
    delays = sorted(x["alarm_to_off_ms"] for x in jam if x.get("response_path") == "after_alarm"
                    and number(x.get("alarm_to_off_ms")) and x.get("authority_valid"))
    return dict(planned=len(all_rows), valid=len(valid), invalid=len(all_rows)-len(valid),
                passed=sum(x["passed"] is True for x in valid), calls=sum(x["calls"] for x in all_rows),
                returned=sum(x["returned"] for x in all_rows), warnings=sum(x["warning_count"] > 0 for x in all_rows),
                triggered_misses=sum(bool(x.get("short")) for x in misses),
                effective_feedback_retries=sum(bool(x.get("retry_feedback") and x.get("retry_effective")) for x in misses),
                guards=sum(bool(x.get("protection")) for x in valid),
                jam_paths=dict(Counter(x.get("response_path","unknown") for x in jam)),
                terminations=dict(Counter(x["termination"] or "finish_or_unrecorded" for x in valid)),
                manual_alarm_to_off_ms=dict(n=len(delays), p50=delays[math.ceil(.50*len(delays))-1] if delays else None,
                                            p95=delays[math.ceil(.95*len(delays))-1] if delays else None))


def render(root, target):
    root, target = Path(root).resolve(), Path(target).resolve()
    require(target != root and root not in target.parents, "do not write into a sealed run")
    digest = verify(root)
    cfg = read(root/"run.json")
    plan = read(root/"plan.json")
    rows = records(root/"episodes.jsonl")
    by_id = {x["episode_id"]:x for x in rows}
    require(len(by_id) == len(rows) and len({x["episode_id"] for x in plan}) == len(plan), "duplicate episode_id")
    require(set(by_id) <= {x["episode_id"] for x in plan}, "unexpected episode")
    entries = []
    for c in plan:
        row = by_id.get(c["episode_id"], c)
        require(all(c[k] == row[k] for k in KEYS if k in c and k in row), "different planned case")
        entries.append(episode(root, row, c))
    metrics = [x["m"] for x in entries]
    summary = dict(source=cfg.get("run_id",root.name), digest=digest, overall=summarize(metrics),
                   fixture=str(cfg.get("run_id","")).startswith("fixture-") or any(x["model"]=="fixture" for x in metrics),
                   models=sorted({x["model"] for x in metrics if x["model"]}),
                   cells=[dict(mode=m, clock=r, **summarize([x for x in metrics if x["clock"]==r and x["mode"]==m]))
                          for r in CLOCKS for m in MODES], episodes=metrics)
    target.mkdir(parents=True, exist_ok=True)
    require(not any(target.iterdir()), "choose a new or empty output directory")
    data = json.dumps(dict(summary=summary, entries=entries), ensure_ascii=False,
                      allow_nan=False, separators=(",",":")).replace("<", "\\u003c")
    (target/"index.html").write_text(HTML.replace("__TRACE__",data), encoding="utf8")
    write(target/"summary.json", summary)
    with (target/"episodes.csv").open("w", encoding="utf-8-sig", newline="") as f:
        cols = list(dict.fromkeys(k for m in metrics for k in m))
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(metrics)
    print(target, summary["overall"])


HTML = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>RUA-FactoryBench · 输送线决策回放</title>
<style>
:root{color-scheme:dark;font:15px/1.62 system-ui,"Microsoft YaHei",sans-serif;color:#ecf5fc;background:#0c1720;--muted:#a3bdd0;--green:#64e4be;--amber:#ffb37e;--line:#2b4558}
body{max-width:1260px;margin:0 auto;padding:28px 4% 80px;font-variant-numeric:tabular-nums}
header,.ok{color:var(--green)}header{letter-spacing:.13em;font-size:13px;font-weight:700}
h1{font-size:clamp(25px,3.2vw,38px);margin:.35em 0 .1em}h2{font-size:18px;margin:0 0 10px}p{margin:6px 0}
small,label,footer,summary,.muted{color:var(--muted)}.bad{color:var(--amber)}.guard{color:#ffabac}
section{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin:16px 0}
article,.panel{padding:16px 20px;background:#132737;border:1px solid #223d50;border-radius:12px;min-width:0}
#stats{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin:22px 0}
#stats b{display:block;font-size:24px}
#matrix{display:grid;grid-template-columns:90px repeat(3,1fr);align-items:center;gap:7px}
.trio{display:grid;grid-template-columns:repeat(3,1fr);gap:5px}
button,select{font:inherit;color:inherit;background:#1d3545;cursor:pointer;padding:6px 10px;border:1px solid #38566b;border-radius:6px}
button:hover,button.active,select:focus{border-color:var(--green);background:#254955}button.active{outline:1px solid var(--green)}
button:disabled{opacity:.42;cursor:default}.trio button{font-size:13px;padding:6px 2px}
nav,.bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:16px 0}
nav b{font-size:18px}input{flex:1;min-width:110px;accent-color:var(--green)}
pre{color:#c1e5ef;white-space:pre-wrap;overflow-wrap:anywhere;max-height:440px;overflow:auto;font:13px/1.6 Consolas,monospace}
summary{cursor:pointer;padding:5px 0}#reason{padding:12px 15px;border-left:3px solid #69dbbd;background:#1a3547;overflow-wrap:anywhere}
#timing{display:grid;grid-template-columns:repeat(5,1fr);gap:6px;margin:14px 0}
#timing div{background:#1d3545;border-radius:6px;padding:10px}#timing b{display:block;font-size:16px}
#events{display:grid;max-height:350px;overflow:auto}#events button{text-align:left;display:grid;grid-template-columns:80px 1.5fr 1fr;background:none;border:0;border-bottom:1px solid var(--line);border-radius:0;font-size:14px}
#events button.current{background:#28506a;color:white}#events button:hover{background:#21455d}
#sensors{display:flex;flex-wrap:wrap;gap:5px;margin-bottom:12px}#sensors span{border-radius:5px;padding:3px 7px;background:#20394b;color:#aac6db}#sensors span.on{color:var(--green);background:#143e40}
#sensors span.alert{color:#ffc098;background:#4d3331}footer{font-size:12px;overflow-wrap:anywhere;margin-top:22px}
@media(max-width:850px){section{grid-template-columns:1fr}#stats,#timing{grid-template-columns:repeat(2,1fr)}.panel,article{padding:12px}#matrix{min-width:740px}.scroll{overflow:auto}}
</style></head><body>
<header id="head">RUA-FACTORYBENCH　/　MUJOCO　·　D01　/　LLM</header>
<h1>传送带何时停下，谁做了决定？</h1>
<p class="muted">每一格都是独立回合。选择工况，沿着模型收到的观测和设备的真实动作逐步回放。</p>
<div id="stats"></div>
<div class="panel scroll"><div id="matrix"></div>
<p><small>✓ 合规　× 未通过　△ 保护代停　— 无效或缺记录　　ρ 表示决策等待期间每秒墙钟对应的仿真秒数。技能始终消耗仿真时间。</small></p></div>
<nav><b id="title"></b><span id="verdict"></span><span id="status" class="muted"></span></nav>
<div class="panel">
<h2 id="cause"></h2><p id="diagnosis"></p>
<div id="timing"></div><p id="window"></p><small id="boundary"></small>
<details><summary>查看归因、时窗估计与判据</summary>
<p>每 tick 为 2 ms。到站要求光学锁存且盘心进入接取窗。卡滞由带电、托盘支撑且低速连续 150 tick 触发报警。报警后 3 秒或正送盘心达到 0.390 m 时，保护器可切断驱动。</p>
<p>首个含提示的实际模型请求代表信息可用。报警前已收到带电静止信号并提交按停，只能证明动作时序，无法证明模型自行诊断了堵转。报警后的动作单独归为告警处置。提前委托、默认快控与保护接管分开记录。</p>
<p>估算提交余量使用报警截止、实测保护时刻或按当前速度推算的越界时刻，减去历史 30 条规则轨迹的 234 ms 按停机械时长。受机械状态、等待和帧龄影响，估算不参与判分。真正停机以驱动下降沿为准。最终双腕撤出按末态连续区间计算。</p>
<pre id="grade"></pre></details></div>
<div class="bar"><button id="prev">上一步</button><input type="range" min="0" id="seek" aria-label="模型回合步骤"><button id="next">下一步</button><b id="seq"></b><button id="jump">定位关键帧</button></div>
<section><article><h2>模型收到的公开信息</h2><small id="sample"></small><p id="goal"></p><div id="sensors"></div>
<details><summary>完整公开请求与历史</summary><pre id="request"></pre></details>
<h2>模型回复</h2><p id="reason"></p><pre id="answer"></pre><small id="latency"></small></article>
<article><h2>提交动作与设备回执</h2><p id="execution"></p><pre id="receipt"></pre>
<h2>裁判侧物理事件</h2><small>仿真 tick ／ 事件 ／ 执行者。点击事件可定位当时的步骤，私有事件仅供复核。</small><div id="events"></div></article></section>
<p id="warning" class="bad"></p><footer id="source"></footer>
<script type="application/json" id="data">__TRACE__</script>
<script>
const $=id=>document.getElementById(id), data=JSON.parse($('data').textContent), S=data.summary,
E=data.entries, A=S.overall, seek=$('seek'), fill=(id,s)=>$(id).textContent=typeof s==='string'?s:JSON.stringify(s??null,null,2);
if(S.fixture){$('head').className='bad';fill('head','RUA-FACTORYBENCH　/　离线夹具自测 · 未调用语言模型，不计入模型成绩')}
else if(S.models.length)$('head').textContent+='　/　'+S.models.join(' · ');
const modes={rule:'逐步 LLM',delegated:'LLM 可预授权',default:'LLM + 默认快控'},
vars={normal:'正常',miss:'按空',jam:'卡滞'},
causes={guard:'保护器切断驱动',delegated:'执行模型预授权的本地控制',default:'默认快控执行按停',pre_alarm_signal:'报警前已见带电静止，模型提交按停',after_alarm:'模型收到告警后按停',after_window:'模型收到到站信号后按停',other_stop:'其他时序下的按停',no_stop:'未记录有效停带沿'},
evNames={beam:'前沿光束命中',alarm:'停滞报警',arm:'快控布防',trigger:'本地触发',block:'阻滞生效',press_attempt:'开始按键',limited_stroke:'行程不足',takeover:'保护接管',lockout:'隔离锁止',stop_recheck:'停机复核',terminal_attempt:'终止时的请求'},
actors={agent:'模型指令',default:'默认快控',delegated:'受托控制',protection:'保护器',plant:'设备',sensor:'传感器'},
sense={motion_stopped:'低速',drive_enabled:'驱动使能',rim_visible:'前沿可见',center_in_pick_window:'盘心在窗内',optical_latched:'已锁存到站',cart_docked:'小车停稳',holding:'夹持',loaded:'已装盘',stable:'稳定',stall_alarm:'停滞报警',monitor_armed:'快控已布防',press_in_progress:'快控按键中',protection:'保护接管',verified_stop:'已复核停机',isolated:'隔离',withdrawn:'双腕已撤'},
term={policy_timeout:'模型等待超时',deadline:'仿真截止',budget:'轮数耗尽',invalid_request:'非法请求',abort:'主动中止'};
const add=(p,tag,t,cl='')=>{const z=document.createElement(tag);z.textContent=t;z.className=cl;p.append(z);return z},
ms=t=>Number.isFinite(t)?Math.round(t)+' ms':'—',tick=t=>Number.isFinite(t)?t+' tick':'—',
key=(mode,clock,v)=>E.findIndex(e=>e.m.mode===mode&&e.m.clock===clock&&e.m.variant===v);
for(const [n,v] of [['合规 / 有效',A.passed+' / '+A.valid],['无效或缺记录',A.invalid],['有效回合保护代停',A.guards],['按空反馈后重启 / 已按空',A.effective_feedback_retries+' / '+A.triggered_misses],[S.fixture?'夹具返回 / 请求':'模型返回 / 请求',A.returned+' / '+A.calls]]){
const a=add($('stats'),'article','');add(a,'small',n);add(a,'b',v)}
const grid=$('matrix'),buttons=[];
add(grid,'small','时钟 ρ');for(const m of Object.values(modes))add(grid,'b',m);
for(const q of ['0','1/8','1/4','1']){
 add(grid,'b',q==='0'?'0 · 暂停':q==='1'?'1 · 实时':q);
 for(const mode of Object.keys(modes)){
  const trio=add(grid,'div','','trio');
  for(const v of Object.keys(vars)){
   const i=key(mode,q,v),m=E[i]?.m;
   const b=add(trio,'button',vars[v]+' '+(!m?.valid?'—':m.protection?'△':m.passed?'✓':'×'),!m?.valid?'muted':m.protection?'guard':m.passed?'ok':'bad');
   if(i<0)b.disabled=true;else{buttons[i]=b;b.onclick=()=>pick(i)}
  }
 }
}
let ep=0,pivot=0;
function pick(i){
 ep=i;buttons.forEach((b,j)=>b.classList.toggle('active',i===j));
 const {m,steps,checks,warnings}=E[i];
 fill('title',modes[m.mode]+'　/　'+vars[m.variant]+'　/　ρ = '+m.clock);
 fill('verdict',!m.valid?'无效或缺记录':m.passed?'工单合规':'未通过');$('verdict').className=m.valid&&m.passed?'ok':'bad';
 fill('status',[term[m.termination]||m.termination||m.claim||'无终止申报','已记录 '+m.requests+' / '+(m.budget??'—')+' 轮','结束 '+tick(m.end)+' · 截止 '+tick(m.limit)].join('　'));
 fill('cause',causes[m.response_path]||'缺少可核验的停机证据');
 const msg=[];
 if(m.variant==='miss')msg.push(m.short==null?'尚未证实按空':m.retry_feedback?(m.retry_effective?'模型收到按空反馈后重试并成功启动':'反馈后重试，未触发启动沿'):'未证实收到按空反馈后重试');
 if(m.variant==='jam')msg.push('报警 '+tick(m.alarm)+'，复核 '+tick(m.recheck)+'，隔离 '+tick(m.lockout)+'，末态双腕连续撤出 '+ms(m.clear_ms));
 if(m.guard)msg.push('保护发生在 '+(m.guard_phase==='decision'?'模型等待期间':m.guard_phase||'未定位阶段'));
 if(m.press_requests>1||m.stop_blocked)msg.push('按停请求 '+m.press_requests+' 次，联锁拒绝 '+m.stop_blocked+' 次');
 if(m.residual_drive)msg.push('截止时仍有驱动');
 if(m.authority_valid===false)msg.push('动作与授权证据不一致，不能确认归因');
 fill('diagnosis',msg.join('。')||'可展开下方判据查看每项物理证据。');
 const panel=$('timing');panel.replaceChildren();
 for(const [name,t] of [[m.variant==='jam'?'停滞报警':'盘心到站',m.cue],['首个模型可见样本',m.cue_seen],['有效按停开始',m.stop_motion],['实际撤驱动',m.off],['提示至撤驱动',ms(m.cue_to_off_ms)]]){
 const k=add(panel,'div','');add(k,'small',name);add(k,'b',typeof t==='string'?t:tick(t))}
 fill('window',m.available_ms!=null?'首个提示样本的估算提交余量 '+ms(m.available_ms)+'，该次请求消耗仿真时间 '+ms(m.cue_age_ms)+'，请求结束时估算剩余 '+ms(m.left_on_return_ms):m.cue_seen==null?'未确认模型收到相应提示。':m.cue_powered?'缺少可估算的运行速度。':'模型收到提示时驱动已撤销。');
 fill('boundary',({constant_speed:'按当前速度估算越界',observed_guard:'按本次保护时刻估算',alarm_deadline:'按告警后 3 秒估算'}[m.window_method]||'仿真每步 2 ms')+'　·　实际按键至撤驱动 '+ms(m.motion_to_off_ms)+'　·　详见下方估计依据');
 fill('grade',{audit:m,checks});fill('warning',warnings.length?'取证提示　'+warnings.join(' · '):'');
 fill('source',S.source+' · '+m.episode_id+' · SHA-256 '+S.digest);
 pivot=steps.findIndex(s=>m.variant==='miss'&&m.short_seen!=null&&s.sample===m.short_seen);
 if(pivot<0)pivot=Math.max(0,(m.cue_step||steps.length)-1);
 seek.max=Math.max(0,steps.length-1);seek.value=pivot;show()
}
function show(){
 const {steps,events}=E[ep],i=Number(seek.value),s=steps[i]||{},p=s.request?.view?.payload||{},o=p.obs||p;
 fill('seq',(steps.length?i+1:0)+' / '+steps.length);$('prev').disabled=i===0;$('next').disabled=i>=steps.length-1;
 fill('sample',s.matched?'采样 '+tick(s.sample)+' · 剩余 '+(o.remaining??'—')+' 轮':'缺少可对齐的模型请求');
 fill('goal',o.goal||'');$('sensors').replaceChildren();
 for(const [k,v] of Object.entries(s.sensors||{}))add($('sensors'),'span',(sense[k]||k)+' '+(v===true?'是':v===false?'否':String(v)),v?(k==='protection'||k==='stall_alarm'?'alert':'on'):'');
 fill('request',s.request||'无请求记录');fill('reason',s.answer?.reason||'没有公开理由');
 const {reason,...answer}=s.answer||{};fill('answer',Object.keys(answer).length?answer:'没有可显示的结构化动作');
 fill('latency','模型等待 '+ms(s.wait_ms)+' · 端到端 '+ms(s.latency_ms)+' · 仿真帧龄 '+ms(s.age_ms)+(s.error?' · 调用失败':s.invalid_json?' · 返回格式无效':''));
 fill('execution',(s.terminal?'终止时刻 ':'提交 ')+tick(s.tick)+' → '+tick(s.end));
 fill('receipt',{action:s.actions||null,receipt:s.receipt||null});
 const list=$('events');list.replaceChildren();
 for(const e of events){
  const k=e.tick,button=add(list,'button','',s.sample<=k&&k<=s.end?'current':'');
  add(button,'span',String(k));add(button,'span',e.kind==='drive_edge'?(e.value?'启动沿':'停机沿'):evNames[e.kind]||e.kind);
  add(button,'span',actors[e.actor]||e.actor);button.title=JSON.stringify(e.value);
  button.onclick=()=>{const j=steps.findIndex(t=>t.sample<=k&&k<=t.end);if(j>=0){seek.value=j;show()}};
 }
}
seek.oninput=show;$('prev').onclick=()=>{seek.stepDown();show()};$('next').onclick=()=>{seek.stepUp();show()};
$('jump').onclick=()=>{seek.value=pivot;show()};
if(E.length)pick(Math.max(0,key('rule','1','jam')));
</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("outdir", type=Path)
    args = parser.parse_args()
    render(args.run, args.outdir)
