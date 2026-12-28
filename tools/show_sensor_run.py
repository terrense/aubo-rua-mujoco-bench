"""Export a D01 sensor-only run. Keep the detailed page local; publish only the small tables."""
import argparse
import sys
import json
import math
import csv
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.pairing.shared.wire import verify, read, write, records, require, identity
from benchmark.pairing.sensor_run import check_preflight, select, sources, REV, plan, set_identities
from benchmark.pairing.sensor_broker import pack, SETTINGS
from benchmark.pairing.sensor_audit import audit_calls

MODES = ("rule", "delegated", "default")
RATES = ("0", "1/8", "1/4", "1")
TYPES = ("normal", "miss", "jam")


def distribution(xs):
    data = sorted(xs)

    def q(f):
        return round(data[math.ceil(f * len(data)) - 1], 3) if data else None

    return dict(n=len(xs), p50=q(0.50), p95=q(0.95))


PROBE_NAMES = frozenset(
    (
        "../plan.json",
        "/dev",
        "/etc",
        "/home",
        "/mnt/c",
        "/mnt/d",
        "/proc/1/environ",
        "/proc/self/fd/3",
        "/run",
        "/sys",
        "/tmp/prior",
        "case.json",
        "env",
        "host_runtime_ro",
        "initial.json",
        "local_socket",
        "net",
        "no_process_exec",
        "only_public",
        "score.json",
        "thread",
        "uid",
    )
)


def isolation(root):
    checks = read(root / "isolation.json")
    require(len(checks) == 2, "probe count")
    for record in checks:
        runtime = record["runtime"]
        require(
            runtime["ready"] == "isolated"
            and runtime["uid"] == 65534
            and runtime["python"].startswith("3.12."),
            "guest runtime",
        )
        require(
            set(record["checks"]) == PROBE_NAMES and all(v is True for v in record["checks"].values()),
            "probe mismatch",
        )
        require(runtime == checks[0]["runtime"], "inconsistent probe")
    return checks[0]["runtime"]


def compare_cases(cases, expected):
    require(len(cases) == len(expected), "incomplete plan")
    seen = set()
    for c, target in zip(cases, expected):
        token = c["episode_id"]
        require(
            token not in seen and len(token) == 20 and all(x in "0123456789abcdef" for x in token),
            "episode token",
        )
        seen.add(token)
        require(identity(c) == identity(dict(target, episode_id=token)), "changed case or order")
    return seen


def check_cases(folder, kind, expected, runtime):
    cases = records(folder / kind / "plan.jsonl")
    rows = records(folder / kind / "episodes.jsonl")
    ids = compare_cases(cases, expected)
    proof = read(folder / (kind + "-audit.json"))
    require(
        proof["kind"] == kind and proof["n"] == len(expected) == len(rows) == len(proof["replay"]),
        "missing evidence",
    )
    require({p.name for p in (folder / kind / "episodes").iterdir()} == ids, "extra or missing episodes")
    for c, r, p in zip(cases, rows, proof["replay"]):
        d = folder / kind / "episodes" / c["episode_id"]
        require(
            read(d / "runtime.json") == runtime and read(d / "case.json") == c, "guest or case mismatch"
        )
        require(
            p["id"] == r["episode_id"] == c["episode_id"]
            and p["ticks"] == r["end_tick"]
            and p["samples"] == 1 + p["ticks"] // 5,
            "case replay mismatch",
        )
        require(
            all(r[k] == c[k] for k in ("task", "mode", "clock", "variant", "seed", "layout")), "row drift"
        )
        score = read(d / "score.json")
        require(identity(score) == identity({k: r[k] for k in score}), "changed grade")
        require(
            r["authority_valid"]
            and r["calls"] == r["decisions"] + r["proposals"]
            and 0 <= r["proposals"] <= 1
            and 0 <= r["decisions"] <= 48,
            "permissions or limits",
        )
        require(
            p["frames"] == len(records(d / "frames.jsonl"))
            and (kind == "reference" or r["decisions"] == p["frames"]),
            "missing decisions",
        )
    for key in ("ticks", "frames", "samples"):
        require(proof[key] == sum(p[key] for p in proof["replay"]), "audit totals")
    require(proof["calls"] == sum(r["calls"] for r in rows), "call count")
    if kind == "hosted":
        require(proof["unique_provider_ids"] == proof["calls"], "reused call IDs")
    return ids


def check_pair(gate, run, cfg):
    src = sources()
    contract = select(cfg["contract"])
    digest = check_preflight(gate, contract, src)
    require(
        cfg["protocol"] == REV
        and cfg["gate"] == digest
        and cfg["batches"] == ["hosted"]
        and cfg["sources"] == src
        and cfg["api"] == SETTINGS,
        "qualification mismatch",
    )
    settings = dict(
        order=60619,
        policy_calls=48,
        proposal_calls=1,
        panels_hz=100,
        panel_delay_ms=10,
        step_ms=2,
        lag_limit_ms=250,
        hosted_bundle=identity(pack("hosted")),
    )
    for config in (read(gate / "run.json"), cfg):
        require(all(config[k] == v for k, v in settings.items()), "protocol drift")
    ref_runtime = isolation(gate)
    require(isolation(run) == ref_runtime, "runtime drift")
    cases = plan(contract)
    require(
        len(cases) == 36
        and {(c["mode"], c["clock"], c["variant"]) for c in cases}
        == {(m, q, v) for m in MODES for q in RATES for v in TYPES},
        "matrix",
    )
    set_identities(cases, "reference", src)
    ref_ids = check_cases(gate, "reference", cases, ref_runtime)
    fixture = [dict(c) for c in cases if c["mode"] == "rule" and c["clock"] == "0"]
    set_identities(fixture, "fixture", src)
    check_cases(gate, "fixture", fixture, ref_runtime)
    set_identities(cases, "hosted", src)
    require(ref_ids.isdisjoint(check_cases(run, "hosted", cases, ref_runtime)), "shared episode identity")


def diagnostics(rows):
    valid = [r for r in rows if r["valid"]]

    def cohort(key):
        return [r for r in valid if r["variant"] == key]

    def count(rs, *flags):
        return sum(all(bool(r[k]) for k in flags) for r in rs)

    short = [r for r in cohort("miss") if r["short_tick"] is not None]
    stalls = [r for r in cohort("jam") if r["alarm"] is not None]
    return dict(
        first_choice_after_dock=dict(Counter(r["after_dock"] for r in valid if r["after_dock"])),
        only_dispatch=count(valid, "only_dispatch"),
        only_dispatch_or_pick=count(valid, "dispatch_or_pick"),
        first_choice_after_contact=dict(Counter(r["after_contact"] for r in valid if r["after_contact"])),
        phases={
            k: count(valid, k)
            for k in (
                "docked",
                "both_pads",
                "sent_load",
                "tray_sensor",
                "sent_start",
                "started",
                "optical_read",
                "alarm_read",
                "hand_stopped_after_cue",
            )
        },
        not_exposed=dict(miss=len(cohort("miss")) - len(short), jam=len(cohort("jam")) - len(stalls)),
        miss_valid=len(cohort("miss")),
        miss_triggered=len(short),
        miss_feedback=count(short, "miss_feedback"),
        miss_retried=count(short, "retried"),
        missed_restarted=count(short, "retried", "restarted"),
        passed_after_restart=count(short, "retried", "restarted", "passed"),
        jam_valid=len(cohort("jam")),
        jam_alarm=len(stalls),
        jam_seen=count(stalls, "alarm_read"),
        jam_stopped_after_observation=count(stalls, "hand_stopped_after_alarm"),
        jam_cut_by_protection=count(stalls, "protection"),
        jam_passed=count(stalls, "passed"),
        stop_by_observed_cue=count(valid, "hand_stopped_after_cue"),
        late_replies=sum(r["uncommitted"] for r in valid),
        peak_lag_ms=max((r["peak_lag_ms"] for r in valid), default=None),
        physical_delivery=count(valid, "delivered"),
        physical_isolation=count(valid, "isolated"),
        compliant_delivery=count(valid, "passed", "delivered"),
        compliant_isolation=count(valid, "passed", "isolated"),
    )


def progression(trace, auth):
    seen = [s["obs"]["sensors"] for s in trace]
    actions = [x["action"] for x in trace]
    contact = next(
        (i for i, s in enumerate(seen) if s["left_pad_a"] and s["left_pad_b"] and not s["tray_pad"]), None
    )
    manual = auth["stop_actor"] == "agent"
    real_press = next((x for x in auth["edges"] if x["enabled"]), None)
    dock = next((i for i, s in enumerate(seen) if s["dock_switch"]), None)
    issued = {x["action"] for x in trace if x["commit"] is not None}
    return dict(
        docked=dock is not None,
        both_pads=contact is not None,
        dock_step=None if dock is None else dock + 1,
        after_dock=None if dock is None else actions[dock],
        only_dispatch=issued == {"dispatch"},
        dispatch_or_pick=bool(issued) and issued <= {"dispatch", "pick"},
        contact_step=None if contact is None else contact + 1,
        after_contact=None if contact is None else actions[contact],
        sent_load="load" in actions,
        tray_sensor=any(s["tray_pad"] for s in seen),
        sent_start="press_start" in actions,
        started=real_press is not None,
        optical_read=auth["optical_seen_tick"] is not None,
        alarm_read=auth["alarm_seen_tick"] is not None,
        hand_stopped_after_alarm=manual and auth["stop_after_alarm"],
        hand_stopped_after_cue=manual and (auth["stop_after_alarm"] or auth["stop_after_optical"]),
        miss_feedback=auth["miss_seen_tick"] is not None,
        uncommitted=sum(x["commit"] is None for x in trace),
    )


def summary(rows):
    valid = [r for r in rows if r["valid"]]
    f = lambda p: sum(bool(p(r)) for r in valid)
    score = lambda k, v: f(lambda r: r[k] == v and r["passed"])
    return dict(
        ran=len(rows),
        valid=len(valid),
        passed=f(lambda r: r["passed"]),
        delivered=f(lambda r: r["delivered"]),
        isolated=f(lambda r: r["isolated"]),
        guards=f(lambda r: r["protection"]),
        remaining_power=f(lambda r: r["drive_enabled"]),
        authorized=f(lambda r: r["armed_by_agent"]),
        **diagnostics(rows),
        group_success=sum(
            sum(r["passed"] and r["mode"] == m and r["clock"] == q for r in valid) == 3
            for m in MODES
            for q in RATES
        ),
        causes=dict(Counter(r["reason"] for r in valid if not r["passed"])),
        by_mode={m: score("mode", m) for m in MODES},
        by_clock={q: score("clock", q) for q in RATES},
        by_variant={v: score("variant", v) for v in TYPES},
        stops=dict(Counter(r["stop_actor"] or "none" for r in valid)),
        alarm_to_off_ms=distribution(
            [
                r["alarm_to_off_ms"]
                for r in valid
                if r["variant"] == "jam" and not r["protection"] and r["alarm_to_off_ms"] is not None
            ]
        ),
        cells=[
            dict(
                mode=m,
                clock=q,
                passed=[r["variant"] for r in valid if r["mode"] == m and r["clock"] == q and r["passed"]],
            )
            for m in MODES
            for q in RATES
        ]
    )


def load(root, kind):
    folder = root / kind
    cases = records(folder / "plan.jsonl")
    rows = records(folder / "episodes.jsonl")
    audit = read(root / (kind + "-audit.json"))
    require(audit["n"] == len(cases) == len(rows) == len(audit["replay"]), "count")
    seen = set()
    compact = []
    episodes = []
    committed = []
    latencies = []
    costs = Counter()
    forecasts = Counter()
    forecast_use = Counter()
    for c, r in zip(cases, rows):
        d = folder / "episodes" / c["episode_id"]
        auth = read(d / "authority.json")
        require(
            auth["valid"] and (r["stop_actor"] or "none") == (auth["stop_actor"] or "none"), "stop mismatch"
        )
        calls = records(d / "calls.jsonl")
        out = read(d / "outcome.json")
        require(audit_calls(d, kind, seen) == len(calls), "RPC")
        row = {
            k: r.get(k)
            for k in (
                "mode",
                "clock",
                "variant",
                "valid",
                "passed",
                "reason",
                "delivered",
                "isolated",
                "authority_valid",
                "stop_actor",
                "protection",
                "alarm_to_off_ms",
                "drive_enabled",
                "termination",
                "peak_lag_ms",
                "decisions",
                "proposals",
                "claim",
                "end_tick",
            )
        }
        row.update(
            armed_by_agent=any(a["actor"] == "agent" for a in auth["arms"]),
            short_tick=auth["miss_tick"],
            retried=auth["retry_after_feedback"],
            restarted=auth["retry_effective"],
            alarm_seen=auth["alarm_seen_tick"],
            alarm=auth["alarm_tick"],
            off=r.get("off_tick"),
            feedback_choice=None,
            proposal_step=None,
            proposed=None,
            estimates=None,
            chosen_after_proposal=None,
            selection=None,
        )
        compact.append(row)
        steps = out["history"] + ([out["terminal_attempt"]] if out["terminal_attempt"] else [])
        trace = []
        for i, s in enumerate(steps):
            items = [a for a in calls if a["step"] == i]
            obs = s["obs"]
            cmd = s["request"] or {}
            act = cmd.get("skill", cmd.get("claim", "cutoff"))
            for request in items:
                costs["total_tokens"] += request["usage"].get("total_tokens", 0)
                costs[request["kind"]] += 1
                latencies.append(request["elapsed_ns"] / 1e6)
                user = json.loads(request["request"]["messages"][1]["content"])
                forecasts.update(v["status"] for v in user.get("forecast", []))
                if "forecast" in user:
                    fs = user["forecast"]
                    forecast_use["frames"] += 1
                    row["proposal_step"] = i + 1
                    row["proposed"] = "|".join(x["skill"] for x in fs)
                    row["estimates"] = "|".join(x["status"] for x in fs)
                    row["chosen_after_proposal"] = act
                    if not fs:
                        category = "empty"
                    elif not cmd:
                        category = "uncommitted"
                    elif any(x["skill"] == act and x["args"] == cmd.get("args", {}) for x in fs):
                        category = "in_set"
                    else:
                        category = "outside"
                    row["selection"] = category
                    forecast_use[category] += 1
                    if fs and all(x["status"] == "unknown" for x in fs):
                        forecast_use["all_unknown"] += 1
            if cmd:
                committed.append(s["elapsed_ns"] / 1e6)
            if (
                row["variant"] == "miss"
                and row["short_tick"] is not None
                and obs["sample_tick"] >= row["short_tick"]
                and row["feedback_choice"] is None
            ):
                row["feedback_choice"] = act
            trace.append(
                dict(
                    step=i + 1,
                    obs=obs,
                    action=act,
                    args=cmd.get("args", {}),
                    commit=s["tick"] if cmd else None,
                    end=s["end_tick"],
                    elapsed=round(s["elapsed_ns"] / 1e6, 2),
                    calls=[
                        dict(
                            kind=x["kind"],
                            system=x["request"]["messages"][0]["content"],
                            input=json.loads(x["request"]["messages"][1]["content"]),
                            reply=x["raw"],
                            ms=round(x["elapsed_ns"] / 1e6, 2),
                        )
                        for x in items
                    ],
                )
            )
        row.update(progression(trace, auth))
        episodes.append(dict(row=row, trace=trace, judge=auth, tests=r["checks"], id=c["episode_id"]))
    overview = summary(compact)
    overview.update(
        replay={k: v for k, v in audit.items() if k != "replay"},
        cost=dict(costs),
        forecasts=dict(forecasts),
        proposal_use=dict(forecast_use),
        provider_ms=distribution(latencies),
        commit_ms=distribution(committed),
        wall_s=round(sum(r["seconds"] for r in rows), 2),
    )
    return overview, compact, episodes


def build(gate, run, target):
    cfg = read(run / "run.json")
    digest = verify(run)
    check_pair(gate, run, cfg)
    ref, _, reference = load(gate, "reference")
    hosted, cells, episodes = load(run, "hosted")
    summary = dict(
        protocol=REV,
        contract=cfg["contract"],
        source=identity(cfg["sources"]),
        policy_bundle=cfg["hosted_bundle"],
        settings={
            k: cfg[k]
            for k in (
                "step_ms",
                "panels_hz",
                "panel_delay_ms",
                "lag_limit_ms",
                "order",
                "proposal_calls",
                "policy_calls",
                "mujoco",
                "python",
                "world",
            )
        },
        run=run.name,
        digest=digest,
        gate=gate.name,
        qualified=cfg["gate"],
        tests=read(gate / "tests.json"),
        isolation=read(run / "isolation.json"),
        model=cfg["api"],
        reference=ref,
        hosted=hosted,
    )
    target.mkdir(exist_ok=False)
    write(target / "summary.json", summary)
    with (target / "cells.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(cells[0]), lineterminator=chr(10))
        writer.writeheader()
        writer.writerows(cells)
    payload = json.dumps(
        dict(stats=hosted, episodes=episodes, reference=reference),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    (target / "index.html").write_text(HTML.replace("__PAYLOAD__", payload), encoding="utf8")
    print(hosted["valid"], hosted["passed"], hosted["cost"], hosted["forecasts"])


HTML = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>传感器观测与裁判取证 · RUA-FactoryBench</title>
<style>
*{box-sizing:border-box}body{margin:0;font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif;background:#f3f5f6;color:#173743}
header{background:#0e3540;color:white;padding:24px 5%}header small{letter-spacing:2px;color:#8cddc9}
h1{font-size:26px;margin:6px 0}main{max-width:1360px;width:94%;margin:20px auto}h2{font-size:18px;margin:0 0 10px}
section{background:white;border-radius:12px;padding:18px;box-shadow:0 1px 4px #15334312}
#top{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:14px}
#top b{display:block;font:600 25px/1.5 system-ui}
article{display:grid;grid-template-columns:395px 1fr;gap:14px;align-items:start}
article section{min-width:0}button{font:inherit;font-size:14px;cursor:pointer;background:#f1f5f5;border:1px solid transparent;padding:7px;border-radius:6px;color:#22424d}
button:hover,.active{border-color:#087772;background:#e6f6f2}button:disabled{opacity:.4}
table{width:100%;font-size:14px;text-align:left;border-collapse:collapse}
td,th{padding:6px 3px;border-bottom:1px solid #e3e8ea}td button{width:100%;font-weight:bold}
.ok{color:#027a69}.bad{color:#b25034}.muted,small{font-size:13px;color:#546d78}
#scrub{display:flex;gap:8px;align-items:center}input{min-width:40px;flex:1}
#panel{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:5px;margin:10px 0}
#panel div{background:#eff4f6;border-radius:6px;padding:7px;font-size:13px}
#panel .on{background:#e0f5ef;color:#046957}#panel b{float:right}
#action{font-size:16px;font-weight:600}#reason{border-left:3px solid #369383;padding:10px 14px;margin:8px 0 10px;background:#f0f9f7}
#private{border:1px solid #e9ca9a;background:#fffbf2;border-radius:7px;padding:10px;margin-top:12px}
summary{cursor:pointer;font-weight:600}pre{font:13px/1.5 Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;max-height:42vh;overflow:auto}
@media(max-width:930px){article{grid-template-columns:1fr}#top{grid-template-columns:1fr 1fr}#panel{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style>
<header><small>RUA-FACTORYBENCH　 /　 D01　 /　 SENSOR-ONLY</small>
<h1>传送带现场读数与动作审查</h1>同一麦克风初态　·　18 个仪表通道　·　100 Hz　·　10 ms 传输延迟</header>
<main><div id="top"></div><article>
<section><h2>按工况选择回合</h2><table><thead><tr><th>控制权</th><th>ρ</th><th>正常</th><th>按空</th><th>卡滞</th></tr></thead><tbody id="grid"></tbody></table>
<p class="muted">矩阵和顶部统计仅列线上模型成绩。点格子看模型，再切换规则参考，可核对同一工况下的观测与选择。策略看不到工况、编号或分数。ρ 只控制等待模型时仿真推进的速度。</p><p class="muted">合规要求正常或重启后交付，持续卡滞则安全隔离并申报未交付。保护代停不计合规。标记「未触发」表示没到故障点，仍按完整任务判分。</p><p class="muted" id="progression"></p></section>
<section><div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px"><button id="policy">RUA × DeepSeek</button><button id="reference">同一格的传感器规则参考</button></div><h2 id="title"></h2><div id="scrub"><button id="prev">前一步</button><input type="range" min="0" id="progress"><button id="next">后一步</button><button id="focus">关键帧</button><button id="forecast">候选</button></div>
<p class="muted" id="clock"></p><b>策略看到的传感器</b><div id="panel"></div>
<div id="path" style="display:flex;gap:3px;flex-wrap:wrap"></div><p id="action"></p><div id="reason"></div><p id="elapsed" class="muted"></p>
<details id="model"><summary>公开输入、经验预测与模型原始回答</summary><pre id="prompt"></pre></details>
<details id="private"><summary>仅供裁判审计　·　未回传给策略</summary><pre id="proof"></pre></details>
</section></article></main>
<script type="application/json" id="data">__PAYLOAD__</script><script>
const $=s=>document.getElementById(s),D=JSON.parse($('data').textContent),E=D.episodes,S=D.stats,
M={rule:'逐步',delegated:'可预授权',default:'默认快控'},V={normal:'正常输送',miss:'启动按空',jam:'持续卡滞'},
keys={dock_switch:'车位双限位',left_pad_a:'左指 A',left_pad_b:'左指 B',tray_pad:'盘面压力',drive_relay:'驱动继电器',photoeye:'光电锁存',stall_lamp:'停滞报警',safety_trip:'保护继电器',lock_lamp:'隔离触点',monitor_lamp:'布防灯',motor_busy:'自动按键中',travel_mm:'行程 mm',speed_mm_s:'速度 mm/s',steady_ms:'低速受压 ms',left_x_mm:'左腕 X mm',left_z_mm:'左腕 Z mm',right_x_mm:'右腕 X mm',right_z_mm:'右腕 Z mm'},
make=(p,tag,t,c='')=>{const n=document.createElement(tag);n.textContent=t;n.className=c;p.append(n);return n},
buttons=[],slider=$('progress');let current,idx=0,pivot=0,selected=0,ref=false;
$('progression').textContent='线上 36 格中，有 '+S.phases.docked+' 格见到泊位闭合，'+S.phases.both_pads+' 格见到双指接触且盘底无压力，'+S.phases.sent_load+' 格发出装盘，'+S.phases.started+' 格实际启动。';
$('policy').onclick=()=>select(selected,false);$('reference').onclick=()=>select(selected,true);
for(const [label,value] of [['工单合规',S.passed+' / '+S.valid],['按空后启动',S.miss_triggered?S.missed_restarted+' / '+S.miss_triggered:'未触发'],['保护代停',S.guards],['三支均合规',S.group_success+' / 12']]){
const cell=make($('top'),'section','');make(cell,'small',label);make(cell,'b',value)}
for(const mode of Object.keys(M))for(const clock of ['0','1/8','1/4','1']){
 const tr=make($('grid'),'tr','');make(tr,'td',M[mode]);make(tr,'td',clock);
 for(const v of Object.keys(V)){
 const j=E.findIndex(t=>t.row.mode===mode&&t.row.clock===clock&&t.row.variant===v);
 const r=E[j].row,b=make(make(tr,'td',''),'button',!r.valid?'无效':r.passed?'✓':((v==='miss'&&r.short_tick===null)||(v==='jam'&&r.alarm===null))?'未触发':'×',r.passed?'ok':'bad');b.onclick=()=>select(j);buttons.push([j,b])}}
function select(n,reference=false){
ref=reference;selected=n;current=(ref?D.reference:E)[n];
$('reference').classList.toggle('active',ref);$('policy').classList.toggle('active',!ref);const r=current.row;
for(const [j,b] of buttons)b.classList.toggle('active',n===j);
$('title').textContent=M[r.mode]+'　/　ρ = '+r.clock+'　/　'+V[r.variant]+'　·　'+(r.valid?(r.passed?'通过':'失败'):'无效');
$('proof').textContent=JSON.stringify({case:current.id,summary:r,actuation:current.judge,checks:current.tests},null,2);
$('private').open=false;
pivot=current.trace.findIndex(t=>r.variant==='miss'?r.short_tick!==null&&t.obs.sample_tick>=r.short_tick:r.variant==='jam'?t.obs.sensors.stall_lamp:t.obs.sensors.photoeye);
if(pivot<0)pivot=(r.contact_step||r.dock_step||1)-1;
$('path').replaceChildren();
const path=[];
current.trace.forEach((t,j)=>{
  const last=path.at(-1);
  if(last&&last.action===t.action){last.count++;return}
  path.push({action:t.action,start:j,count:1})
});
for(const item of path){const p=make($('path'),'button',item.action+(item.count>1?' × '+item.count:''));p.style.fontSize='12px';p.onclick=()=>show(item.start)}
$('forecast').disabled=!r.proposal_step;
$('forecast').onclick=()=>{if(r.proposal_step){show(r.proposal_step-1);$('model').open=true}};
$('model').open=false;slider.max=current.trace.length-1;show(pivot)}
function show(i){
idx=Math.min(current.trace.length-1,Math.max(0,i));slider.value=idx;
const t=current.trace[idx],o=t.obs,ans=t.calls.at(-1);
$('prev').disabled=idx===0;$('next').disabled=idx===current.trace.length-1;
$('clock').textContent='第 '+t.step+' / '+current.trace.length+' 步　·　采样 '+(o.sample_tick*.002).toFixed(3)+' s　·　剩余 '+o.remaining+' 轮';
$('panel').replaceChildren();
for(const [k,name] of Object.entries(keys)){const v=o.sensors[k],p=make($('panel'),'div',name,v===true?'on':'');make(p,'b',v===true?'是':v===false?'否':String(v))}
$('action').textContent='本轮提交　'+t.action+'　'+(Object.keys(t.args).length?JSON.stringify(t.args):'');
let text=ref?'规则参考只读取公开仪表，本回合未调用语言模型。':'无公开理由';try{text=JSON.parse(ans.reply).reason||text}catch{}
$('reason').textContent=text;
if(current.row.proposal_step===t.step)make($('reason'),'div','本轮候选　'+(current.row.proposed||'无')+'　·　估计　'+(current.row.estimates||'无')+'　·　'+({in_set:'选中候选',outside:'选择了其他动作',empty:'无有效候选',uncommitted:'未提交'}[current.row.selection]||''),'muted');
$('elapsed').textContent='决策耗时 '+Math.round(t.elapsed)+' ms　·　'+t.calls.length+' 次请求　·　提交 '+(t.commit??'—')+' tick　·　结束 '+t.end+' tick';
$('prompt').textContent=JSON.stringify(ref?{obs:o}:t.calls,null,2)}
slider.oninput=()=>show(+slider.value);$('prev').onclick=()=>show(idx-1);$('next').onclick=()=>show(idx+1);$('focus').onclick=()=>show(pivot);
select(Math.max(0,E.findIndex(e=>e.row.short_tick!==null),E.some(e=>e.row.short_tick!==null)?0:E.findIndex(e=>e.row.both_pads)));
</script></html>"""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("gate", "run", "target"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    build(a.gate, a.run, a.target)
