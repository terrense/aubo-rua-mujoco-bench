"""Build one portable, read-only development evidence page.

python -B -m paired_isaac.view runs/grades1 runs/grades2 --out runs/evidence.html
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import diagnose

STATUSES = ("valid", "timeout", "infra_invalid", "insufficient_evidence", "unrun")
PHASES = ("giver", "cohold", "receiver", "placed")


def counts(rows):
    """Timeout counts as an attempted failure. Invalid and missing results stay separate."""
    c = Counter(r["status"] for r in rows)
    if set(c) - set(STATUSES):
        raise ValueError("unknown episode status")
    return dict(planned=len(rows), executed=sum(bool(r["executed"]) for r in rows),
                scored=c["valid"]+c["timeout"],
                passed=sum(r["status"] == "valid" and r["passed"] is True for r in rows),
                **{key:c[key] for key in STATUSES})


def extrema(signal, bins=120):
    """Post-step coordinates, preserving extrema in each bin including single-step spikes."""
    y = np.asarray(signal)
    if y.ndim != 1 or not len(y) or not np.isfinite(y).all():
        raise ValueError("invalid signal")
    width = max(1, (len(y)+bins-1)//bins)
    indices = {0,len(y)-1}
    for a in range(0,len(y),width):
        block = y[a:a+width]
        indices.update((a+int(block.argmin()), a+int(block.argmax())))
    values = [[k+1,round(float(y[k]),2)] for k in sorted(indices)]
    return [p for i,p in enumerate(values) if not 0<i<len(values)-1
            or not values[i-1][1] == p[1] == values[i+1][1]]


def conveyor(path, steps, expected_hash=None):
    """Read two compressed arrays only. Contact verdicts come from the regrade."""
    if expected_hash:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda:f.read(262144),b""):
                h.update(chunk)
        if h.hexdigest() != expected_hash:
            raise ValueError("physics.npz checksum mismatch")
    with np.load(path,allow_pickle=False) as tape:
        q = tape["q"]
        drive = tape["belt_drive"]
    if (q.ndim != 2 or len(q) != steps or q.shape[1] < 22 or drive.shape != (steps,)
            or not np.isin(drive,[-1,0,1]).all()):
        raise ValueError("D01 signal length or drive state mismatch")
    # The AGV hinge coordinates and belt_x are relative to the installation origin.
    agv = np.hypot(q[:,16]-q[0,16],q[:,17]-q[0,17])
    edges = np.flatnonzero(np.diff(np.r_[0,drive,0] != 0)).reshape(-1,2)
    series = [agv*1000, q[:,19]*1000, q[:,20]*1000, q[:,21]*1000]
    return dict(curves=[extrema(s) for s in series], drive=edges.tolist(),
                peaks=[round(float(s.max()),4) for s in series],
                transitions=[[int(k+1),int(drive[k])] for k in np.flatnonzero(np.diff(np.r_[0,drive]))])


def compact(row, root, index):
    keys = ("episode_id","task","policy","layout","seed","replicate","variant","purpose","fault",
            "executed","status","passed","reasons","steps","signal_passed","signal_reasons",
            "legacy_passed","control_replay","batch","checks")
    result = {k:row.get(k) for k in keys}
    eid = row["episode_id"]
    if not eid or Path(eid).name != eid or eid in (".",".."):
        raise ValueError("invalid episode id")
    folder = root/"evidence"/eid
    if diagnose.canonical(diagnose.read(folder/"episode.json")) != diagnose.canonical(row):
        raise ValueError("inconsistent grade " + eid)
    m = row.get("metrics",{})
    fields = ("claim","expected_claim","delivered","isolated","takeover","takeover_confirmed","termination",
              "attempts","residual_drive","stall_ticks","stable_in_window_ticks","first_travel_m",
              "final_tray_x_m","final_belt_m_s","system_stopped","autonomous_recovery","violations",
              "force_N","mass_kg","scale_g","mass_g","observed_light","retained_shift_m",
              "giver_ticks","receiver_ticks","cohold_ticks","placed_ticks","strokes","rounds")
    result.update(source=index, m={k:m[k] for k in fields if k in m},
                  clock=row["clock"], budget=row["budget"], offset=row.get("physics",{}).get("offset_m"))
    if not row["executed"]:
        return result
    if row["task"] == "B01":
        result["phases"] = [e for e in row.get("events",[]) if e["kind"] in PHASES]
    if row["task"] == "D01":
        try:
            result["belt"] = conveyor(folder/"physics.npz",row["steps"],
                                      (row.get("raw_sha256") or {}).get("physics.npz"))
        except (KeyError, ValueError, OSError) as exc:
            raise ValueError(f"cannot verify D01 signals {eid}") from exc
        result["dock"] = next((e["end"] for e in row["events"] if e["kind"] == "agv_docked"),None)
    return result


def prepare(paths):
    paths = list(map(Path,paths))
    audit = diagnose.diagnose(paths)
    pairs = {}
    for g in audit["groups"]:
        for mode,p in g["policies"].items():
            for branch,ep in p["episodes"].items():
                if g["identity"]["purpose"] == "weights":
                    keys = ("scale_g","choice","correct_choice","scale_masked","scale_channel_ok")
                    pre = p.get("prefix",{}).get("no_early_cue")
                else:
                    keys = ("triggered","intervention_tick","observed_tick","drive_on_tick","drive_off_tick",
                            "effect_actor","takeover_tick","takeover_end_tick","recheck_tick",
                            "observed_to_effect_ms","decision","first_stationary_powered_observation_tick")
                    pre = p.get("prefix",{}).get(branch,{}).get("before_trigger_equal")
                pairs[ep["episode_id"]] = dict(prefix=pre,trace_errors=ep["trace_errors"], **{k:ep[k] for k in keys})
    rows = []
    seen = set()
    for index,root in enumerate(paths):
        source = audit["sources"][index]
        raw = (root/"episodes.jsonl").read_bytes()
        if hashlib.sha256(raw).hexdigest() != source["rows_sha256"]:
            raise ValueError("view changed during collection")
        for line in raw.splitlines():
            r = json.loads(line)
            eid = r["episode_id"]
            if eid in seen:
                raise ValueError("duplicate episode "+eid)
            seen.add(eid)
            if r["clock"]["dt_s"] != .002:
                raise ValueError("this view requires 2 ms units")
            data = compact(r,root,index)
            if eid in pairs:
                data["audit"] = pairs[eid]
            fields = ("group_id","purpose","replicate","clock","budget","policy","policy_hash",
                      "permissions","controller_sha256","implementation_sha256","prompt_sha256")
            data["group"] = diagnose.digest([r[k] for k in fields]+[source["contract_status"]])
            rows.append(data)
    return dict(rows=rows, counts=counts(rows), sources=audit["sources"])


def render(data):
    payload = json.dumps(data, ensure_ascii=True, separators=(",",":"), allow_nan=False)
    # The script tag is raw text to the HTML parser, including for application/json.
    return PAGE.replace("__PAYLOAD__",payload.replace("<",r"\u003c"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grades",type=Path,nargs="+")
    parser.add_argument("--out",type=Path,required=True)
    a = parser.parse_args(argv)
    if a.out.suffix.lower() != ".html":
        parser.error("expected a new .html file")
    if a.out.exists():
        raise FileExistsError(a.out)
    data = prepare(a.grades)
    page = render(data)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    with a.out.open("xb") as f:
        f.write(page.encode("utf-8"))
    print(json.dumps(data["counts"],sort_keys=True),str(a.out))
    return 0


PAGE = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:">
<title>FactoryBench · 工单证据</title>
<style>
:root{--paper:#f4f6f5;--ink:#102e35;--mid:#50656a;--line:#dfe6e5;--sea:#087d71;--red:#ae4025;--gold:#9c6014}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:14px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header{background:#10343c;color:#fff;padding:27px 0 48px}main,header>div{width:min(1480px,94%);margin:auto}main{margin-top:-28px;padding-bottom:60px}
h1{font-size:28px;letter-spacing:.06em;margin:5px 0}h2{font-size:20px;margin:30px 0 6px}h3{font-size:15px;margin:16px 0 8px}
p{margin:5px 0 12px}small,p,summary{color:var(--mid);font-size:13px}header p{color:#d7eeee;margin-bottom:0}
mark{color:#77e7cb;font:bold 12px monospace;background:none;letter-spacing:.15em}
.card,details,.filters{background:white;border:1px solid var(--line);border-radius:12px;padding:15px 18px;margin:8px 0}
.flex,.filters{display:flex;flex-wrap:wrap;align-items:center;gap:10px}.flex{justify-content:space-between}
.filters{position:sticky;top:4px;z-index:3;box-shadow:0 6px 14px #1f414809}
select,input,button{font:inherit;color:var(--ink);border:1px solid #cad5d5;background:white;border-radius:6px;padding:6px 9px;max-width:100%}
button,summary,select{cursor:pointer}button:hover{background:#e6f1ef}strong{font-weight:650}.muted{color:var(--mid)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(125px,1fr));gap:8px}
.stat{padding:11px 15px;background:white;border-radius:10px;border:1px solid var(--line);overflow-wrap:anywhere}
.stat b{display:block;font-size:23px} .ok{color:var(--sea)}.bad{color:var(--red)}.warn{color:var(--gold)}
.panel{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(345px,100%),1fr));gap:10px}
.panel .card{margin:0;min-width:0}.chip{font-size:12px;font-weight:bold;padding:3px 8px;border-radius:5px;background:#eef4f2;white-space:nowrap}
.scroll{overflow:auto;max-height:520px}table{width:100%;border-collapse:collapse;font-size:13px;text-align:left;white-space:nowrap}
td,th{padding:9px 11px;border-bottom:1px solid var(--line);vertical-align:top}th{background:#edf3f3;position:sticky;top:0;color:#435b5e;z-index:1}
td.wrap{white-space:normal;min-width:180px;overflow-wrap:anywhere}tr:hover{background:#f3f8f6}code{font:12px/1.6 monospace;overflow-wrap:anywhere}
dl{display:grid;grid-template-columns:1fr auto;margin:8px 0;font-size:13px}dt,dd{padding:4px 0;border-bottom:1px solid #eef2f2}dt{color:var(--mid)}dd{margin:0;text-align:right}
svg{width:100%;display:block}svg text{font-size:11px;fill:#42595c}summary{font-weight:600}a{color:#08796a}
@media(max-width:750px){.filters{position:static}.filters>*{max-width:47%}.card{padding:12px}h1{font-size:22px}}
</style>
<header><div><mark>FACTORYBENCH &nbsp; / &nbsp; PHYSX GPU</mark>
<h1>双臂工单证据复核</h1>
<p>开发集 · Isaac Sim 5.1 · 500 Hz · 原始轨迹与独立复判。各实验用途和重复轮次分列，不能由此推断实机表现。</p>
</div></header>
<main>
<div class="filters"><strong>筛选</strong><select id="task" aria-label="工单"></select>
<select id="policy" aria-label="策略"></select><select id="purpose" aria-label="实验用途"></select>
<select id="state" aria-label="结果"></select>
<input id="search" type="search" placeholder="回合 ID、种子或失败原因" aria-label="搜索"><button id="clear">重置</button></div>
<div id="stats" class="grid"></div>
<p>计分分母为有效回合与策略超时之和。未跑、基础设施无效、证据不足单列。总数仅供查账，跨任务合计不作为排名。</p>
<section id="failure"></section>
<section id="line"></section><section id="scale"></section><section id="handoff"></section>
<section id="ledger"></section><details><summary>复现信息与证据来源</summary>
<p>输入为本地 regrade 目录。复核 episodes.jsonl 摘要和对应 episode.json。D01 按归档摘要校验 physics.npz，再提取 q 和 belt_drive。其余判据、称重及交接区间来自该次独立复判。图表未重新积分物理。不同判分版本的 SHA-256 单列供复查。</p>
<div id="sources"></div></details></main>
<script id="payload" type="application/json">__PAYLOAD__</script>
<script>
"use strict";
const $=id=>document.getElementById(id), data=JSON.parse($("payload").textContent);
const esc=x=>String(x??"—").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const label={feedback:"公开反馈",open_loop:"首帧开环",expert:"真值专家",category:"类别查表",masked:"遮挡称重",
recovery:"三支恢复",pilot:"原工单",weights:"配重",fixture:"工装",mic:"麦克风",
normal:"正常",short:"首次按空",jam:"持续堵转",protection:"独立保护",unattributed:"未归因",
valid:"有效",infra_invalid:"基础设施无效",insufficient_evidence:"证据不足",unrun:"未跑",timeout:"超时",
passed:"合规",failed:"失败",delivered:"已交付",isolated:"隔离未交付",retained:"留台",reloaded:"回车",
rejected_left:"剔除左件",rejected_right:"剔除右件",pick:"抓取回车",retain:"留台",pick_left:"抓左",pick_right:"抓右"};
const name=x=>esc(Object.hasOwn(label,x)?label[x]:x);
const number=(x,n=0)=>Number.isFinite(x)?x.toFixed(n):"—";
const yn=(x,a="是",b="否")=>x==null?"—":x?a:b;
const status=r=>r.status==="valid"?(r.passed?"passed":"failed"):r.status;
const tag=r=>'<span class="chip '+(status(r)==="passed"?"ok":["failed","timeout"].includes(status(r))?"bad":"warn")+'">'+name(status(r))+'</span>';
const option=(v,t)=>'<option value="'+esc(v)+'">'+t+'</option>';
const unique=x=>[...new Set(x)];
const table=(titles,rows)=>'<div class="scroll"><table><thead><tr>'+titles.map(t=>'<th>'+t+'</th>').join("")+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join("")+'</tr>').join("")+'</tbody></table></div>';
const source=r=>esc(data.sources[r.source].view), caseLabel=r=>esc(r.task)+" · L"+esc(r.layout)+" / "+esc(r.seed)+" · R"+esc(r.replicate);
const mode=r=>name(r.policy)+" · "+name(r.purpose), time=r=>"ρ "+esc(r.clock.rho)+" · "+esc(r.budget.rounds)+" 轮"+(r.clock.delay_ms?" · +"+esc(r.clock.delay_ms)+" ms":"");
const id=r=>'<code>'+esc(r.episode_id)+'</code>', reason=r=>esc([...(r.reasons||[]),...(r.m.violations||[]),...(r.audit?.trace_errors||[])].join(" · ")||"—");
const single=r=>r.fault!=="normal"||r.purpose==="recovery"?name(r.fault):esc(r.variant);
const filters={task:"全部工单",purpose:"全部用途",policy:"全部策略",state:"全部结果"};
Object.keys(filters).forEach(k=>{
 const values=unique(data.rows.map(r=>k==="state"?status(r):r[k])).sort();
 $(k).innerHTML=option("",filters[k])+values.map(v=>option(v,name(v))).join("");
 $(k).onchange=update;
});
$("search").oninput=update;
$("clear").onclick=()=>{[...Object.keys(filters),"search"].forEach(k=>$(k).value="");update()};
$("sources").innerHTML=data.sources.map(s=>'<p><b>'+esc(s.view)+'</b> · '+esc(s.contract_status)+'<br>回合表 &nbsp; <code>'+esc(s.rows_sha256)+'</code><br>复判代码 &nbsp; <code>'+esc(s.judge_sha256)+'</code></p>').join("");
function overview(rows){
 const n=k=>rows.filter(r=>r.status===k).length;
 const stats=[["计划",rows.length],["已执行",rows.filter(r=>r.executed).length],["有效",n("valid")],
 ["合规 / 计分",rows.filter(r=>status(r)==="passed").length+" / "+(n("valid")+n("timeout")),"ok"],
 ["策略超时",n("timeout")],["设施无效",n("infra_invalid")],["证据不足",n("insufficient_evidence")],["未跑",n("unrun")],
 ["保护接管",rows.filter(r=>r.m.takeover).length,"warn"]];
 $("stats").innerHTML=stats.map(([k,v,c])=>'<div class="stat"><small>'+k+'</small><b class="'+(c||"")+'">'+v+'</b></div>').join("");
 const missed=rows.filter(r=>status(r)!=="passed");
 $("failure").innerHTML=missed.length?'<details><summary class="bad">失败与未计分记录 · '+missed.length+' 条</summary>'+
 table(["回合","场景","策略 / 用途","条件","结果","关键判据及异常"],missed.map(r=>[id(r),caseLabel(r),mode(r),single(r),tag(r),reason(r)]))+'</details>':"";
}
function chart(r,total,start){
 if(!r.belt)return '<p>无可读取轨迹</p>';
 const a=r.audit||{}, b=r.belt, x=t=>75+302*(t-start)/(total-start);
 let svg='<svg viewBox="0 0 390 230" role="img" aria-label="小车、载盘、驱动与开关行程">';
 const rect=(l,t,w,h,c)=>'<rect x="'+l+'" y="'+t+'" width="'+w+'" height="'+h+'" fill="'+c+'"/>';
 const line=(l,t,w,z,c)=>'<path d="M'+l+' '+t+' L'+w+' '+z+'" stroke="'+c+'" stroke-dasharray="3 2"/>';
 const text=(l,t,title,anchor="start")=>'<text x="'+l+'" y="'+t+'" text-anchor="'+anchor+'">'+esc(title)+'</text>';
 for(let i=0;i<5;i++)svg+=rect(75,9+i*41,302,32,"#f1f5f5");
 for(const [begin,end] of b.drive)if(end>start)svg+=rect(x(Math.max(begin,start)),100,x(end)-x(Math.max(begin,start)),14,"#158074");
 svg+=text(0,111,"驱动使能");
 const titles=["小车位移","载盘行程","启动键","停止键"];
 b.curves.forEach((points,k)=>{
   const base=[41,82,164,205][k], high=Math.max([4000,550,12,12][k],b.peaks[k]);
   const y=v=>base-30*Math.max(v,0)/high;
   svg+=text(0,base-17,titles[k])+text(0,base-3,number(b.peaks[k],k>1?2:0)+" mm");
   if(k>1)svg+=line(75,y(4),377,y(4),"#ad7422");
   let first=points.findIndex(p=>p[0]>=start);
   if(first<0)return;
   const series=points.slice(Math.max(0,first-1)).map(([t,v])=>x(Math.max(t,start)).toFixed(1)+","+y(v).toFixed(2)).join(" ");
   svg+='<polyline points="'+series+'" stroke="'+(k<2?"#155b72":"#0b796d")+'" stroke-width="1.8" fill="none"/>';
 });
 for(const [t,c] of [[a.intervention_tick,"#925fc6"],[a.takeover_tick,"#c33920"]])
  if(t!=null&&t>=start)svg+=line(x(t),7,x(t),206,c);
 for(let i=0;i<5;i++){
  const t=start+(total-start)*i/4;
  svg+=text(x(t),223,number(t*.002,1)+"s",i===0?"start":i===4?"end":"middle");
 }
 return svg+"</svg>";
}
function lineCard(r,total,start){
 const m=r.m,a=r.audit||{}, belt=r.belt;
 const edges=(belt?.transitions||[]).map(([t,v])=>t+(v?" 开":" 关")).join(" / ");
 const phases=[["小车入位",r.dock],["实测驱动沿",edges||"无记录"],
 ["接触峰值 · mm",(m.strokes||[]).map(s=>(s[0]?"停 ":"启 ")+number(s[3]*1000,3)).join(" / ")||"—"]];
 if(r.purpose==="recovery"){
  const d=a.decision;
  if(r.fault!=="normal")phases.push(["干预前公开记录一致",yn(a.prefix)],["设备干预 / 触发确认",esc(a.intervention_tick)+" / "+yn(a.triggered)]);
  if(r.fault==="jam")phases.push(["首次可见带电零速",a.first_stationary_powered_observation_tick]);
  phases.push(["判据满足后首次观测",a.observed_tick],["决策提交 / 动作结束",d?esc(d.submit_tick)+" / "+esc(d.end_tick):"—"],
   ["生效来源 / 观测后延时",name(a.effect_actor)+" / "+number(a.observed_to_effect_ms)+" ms"],
   ["接管起止",a.takeover_tick!=null?esc(a.takeover_tick)+" – "+esc(a.takeover_end_tick):"—"],
   ["停止后复核",a.recheck_tick]);
 }
 phases.push(["窗内稳放 / 门槛",number(m.stable_in_window_ticks)+" / 250 步"],["申报 / 物理交付",name(m.claim)+" / "+yn(m.delivered)]);
 const verdict=status(r)==="passed"?"":'<p class="bad">'+reason(r)+'</p>';
 return '<article class="card"><div class="flex"><strong>'+single(r)+'</strong>'+tag(r)+'</div>'+chart(r,total,start)+
 '<dl>'+phases.map(([k,v])=>'<dt>'+k+'</dt><dd>'+(v??"—")+'</dd>').join("")+'</dl>'+verdict+id(r)+'<br><small>'+source(r)+' · 工位 '+esc(r.offset?.join(", "))+'</small></article>';
}
function conveyor(rows){
 const list=rows.filter(r=>r.task==="D01");
 if(!list.length){$("line").innerHTML="";return}
 const groups=new Map();
 for(const r of list){
  const k=r.purpose==="recovery"?r.group:r.episode_id;
  if(!groups.has(k))groups.set(k,[]);
  groups.get(k).push(r);
 }
 const ordered=[...groups.values()].sort((a,b)=>Number(b[0].purpose==="recovery")-Number(a[0].purpose==="recovery"));
 $("line").innerHTML='<h2>D01  ·  输送线对照</h2><div class="flex"><select id="pickGroup" aria-label="D01 对照组">'+
 ordered.map((rows,i)=>{const r=rows[0];return option(i,(i+1)+" · "+caseLabel(r)+" · "+mode(r)+" · "+time(r)+" · "+rows.length+" 回合")}).join("")+
 '</select><label><input type="checkbox" id="zoom">放大按键阶段</label></div><p>横轴为仿真秒，数字为各通道全程峰值。绿色带为实测使能，黄虚线为 4 mm 行程门槛，紫线为干预，红线为保护接管。位移相对小车首帧，载盘取关节行程。曲线按分段极值抽稀，精确时点见下表。</p><div class="panel" id="curves"></div>'+
 '<p>表中时点采用步末计数，每步 2 ms。按空看第二次启动，其余看停止。开环按首帧计划执行，保护接管后的停机单列。工位、时钟或触发前公开消息有差异时，保留为诊断样本。</p>';
 const draw=()=>{
  const chosen=ordered[Number($("pickGroup").value)||0], full=Math.max(1,...chosen.map(r=>r.steps||1));
  const starts=chosen.flatMap(r=>(r.m.strokes||[]).map(s=>s[1]));
  const begin=$("zoom").checked&&starts.length?Math.max(0,Math.min(...starts)-600):0;
  const order=["normal","short","jam"];
  $("curves").innerHTML=chosen.slice().sort((a,b)=>order.indexOf(a.fault)-order.indexOf(b.fault)).map(r=>lineCard(r,full,begin)).join("");
 };
 $("pickGroup").onchange=draw;$("zoom").onchange=draw;draw();
}
function scales(rows){
 const list=rows.filter(r=>["C04","H02"].includes(r.task));
 $("scale").innerHTML=list.length?'<h2>C04 / H02  ·  分流与称重</h2><p>C04 按载荷称重，超过 60 g 留台。H02 依次列左右两侧法向力，剔除轻件。独立复判窗口与策略读数的采样窗口可能不同。前缀一致核查包括称重回执和时钟。</p><div class="card">'+
 table(["场景","策略 / 用途","条件","复判测量","公开读数 · g","前缀一致","首个选择","申报","物理判定","合规","回合"],
 list.map(r=>{const a=r.audit||{},m=r.m;
 return [caseLabel(r),mode(r),single(r),r.task==="C04"?number(m.scale_g,3)+" g":(m.force_N||[]).map(v=>number(v,4)).join(" / ")+" N",
 a.scale_masked?"已遮挡":esc(Array.isArray(a.scale_g)?a.scale_g.join(" / "):a.scale_g),yn(a.prefix),name(a.choice),name(m.claim),
 yn(r.signal_passed,"通过","失败"),tag(r),id(r)]}))+ '</div>':"";
}
function handoff(rows){
 const list=rows.filter(r=>r.task==="B01");
 const span=(r,k)=>{const v=r.m[k+"_ticks"]; return v==null?"—":'<b class="'+(r.checks?.[k]?"ok":"bad")+'">'+number(v*2)+'</b>'};
 const lanes=r=>'<svg viewBox="0 0 235 19" style="width:235px">'+(r.phases||[]).map(e=>{
  const c={giver:"#2e6d96",cohold:"#df8c19",receiver:"#098277",placed:"#668652"}[e.kind];
  return '<rect y="3" height="13" x="'+235*e.start/r.steps+'" width="'+235*(e.end-e.start)/r.steps+'" fill="'+c+'"><title>'+esc(e.kind)+" "+esc(e.start)+" – "+esc(e.end)+'</title></rect>'}).join("")+'</svg>';
 $("handoff").innerHTML=list.length?'<h2>B01  ·  双臂空中交接</h2><p>连续时长以毫秒计。左独持、共持、右独持取最长连续段，稳放取末尾连续段。时序条只绘制按顺序达标的区间，悬停查看步号。</p><div class="card">'+
 table(["场景","策略 / 用途","左独持 ≥100","共持 ≥80","右独持 ≥100","稳放 ≥500","本回合时序","合规","回合"],
 list.map(r=>[caseLabel(r),mode(r),span(r,"giver"),span(r,"cohold"),span(r,"receiver"),span(r,"placed"),lanes(r),tag(r),id(r)]))+'</div>':"";
}
function update(){
 const q=$("search").value.trim().toLowerCase();
 const rows=data.rows.filter(r=>Object.keys(filters).every(k=>!$(k).value||$(k).value===(k==="state"?status(r):r[k]))&&
 [r.episode_id,r.seed,r.variant,r.fault,reason(r),r.batch].join(" ").toLowerCase().includes(q));
 overview(rows);conveyor(rows);scales(rows);handoff(rows);
 const verdict=b=>yn(b,"通过","失败");
 $("ledger").innerHTML='<h2>逐例台账 · '+rows.length+'</h2><p>独立物理列保留原工单定义。D01 堵转时未完成交付，仍可按恢复工单的隔离判据合规。破折号表示缺记录或不适用。</p><div class="card">'+
 table(["回合","场景","策略 / 用途","条件","时钟 / 预算","步数","旧判据","控制回放","独立物理","恢复或原单合规","原因","来源"],
 rows.map(r=>[id(r),caseLabel(r),mode(r),single(r),time(r),number(r.steps),verdict(r.legacy_passed),verdict(r.control_replay),verdict(r.signal_passed),tag(r),reason(r),source(r)]))+'</div>';
}
update();
</script></html>"""


if __name__ == "__main__":
    raise SystemExit(main())
