"""Build an offline, pairwise comparison of public execution records."""
import argparse
import json
from pathlib import Path
from difflib import SequenceMatcher
from itertools import zip_longest
from urllib.parse import quote


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def episode(folder, ref, model):
    key = ref["route"] + "__" + ref["condition"]
    path = folder / key
    s = read(path / "summary.json")
    if any(s[k] != ref[k] for k in ("route", "condition", "seed", "item", "delivered")):
        raise ValueError("汇总与单回合记录不符 " + key)
    steps = read(path / "steps.json")
    s["steps"] = steps
    s["calls"] = []
    if model:
        for line in (path / "inference.jsonl").read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            c = json.loads(line)
            response = c["response"]
            try:
                a = json.loads(response) if isinstance(response, str) else response
            except ValueError:
                a = {}
            # Keep the public action protocol only. Never inline raw inference logs.
            allowed = ("capability", "arguments", "type", "finish", "claimed_success")
            action = {k: a[k] for k in allowed if isinstance(a, dict) and k in a}
            s["calls"].append(dict(action=action, view=c["request"]["view"],
                                   index=c["index"], wait_s=c.get("wait_s")))
        for step, call in zip(steps, s["calls"]):
            if step["capability"] != call["action"].get("capability"):
                raise ValueError("动作与物理记录不对应 " + key)
        if len(s["calls"]) < len(steps):
            raise ValueError("模型记录缺失 " + key)
    return s


def paired(a, b):
    names = lambda obj: [x["capability"] for x in obj["steps"]]
    pairs = []
    for _, i, j, k, l in SequenceMatcher(None, names(a), names(b), autojunk=False).get_opcodes():
        pairs.extend(zip_longest(range(i, j), range(k, l)))
    pairs.extend((i, None) for i in range(len(a["steps"]), len(a["calls"])))
    return pairs


def build(root):
    root = Path(root).resolve()
    rows = []
    refs = {(r["route"], r["condition"], r["item"], r["seed"]): r
            for r in read(root / "rules" / "episodes.json")}
    for group in ["deepseek", "probe"]:
        src = root / group / "episodes.json"
        if group == "probe" and not src.exists():
            continue
        for r in read(src):
            key = r["route"] + "__" + r["condition"]
            m = episode(src.parent, r, True)
            b = episode(root / "rules", refs[r["route"], r["condition"], r["item"], r["seed"]], False)
            film = root / "videos" / (key + ".mp4")
            movie = "videos/" + quote(film.name) if film.is_file() and film.stat().st_size else ""
            rows.append(dict(key=key, group=group, m=m, b=b, pairs=paired(m, b), movie=movie))
    data = json.dumps(rows, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    dest = root / "index.html"
    dest.write_text(HTML.replace("__DATA__", data.replace("<", r"\u003c")), encoding="utf-8")
    print(f"{len(rows)} pairs, {sum(bool(r['movie']) for r in rows)} videos, {dest}")
    return dest


HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>双臂递送 · DeepSeek 与规则专家</title>
<style>
:root{--bg:#eef3f6;--line:#dbe5ea;--ink:#162f42;--sub:#526978;--teal:#006e60;--blue:#245498;--navy:#102f43}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:var(--bg);font:14px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
h1,h2,h3,p{margin:0}h1{font-size:21px}h2{font-size:18px}h3{font-size:15px}
button,select{font:inherit;color:inherit;background:white;cursor:pointer;padding:6px 10px;border:1px solid var(--line);border-radius:7px;max-width:100%}
button:hover,select:hover{background:#effaf7;border-color:var(--teal)}
button[aria-pressed=true]{color:white;background:var(--teal);border-color:var(--teal)}
button:focus-visible,a:focus-visible,select:focus-visible{outline:3px solid #db8937;outline-offset:-2px}
[hidden]{display:none!important}.wrap{width:min(95%,1450px);margin:auto}
header{background:var(--navy);color:white;padding:17px 0}header small{color:#bcdadf}
a{color:var(--teal);text-decoration:none;font-weight:600}nav a{color:#e1f6fa;padding:6px 10px}
nav a:hover{color:#72e4c7}.row,.split{display:flex;gap:9px;align-items:center;flex-wrap:wrap}.split{justify-content:space-between}
.card{background:#fff;border:1px solid var(--line);border-radius:13px;min-width:0;overflow:hidden}
.pad{padding:14px 17px}.mt{margin-top:15px}.muted,small{font-size:13px;color:var(--sub)}
.kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));padding:15px 0;margin:16px 0}
.stat{padding:0 19px;border-left:1px solid var(--line);display:grid;gap:3px}.stat:first-child{border:0}
.stat strong{font-size:24px;line-height:1.3}.stat strong span{font-size:14px;font-weight:500;margin-left:10px;color:var(--sub)}.stat:nth-child(2) strong{color:var(--teal)}
.work{display:grid;grid-template-columns:minmax(0,1.47fr) minmax(410px,1fr);gap:14px;align-items:stretch;scroll-margin-top:12px}
#choose{width:286px;font-size:13px}.tag{display:inline-block;font-size:12px;line-height:1.5;padding:3px 7px;border-radius:5px;font-weight:600}
.good{background:#def5ec;color:#00644f}.bad{background:#fee9e7;color:#a33431}.info{background:#eaf2fd;color:var(--blue)}.warn{background:#fff0d5;color:#854908}
.screen{container-type:inline-size;background:#0c1b2b;color:white}
video{display:block;width:100%;aspect-ratio:1504/856;object-fit:contain}
@supports(width:1cqw){video:not(:fullscreen){height:calc(56.92cqw + 49px);object-position:top}}
#novid{display:grid;align-content:center;text-align:center;min-height:185px;padding:24px;gap:8px}#novid p{color:#c0dbe6;max-width:40em;margin:auto}
#task{font-size:13px}.results{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-top:10px}
.result{padding:11px 12px;border-radius:8px;border:1px solid var(--line);background:#f7fafa}
.result p{margin:4px 0;overflow-wrap:anywhere}.result strong{font-size:14px}.result small{display:block;font-size:12px}
#shortcuts{margin-top:9px}#shortcuts button{font-size:12px;padding:4px 8px}
.track{display:flex;flex-direction:column}.track .pad{padding-bottom:10px}
.cap,.pair{display:grid;grid-template-columns:1fr 1fr}.cap{font-size:13px;font-weight:600;background:#eff4f7;padding:8px 12px}
#list{position:relative;overflow-y:auto;min-height:310px;flex:1 1 0;overscroll-behavior:contain}
.pair{border-bottom:1px solid #e6edf1;align-items:stretch}.pair:last-child{border-bottom:0}
.pair button,.gap{border:0;border-radius:0;text-align:left;padding:8px 11px;font-size:13px;line-height:1.5;min-width:0;overflow-wrap:anywhere}
.pair>:last-child{border-left:1px solid #e8eef1}.pair button small{display:block;font-size:12px}
.pair button.focus{background:#e3f5f0;box-shadow:inset 4px 0 var(--teal)}.pair button.other{background:#f2f9f8}
.pair b{color:var(--sub);font-size:12px;margin-right:6px}.pair .flag{color:#91470a}.pair .denied{color:#a23630}
.gap{background:#f8fafb;text-align:center;color:#869ba9}.detail{border-top:1px solid var(--line);padding:12px 14px;background:#fbfdfe}
#stepTitle{font-size:13px;overflow-wrap:anywhere}#tabs{display:flex;gap:5px;flex-wrap:wrap;margin:8px 0}
#tabs button{font-size:12px;padding:4px 7px}pre{margin:0;background:#112f42;color:#ddf6f5;border-radius:8px;padding:12px;height:176px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.53 Consolas,"Microsoft YaHei",monospace}
.scroll{overflow:auto}#caseRows{max-height:455px}table{border-collapse:separate;border-spacing:0;white-space:nowrap;width:100%;font-size:13px}
th,td{border-bottom:1px solid #e6edf1;padding:9px 14px;text-align:left}th{background:#f1f6f8;color:#486272;position:sticky;top:0}
tr:last-child td{border-bottom:0}#cases tr{cursor:pointer}#cases tr:hover{background:#f3fbfa}#cases tr.selected{background:#eaf7f3}
td button{border:0;color:var(--teal);padding:2px 0;background:none;font-weight:600}td button:hover{text-decoration:underline}
#method{scroll-margin-top:12px;margin:16px auto 25px}#method p{margin-top:6px;color:var(--sub);font-size:13px}
#library{scroll-margin-top:12px}#empty{text-align:center;padding:25px}.metrics td small{display:block;font-size:12px}
@media(max-width:1050px){.stat{padding:0 12px}.stat strong{font-size:21px}.stat strong span{font-size:12px}.work{grid-template-columns:minmax(0,1.3fr) minmax(384px,1fr)}}
@media(max-width:880px){.work{grid-template-columns:1fr}.kpis{grid-template-columns:repeat(2,1fr);row-gap:15px}.stat:nth-child(3){border:0}.stat strong span{display:block;margin:0}
#list{height:350px;flex:none}h1{font-size:18px}h2{font-size:16px}nav a{font-size:13px;padding:4px 6px}.pad{padding:12px}#choose{width:100%}.results{gap:6px}.result{padding:8px}}
@media(max-width:480px){.results{grid-template-columns:1fr}.stat>small{font-size:12px}.stat{padding:0 9px}.pair button{padding:7px}}
</style></head><body>
<header><div class="wrap split"><div class="row">
<svg viewBox="0 0 48 48" width="42" height="42" fill="none" stroke="#8ce7d1" stroke-linejoin="round" stroke-linecap="round" stroke-width="2.7" aria-hidden="true">
<path d="M3 39h14M9 39l-3-17 10-11 5 5M45 39H31m8 0 3-17-10-11-5 5"/><circle cx="6" cy="22" r="3" fill="#143748"/><circle cx="42" cy="22" r="3" fill="#143748"/><path d="M18 23l6-4 6 4v7l-6 4-6-4zM18 23l6 4 6-4m-6 4v7" stroke="white" stroke-width="2"/></svg>
<div><h1>双臂递送 · DeepSeek 与规则专家</h1><small>RUA &nbsp; / &nbsp; MuJoCo &nbsp; · &nbsp; AUBO i10H × i5H &nbsp; · &nbsp; 麦克风</small></div></div>
<nav><a href="#viewer">动作对照</a><a href="#library">全部回合</a><a href="#method">分批统计</a></nav></div></header>
<main class="wrap">
<div class="card kpis" id="kpis"></div>
<section class="work" id="viewer">
 <div class="card">
  <div class="pad split"><div><div class="row"><h2 id="title"></h2><span class="tag info" id="phase"></span></div><div id="meta" class="muted"></div></div><select id="choose" aria-label="切换回合"></select></div>
  <div class="screen"><video id="player" playsinline muted controls preload="auto" aria-label="模型动作的物理回放"></video>
   <div id="novid" hidden><h3 id="missing">此回合仅有动作记录</h3><p>点击双方的动作，查看对应回执、物理证据和模型的公开输入输出。</p></div></div>
  <div class="pad"><p id="task"></p><div class="results" id="results"></div>
   <div id="shortcuts" class="row"></div>
   <div class="row mt"><b>同路线切换</b><div class="row" id="siblings"></div></div>
  </div>
 </div>
 <div class="card track">
  <div class="pad"><div class="split"><h2>逐步动作对照</h2><small id="pairCount"></small></div>
   <p class="muted">按技能顺序对齐，序号为各自的动作顺序。点击左列可定位视频，右列只查看规则记录。</p></div>
  <div class="cap"><span>DeepSeek</span><span>V2 规则专家</span></div>
  <div id="list"></div>
  <div class="detail"><div class="split"><b id="stepTitle"></b><small id="clock"></small></div><div id="tabs"></div><pre id="detail" tabindex="0"></pre></div>
 </div>
</section>
<section id="library" class="card mt">
 <div class="pad split"><div class="row"><h2>回合检索</h2><small id="count"></small></div><div class="row">
 <select id="group" aria-label="批次"><option value="">全部批次</option><option value="deepseek">初测</option><option value="probe">追加探针</option></select>
 <select id="route" aria-label="路线"><option value="">全部路线</option></select>
 <select id="filter" aria-label="条件"><option value="">全部条件</option><option value="fault">出现故障</option><option value="undelivered">模型未交付</option><option value="diff">交付结果不同</option><option value="rejected">模型动作被拒绝</option><option value="unknown">原框架终止</option><option value="stall">输送卡滞</option><option value="movie">有视频</option></select>
 <button id="reset">重置</button></div></div>
 <div class="scroll" id="caseRows"><table><thead><tr><th>批次</th><th>路线</th><th>条件</th><th>DeepSeek</th><th>V2 规则专家</th><th>模型调用</th><th>动作被拒</th><th>查看</th></tr></thead><tbody id="cases"></tbody></table></div>
 <div id="empty" hidden>没有匹配的回合，请调整筛选。</div>
</section>
<section class="card" id="method"><div class="pad split"><h2>分批统计</h2><a href="#viewer">返回动作对照 ↑</a></div>
<div class="scroll"><table class="metrics"><thead><tr><th>批次</th><th>决策方</th><th>已交付 / 全部</th><th>已交付 / 实际故障回合</th><th>卡滞按停 / 卡滞</th><th>原框架终止</th><th>被拒动作</th><th>模型调用</th></tr></thead><tbody id="stats"></tbody></table></div>
<div class="pad">
<p>交付以回合的 delivered 为准。实际故障回合指 faults 非空的回合，各方按自己的记录计数。多次触发或复合故障只计一回合。卡滞按停以有 jam 记录且 stopped_on_stall 为真计，按停本身不计交付。无分母时显示“—”。</p>
<p>unknown_outcome 表示原框架收到不确定回执后终止该回合。被拒动作按 refusals 计数，指执行层拒绝指令。模型调用数还包括结束请求和未进入执行层的模型输出。</p>
<p>追加探针 read_gap 在复合场景加入无效采样，单独统计。固定物品、种子与故障编排下的少量记录仅代表本次运行。右侧动作按技能对齐，空位表示没有配对步骤。视频按模型仿真时间定位，不含推理等待。</p>
<p>公开观测来自调用前的 view，回执与证据来自执行记录。动作 JSON 只展示协议字段，结束时省略自由文本。规则专家仅展示已记录的步骤与物理数据。</p></div>
</section></main>
<script type="application/json" id="data">__DATA__</script>
<script>
'use strict';
const $=id=>document.getElementById(id),rows=JSON.parse($('data').textContent);
const routes={direct:'手递手',relay:'桌面中转',conveyor:'过窗输送'}, groups={deepseek:'初测',probe:'追加探针'};
const conditions={clean:'正常',miss:'接取抓空',occluded:'视觉遮挡',uncertain:'夹爪回执丢失',parking:'停车越界',start_miss:'启动按空',stop_miss:'停止按空',camera:'到位信号丢失',jam:'输送卡滞',compound:'复合故障',stall_pair:'启动按空与卡滞',read_gap:'无效采样'};
const skills={observe:'定位',pick:'抓取',verify_grasp:'核验夹持',retreat:'撤离',present:'递出',stage:'中转放置',release:'松手',deliver:'送至 B',switch_view:'切换视角',press:'按键',dock:'驶入',repark:'纠偏',check_dock:'核验停车',verify_delivery:'核验交付',check_load:'核验装载',load:'装载',panel:'读取面板',query_camera:'查询相机',watch:'等待到位'};
const who={i10h:'i10H',i5h:'i5H',agv:'小车',station:'系统'};
const name=r=>(routes[r.m.route]||r.m.route)+' · '+cond(r.m.condition);
const cond=k=>conditions[k]||k,time=t=>Number(t).toFixed(2)+' s';
function el(tag,text,cls){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n}
function button(text,fn,cls){const n=el('button',text,cls);n.onclick=fn;return n}
function option(id,text,value){const n=el('option',text);n.value=value;$(id).append(n)}
const first=rows.filter(r=>r.group==='deepseek'),probe=rows.filter(r=>r.group==='probe');
function tally(list,side){
 const all=list.map(r=>r[side]),count=(arr,f)=>arr.filter(f).length,ok=x=>x.delivered;
 const bad=all.filter(x=>x.faults.length),jam=all.filter(x=>x.faults.includes('jam'));
 return {all:[count(all,ok),all.length],fault:[count(bad,ok),bad.length],stall:[count(jam,x=>x.stopped_on_stall),jam.length],
 unknown:count(all,x=>x.loop_failure==='unknown_outcome'),denied:all.reduce((n,x)=>n+x.refusals,0),calls:all.reduce((n,x)=>n+x.model_calls,0)};
}
const frac=a=>a[1]?a.join(' / '):'—',pct=a=>a[1]?(a[0]*100/a[1]).toFixed(1)+'%':'—';
function totals(){
 const m=tally(first,'m'),b=tally(first,'b'),p=tally(probe,'m'),q=tally(probe,'b');
 for(const [label,metric,sub] of [['初测 · DeepSeek 交付',m.all,'规则专家 '+frac(b.all)],['初测 · 实际故障后交付',m.fault,'规则专家 '+frac(b.fault)],['初测 · 卡滞后按停',m.stall,'规则专家 '+frac(b.stall)],['追加探针 · DeepSeek 交付',p.all,'规则专家 '+frac(q.all)]]){
  const box=el('div',undefined,'stat'),n=el('strong',frac(metric));n.append(el('span',pct(metric)));
  box.append(el('small',label),n,el('small',sub));$('kpis').append(box);
 }
 for(const [key,list] of [['deepseek',first],['probe',probe]])for(const side of ['m','b']){
  if(!list.length)continue;
  const s=tally(list,side),tr=el('tr');
  tr.append(el('td',groups[key]),el('td',side==='m'?'DeepSeek':'V2 规则专家'));
  for(const v of [s.all,s.fault,s.stall]){const td=el('td',frac(v));if(v[1])td.append(el('small',pct(v)));tr.append(td)}
  tr.append(el('td',s.unknown+' 回合'),el('td',s.denied+' 次'),el('td',side==='m'?s.calls:'—'));$('stats').append(tr);
 }
}
function end(s){
 if(s.delivered)return '已交付';
 if(s.loop_failure==='unknown_outcome')return '原框架终止';
 if(s.stopped_on_stall)return '已按停，未交付';
 if(s.loop_failure==='interrupted')return '调用或校验中断';
 if(s.loop_failure==='budget_turns')return '用尽动作轮次';
 if(s.steps.at(-1)?.result.sample_valid===false)return '无效采样后终止';
 return '未交付';
}
function badge(s){return el('span',end(s),'tag '+(s.delivered?'good':s.stopped_on_stall?'warn':'bad'))}
function caseSummary(s,label){
 const box=el('div',undefined,'result'),top=el('div',undefined,'split');
 top.append(el('strong',label),badge(s));
 const faults=[...new Set(s.faults)].map(cond).join('、');
 const jam=s.faults.includes('jam')?(s.stopped_on_stall?' · 已按停':' · 未按停'):'';
 box.append(top,el('p',faults?'实际故障 · '+faults:'未记录故障'),el('small',s.steps.length+' 步 · '+time(s.sim_s)+' · 被拒 '+s.refusals+' 次'+jam));
 if(s.model_calls)box.append(el('small',s.model_calls+' 次调用 · 推理合计 '+time(s.elapsed_inference_s)));
 if(s.loop_failure)box.append(el('small',s.loop_failure));
 return box;
}
function feedback(step){
 const r=step.result;
 if(r.status==='rejected')return '被拒 · '+r.detail;
 if(r.status==='unknown')return '回执不确定';
 if(r.sample_valid===false)return '采样无效';
 if(r.held===false)return '未夹持';
 if(r.visible===false)return '未检测到物体';
 if(r.stalled)return '检测到卡滞';
 if(r.green&&r.stopped)return '绿灯亮，带速为零';
 if(r.signal===false)return '未收到到位信号';
 if(step.physical_effect_verified===false)return '效果未确认';
 if(r.held===true)return '已夹持';
 if(r.success===true)return '核验通过';
 return '';
}
let current,active,field='result',nodes=[];
function detail(side,i,pair,follow=true){
 const s=current[side],step=s.steps[i],call=s.calls[i];
 if(active){for(const n of nodes[active.pair])if(n)n.className=''}
 active={side,i,pair};
 const [left,right]=nodes[pair];if(left)left.className=side==='m'?'focus':'other';if(right)right.className=side==='b'?'focus':'other';
 const line=(left||right).parentElement,list=$('list');
 if(follow&&(line.offsetTop<list.scrollTop||line.offsetTop+line.offsetHeight>list.scrollTop+list.clientHeight))list.scrollTop=Math.max(0,line.offsetTop-list.clientHeight*.35);
 $('stepTitle').textContent=(side==='m'?'模型 ':'规则 ')+(i+1)+' · '+(step?.capability||'无物理步骤');
 $('clock').textContent=step?time(step.t0)+' – '+time(step.t1):'未执行';
 const tabs=[];
 if(step)tabs.push(['result','回执',step.result],['evidence','物理证据',{physical_effect_verified:step.physical_effect_verified,...step.evidence}],['step','完整步骤',step]);
 if(call)tabs.push(['view','公开观测',call.view],['action','动作 JSON',call.action]);
 if(!tabs.some(t=>t[0]===field))field=call?'action':'result';
 $('tabs').replaceChildren();
 for(const [k,label,value] of tabs){
  const b=button(label,()=>{field=k;detail(side,i,pair,false)});
  b.setAttribute('aria-pressed',String(field===k));$('tabs').append(b);
  if(field===k){$('detail').textContent=JSON.stringify(value,null,2);$('detail').scrollTop=0}
 }
}
function jump(side,i,pair){
 const v=$('player'),e=current[side].steps[i];
 if(!v.hidden){v.pause();if(side==='m'&&e)v.currentTime=e.t0+Math.min(.095,(e.t1-e.t0)*.95)}
 detail(side,i,pair);
}
function stepCell(side,i,j){
 if(i===null)return null;
 const s=current[side],step=s.steps[i],call=s.calls[i];
 const b=button(undefined,()=>jump(side,i,j)),num=el('b',String(i+1).padStart(2,'0'));
 if(!step){b.append(num,el('span',call.action.finish?'结束请求':'输出未执行'),el('small','仅模型返回'));return b}
 const [arm,skill]=step.capability.split('.'),msg=feedback(step);
 b.append(num,el('span',(who[arm]||arm)+' · '+(skills[skill]||skill)));
 const tone=step.result.status==='rejected'?'denied':step.physical_effect_verified===false||step.result.status==='unknown'||step.result.sample_valid===false?'flag':'';
 b.append(el('small',time(step.t0)+(msg?' · '+msg:''),tone));b.title=step.capability;
 return b;
}
function film(row){
 const old=$('player');old.pause();const v=old.cloneNode(false);v.removeAttribute('src');old.replaceWith(v);
 v.hidden=!row.movie;$('novid').hidden=!!row.movie;$('missing').textContent='此回合仅有动作记录';
 if(!row.movie)return;
 v.onerror=()=>{if(v!==$('player'))return;v.hidden=true;$('novid').hidden=false;$('missing').textContent='无法加载本地视频，请检查 MP4 文件和解码支持'};
 function sync(){
  if(v!==$('player'))return;
  let i=row.m.steps.length-1;
  while(i>0&&row.m.steps[i].t0>v.currentTime)i--;
  if(i>=0&&(active?.side!=='m'||active.i!==i))detail('m',i,row.pairs.findIndex(p=>p[0]===i));
 }
 v.ontimeupdate=()=>{if(!v.paused)sync()};
 v.onseeked=()=>{if(active?.side==='m'&&row.m.steps[active.i]?.t0!==row.m.steps[active.i]?.t1)sync()};
 v.src=row.movie;
}
function select(row,scroll=false){
 current=row;active=null;nodes=[];field='result';
 $('choose').value=row.key;$('title').textContent=name(row);$('phase').textContent=groups[row.group];
 $('meta').textContent=row.m.model+' · 种子 '+row.m.seed+(row.movie?' · 模型回放':' · 动作记录');
 $('task').textContent=row.m.calls[0]?.view.payload.task||'';
 $('results').replaceChildren(caseSummary(row.m,'DeepSeek'),caseSummary(row.b,'V2 规则专家'));
 $('pairCount').textContent=row.m.steps.length+' 步 / '+row.b.steps.length+' 步';
 $('list').replaceChildren();$('shortcuts').replaceChildren();$('siblings').replaceChildren();
 row.pairs.forEach(([i,k],j)=>{
  const line=el('div',undefined,'pair'),left=stepCell('m',i,j),right=stepCell('b',k,j);
  nodes.push([left,right]);line.append(left||el('div','—','gap'),right||el('div','—','gap'));$('list').append(line);
 });
 for(const [label,test] of [['首个异常',e=>e.physical_effect_verified===false||e.result.sample_valid===false||e.result.status==='unknown'||e.result.visible===false||e.result.held===false],['无效采样',e=>e.result.sample_valid===false],['动作被拒',e=>e.result.status==='rejected'],['卡滞',e=>e.result.stalled]]){
  const i=row.m.steps.findIndex(test);if(i>=0)$('shortcuts').append(button('定位'+label+' · '+(i+1),()=>jump('m',i,row.pairs.findIndex(p=>p[0]===i))));
 }
 const diff=row.pairs.findIndex(([i,k])=>i===null||(k===null&&i<row.m.steps.length)||row.m.steps[i]?.capability!==row.b.steps[k]?.capability);
 if(diff>=0&&row.pairs[diff][0]<row.m.steps.length){
  const [i,k]=row.pairs[diff];$('shortcuts').append(button('首个动作差异',()=>jump(i===null?'b':'m',i??k,diff)));
 }
 for(const r of rows.filter(r=>r.m.route===row.m.route)){
  const b=button(cond(r.m.condition)+(r.movie?' ▶':''),()=>select(r));b.setAttribute('aria-pressed',String(row===r));$('siblings').append(b)
 }
 $('list').scrollTop=0;film(row);
 const [i,k]=row.pairs[0];detail(i===null?'b':'m',i??k,0,false);
 for(const tr of $('cases').children)tr.className=tr.dataset.key===row.key?'selected':'';
 if(scroll)$('viewer').scrollIntoView({block:'start'});
}
function table(){
 const tests={fault:r=>r.m.faults.length,undelivered:r=>!r.m.delivered,diff:r=>r.m.delivered!==r.b.delivered,
 rejected:r=>r.m.refusals,unknown:r=>r.m.loop_failure==='unknown_outcome',stall:r=>r.m.faults.includes('jam'),movie:r=>r.movie};
 const found=rows.filter(r=>(!$('group').value||$('group').value===r.group)&&(!$('route').value||$('route').value===r.m.route)&&(!$('filter').value||tests[$('filter').value](r)));
 $('count').textContent=found.length+' / '+rows.length+' 对 · '+rows.filter(r=>r.movie).length+' 段视频';$('empty').hidden=!!found.length;
 $('cases').replaceChildren();$('caseRows').scrollTop=0;
 for(const r of found){
  const tr=el('tr');tr.dataset.key=r.key;if(r===current)tr.className='selected';tr.onclick=()=>select(r,true);
  tr.append(el('td',groups[r.group]),el('td',routes[r.m.route]),el('td',cond(r.m.condition)));
  for(const s of [r.m,r.b]){const cell=el('td');cell.append(badge(s));tr.append(cell)}
  const link=el('td');link.append(el('button',r.movie?'▶ 视频与对照':'动作对照'));
  tr.append(el('td',r.m.model_calls),el('td',r.m.refusals),link);$('cases').append(tr);
 }
}
for(const r of rows)option('choose',(r.movie?'▶ ':'')+groups[r.group]+' / '+name(r),r.key);
for(const [k,label] of Object.entries(routes))option('route',label,k);
$('choose').onchange=()=>select(rows.find(r=>r.key===$('choose').value));
for(const id of ['group','route','filter'])$(id).onchange=table;
$('reset').onclick=()=>{for(const id of ['group','route','filter'])$(id).value='';table()};
totals();table();select(rows.find(r=>r.key==='direct__compound')||rows[0]);
</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    build(parser.parse_args().root)
