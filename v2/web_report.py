"""Generate a portable, offline RUA episode viewer. Usage: python web_report.py run"""
import argparse
import json
from pathlib import Path
from urllib.parse import quote


def collect(run):
    """Resolve local files before publishing. No HTTP server is needed at playback."""
    episodes = []
    for folder in ("base", "line"):
        source = run / folder / "results.json"
        if not source.exists():
            continue
        for result in json.loads(source.read_text(encoding="utf-8-sig")):
            log = (source.parent / result["log"]).resolve()
            result["log"] = quote(log.relative_to(run).as_posix())
            result["trace"] = [
                json.loads(line) for line in log.read_text(encoding="utf-8-sig").splitlines()
                if line.strip()
            ]
            if not result["trace"] or len(result["trace"]) != result["steps"]:
                raise ValueError(f"决策步数与日志不符 {log}")
            movie = (run / "videos" / (result["id"] + ".mp4")).resolve()
            result["movie"] = quote(movie.relative_to(run).as_posix()) if movie.is_file() else ""
            episodes.append(result)
    if not episodes:
        raise ValueError(f"未找到回合数据 {run}/base 或 {run}/line")
    return episodes


def build(run):
    run = Path(run).resolve()
    episodes = collect(run)
    # The JSON is inert script text. Escape '<' even in object names and diagnostics.
    payload = json.dumps(episodes, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    page = HTML.replace("__EPISODES__", payload.replace("<", r"\u003c"))
    dest = run / "index.html"
    dest.write_text(page, encoding="utf-8")
    print(f"{dest}  ·  {len(episodes)} 回合  ·  {sum(bool(r['movie']) for r in episodes)} 段视频")
    return dest


HTML = r"""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>双臂递送实验 · RUA 决策与恢复</title>
<style>
:root{--ink:#132e3d;--mid:#4e6675;--paper:#edf2f4;--line:#dbe4e8;--green:#006959;--mint:#e1f5ef;
 --navy:#123547;--gold:#925409;--sand:#fff2d9;--red:#a33731;--rose:#fce8e5;--blue:#295c94;--sky:#e7f1fc}
*{box-sizing:border-box}html{scroll-padding-top:14px}
body{margin:0;color:var(--ink);background:var(--paper);font:14px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
h1,h2,h3,p{margin:0}h1{font-size:21px}h2{font-size:18px}h3{font-size:15px}
a,button,select{font:inherit;color:inherit}a{text-decoration:none;color:var(--green);font-weight:600}
button,select{cursor:pointer;border:1px solid var(--line);background:#fff;border-radius:7px;padding:6px 10px}
button:hover,select:hover{border-color:var(--green);background:#f0faf7}
button:focus-visible,select:focus-visible,a:focus-visible{outline:3px solid #d79434;outline-offset:1px}
button:disabled{cursor:default;opacity:.45}button[aria-pressed=true]{background:var(--green);border-color:var(--green);color:white}
[hidden]{display:none!important}.wrap{width:min(1440px,95%);margin:auto}
.flex,.split{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.split{justify-content:space-between}
.muted,small{color:var(--mid);font-size:13px}.em{font-weight:650}.sub{font-size:12px;color:var(--mid)}
header{background:var(--navy);color:white}header .wrap{padding:15px 0}
header .subtitle{font-size:12px;color:#bfdbde;letter-spacing:.4px}
nav a{color:#ddf2f2;font-weight:500;padding:7px 12px}nav a:hover{color:#96f1d4}
.logo{width:44px;height:44px;flex:none}
.panel{background:white;border-radius:13px;border:1px solid var(--line);overflow:hidden;min-width:0}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);margin:16px 0;padding:14px 0}
.kpi{padding:0 22px;border-left:1px solid var(--line);display:grid;gap:1px}.kpi:first-child{border:0}
.kpi strong{font-size:25px;line-height:1.28;font-weight:650;letter-spacing:-.4px}
.kpi strong small{font-size:14px;margin-left:9px;letter-spacing:0;font-weight:400}
.kpi:nth-child(3) strong{color:var(--green)}
.workspace{display:grid;grid-template-columns:minmax(0,1.68fr) minmax(378px,1fr);gap:14px;align-items:stretch}
.head{padding:15px 18px}.hero .head select{max-width:100%;width:285px;font-size:13px}
.tag{display:inline-block;border-radius:5px;padding:3px 7px;font-size:12px;font-weight:600;white-space:nowrap}
.ok{color:var(--green);background:var(--mint)}.neutral{color:var(--blue);background:var(--sky)}
.warn{color:var(--gold);background:var(--sand)}.bad{color:var(--red);background:var(--rose)}
.stage{background:#112b39;color:#fff}video{display:block;width:100%;aspect-ratio:1504 / 856;object-fit:contain;background:#0c1b2b}
@supports(width:1cqw){.stage{container-type:inline-size}video:not(:fullscreen){height:calc(56.915cqw + 50px);object-position:center top}}
#noMovie{display:flex;flex-direction:column;align-items:center;justify-content:center;padding:32px;gap:14px;min-height:270px;text-align:center}
#noMovie p{max-width:36em;color:#d6e4ec}
.case{padding:14px 18px 17px}.case p{margin:5px 0;overflow-wrap:anywhere}
.case .hint{font-size:13px;color:var(--mid);margin:10px 0 7px}
.case .group{border-top:1px solid var(--line);padding-top:10px;margin-top:12px}
#variants{display:flex;gap:6px;flex-wrap:wrap}
#variants button{font-size:13px;display:grid;text-align:left;gap:2px}#variants button span{font-size:12px;opacity:.87}
#symptoms{display:grid;gap:4px}#symptoms button{background:var(--sand);text-align:left;border-color:#f4dba8;color:#81480b}
#symptoms button:hover{border-color:#b78025}#symptoms button b{margin-right:9px}
.rail{display:flex;flex-direction:column}
.rail .head{border-bottom:1px solid var(--line)}#steps{position:relative;flex:1 1 0;min-height:328px;overflow-y:auto;overscroll-behavior:contain}
.step{width:100%;display:grid;grid-template-columns:26px minmax(0,1fr);gap:10px;padding:11px 16px;border:0;border-radius:0;
 border-bottom:1px solid #edf1f3;text-align:left;position:relative}
.step:focus-visible{outline-offset:-3px}.step .num{display:grid;place-items:center;font:600 12px/1 "Segoe UI",sans-serif;color:#4d6676;
 width:26px;height:26px;border:1px solid var(--line);border-radius:50%;background:#f6fafb}
.step .why{display:block;color:var(--mid);font-size:13px;margin-top:3px;overflow-wrap:anywhere}
.step .split{gap:5px}.step b{font-weight:600}.step .arm{margin-left:7px;color:var(--mid);font-size:12px}
.step .when{color:var(--mid);font-size:12px}.step.issue .num{background:#ffd78c;color:#673500;border-color:#f4c976}
.step .tag,.case .tag{white-space:normal;overflow-wrap:anywhere}
.step[aria-current=step]{background:#eaf7f4;box-shadow:inset 4px 0 var(--green)}
.step[aria-current=step] .num{background:var(--green);color:white;border-color:var(--green)}
.inspect{border-top:1px solid var(--line);padding:12px 15px 15px;background:#fbfcfd}
#signals{margin:5px 0 0;color:#426174;font-size:12px;overflow-wrap:anywhere}
.tabs{display:flex;gap:3px;flex-wrap:wrap;margin:9px 0}.tabs button{font-size:12px;padding:4px 8px}
pre{color:#e2f3f2;background:#153448;padding:12px 14px;margin:0;border-radius:8px;font:12px/1.55 Consolas,"Microsoft YaHei",monospace;
 min-height:130px;height:184px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;tab-size:2}
#inspectName{overflow-wrap:anywhere;font-size:13px}.section{margin:18px 0 0}
.filters{display:flex;align-items:end;gap:10px;flex-wrap:wrap;padding:0 18px 14px}.filters label{display:grid;font-size:13px;color:var(--mid);gap:4px;flex:1;min-width:108px}
.filters select{width:100%;min-width:0;padding:7px 6px;color:var(--ink)}.filters label.tick{display:flex;align-items:center;flex:none;padding:7px 2px}
input{accent-color:var(--green)}.scroll{overflow:auto}#episodes{max-height:380px}
table{width:100%;border-collapse:separate;border-spacing:0;white-space:nowrap;text-align:left;font-size:13px}
th,td{padding:9px 15px;border-bottom:1px solid #e6ecee}
th{background:#f3f7f8;color:#425f71;font-weight:600;position:sticky;top:0;z-index:1}
tbody tr:last-child td{border-bottom:0}td button.link{border:none;background:none;color:var(--green);font-weight:600;padding:2px}
td button.link:hover{text-decoration:underline}#records tr{cursor:pointer}#records tr:hover{background:#f1faf8}
#records tr.selected{background:#e5f5f0}.numbers td:not(:first-child),.numbers th:not(:first-child){text-align:right}
.numbers td small{display:block;font-size:12px}#empty{text-align:center;padding:30px}
.statgrid{display:grid;grid-template-columns:1fr 1fr;gap:14px;align-items:start}
.definition{margin:8px 0 14px;color:var(--mid);font-size:13px}
.breakdown h3{padding:13px 17px}.breakdown td{padding-block:8px}
#failures{padding:15px 17px;margin-top:14px}#reasons button{font-size:13px;display:flex;justify-content:space-between;text-align:left;width:100%;gap:8px;margin-top:8px}
footer{padding:24px 0 28px;font-size:12px;color:var(--mid)}
@media(max-width:1100px){.workspace{grid-template-columns:minmax(0,1.38fr) minmax(350px,1fr)}
 .kpi{padding:0 13px}.statgrid{grid-template-columns:1fr}.step{padding:10px}.kpi strong{font-size:22px}}
@media(max-width:850px){.workspace{grid-template-columns:1fr}.kpis{grid-template-columns:repeat(2,1fr);gap:14px 0}.kpi:nth-child(3){border:0}
 #steps{height:345px;flex:none;min-height:0}.wrap{width:94%}header .wrap{gap:5px}nav a{font-size:13px;padding:3px 6px}
 h1{font-size:18px}h2{font-size:16px}.kpi strong{font-size:21px}.kpi strong small{display:block;margin:2px 0 0;font-size:12px}
 .head,.case{padding:13px}.logo{width:36px}.hero .head select{width:100%}th,td{padding:8px 10px}.filters{padding:0 12px 12px}.filters label{min-width:120px}}
@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto!important}}
</style>
</head>
<body>
<header><div class="wrap split">
 <div class="flex">
  <svg class="logo" viewBox="0 0 48 48" fill="none" stroke-linecap="round" stroke-linejoin="round" stroke-width="2.6" aria-hidden="true">
   <g stroke="#94ead0"><path d="M4 39h15M10 38l-4-16 9-11 5 4M44 39H29m9-1 4-16-9-11-5 4"/>
   <circle cx="6" cy="22" r="3.5" fill="#143748"/><circle cx="42" cy="22" r="3.5" fill="#143748"/></g>
   <path d="M18 23l6-4 6 4v7l-6 4-6-4zM18 23l6 4 6-4m-6 4v7" stroke="#fff" stroke-width="2"/>
  </svg>
  <div><h1>双臂递送实验</h1><div class="subtitle">RUA 脚本专家 &nbsp; / &nbsp; MuJoCo &nbsp; · &nbsp; AUBO i10H × i5H</div></div>
 </div>
 <nav><a href="#viewer">轨迹复盘</a><a href="#library">回合检索</a><a href="#summary">统计口径</a></nav>
</div></header>
<main class="wrap">
<div class="panel kpis" id="kpis"></div>
<div class="workspace" id="viewer">
 <section class="panel hero">
  <div class="head split">
   <div><div class="flex"><h2 id="caseTitle"></h2><span id="state"></span></div><div class="muted" id="meta"></div></div>
   <select id="videos" aria-label="切换到任意有回放的回合"></select>
  </div>
  <div class="stage">
   <video controls muted preload="auto" playsinline id="movie" aria-label="MuJoCo 仿真视频"></video>
   <div id="noMovie" hidden><h3 id="noTitle"></h3><p id="instruction"></p><p>可逐步查看完整决策与仿真证据。</p></div>
  </div>
  <div class="case">
   <div id="symptoms"></div>
   <p id="recovery"></p><p id="conclusion"></p><p class="bad" id="errors" hidden></p>
   <div class="muted" id="pose"></div>
   <div class="group">
    <div class="split"><h3>故障对照</h3><small>固定物品、路线和种子，切换故障</small></div>
    <div class="hint" id="comparison"></div>
    <div id="variants"></div>
   </div>
  </div>
 </section>
 <section class="panel rail">
  <div class="head">
   <div class="split"><h2>专家决策轨迹</h2><a id="raw" download>下载 JSONL ↓</a></div>
   <p class="muted" id="stepHint"></p>
  </div>
  <div id="steps"></div>
  <div class="inspect">
   <div class="split"><b id="inspectName"></b><span class="sub" id="timing"></span></div>
   <div id="signals"></div>
   <div class="tabs" id="tabs" role="group" aria-label="步骤数据"></div>
   <pre id="json" tabindex="0"></pre>
  </div>
 </section>
</div>
<section id="library" class="section panel">
 <div class="head split"><div class="flex"><h2>回合检索</h2><small id="count"></small></div><button id="clear">清空筛选</button></div>
 <div class="filters">
  <label>物品<select id="object_id"></select></label><label>路线<select id="route"></select></label>
  <label>种子<select id="seed"></select></label><label>故障条件<select id="condition"></select></label>
  <label>回合状态<select id="outcome"><option value="">全部</option><option value="success">交付成功</option><option value="failure">未完成</option><option value="recovered">恢复成功</option><option value="triggered">症状已触发</option><option value="inactive">故障未触发</option><option value="unrecovered">触发后未恢复</option></select></label>
  <label class="tick"><input type="checkbox" id="onlyVideos">仅有视频</label>
 </div>
 <div class="scroll" id="episodes">
  <table><thead><tr><th>物品</th><th>路线</th><th>种子</th><th>条件</th><th>故障症状</th><th>结果</th><th>步数</th><th>仿真时长</th><th>查看</th></tr></thead>
  <tbody id="records"></tbody></table>
  <div id="empty" class="muted" hidden>没有符合条件的回合，请调整筛选或清空筛选。</div>
 </div>
</section>
<section id="summary" class="section">
 <div class="split"><h2>全量统计</h2><small>统计覆盖所有回合，不随筛选变化。点击分组名查看对应回合。</small></div>
 <p class="definition">成功率按最终核验通过数除以全部回合数计算。恢复率的分母是已观测到故障症状的回合数，分子是其中执行了对应恢复动作且最终通过核验的回合数。未触发指安排了故障但未观察到症状，未完成指最终未通过核验，两者可重叠。分母为零时显示“—”。故障由实验固定编排，这些比例仅描述本次仿真。</p>
 <div class="statgrid">
  <div><div class="panel breakdown" id="byRoute"></div><div class="panel" id="failures"><div class="split"><h3>未完成原因</h3><button class="sub" id="showFailures">查看未完成回合</button></div><div id="reasons"></div></div></div>
  <div class="panel breakdown" id="byCondition"></div>
 </div>
</section>
<footer class="split"><span>离线报告 · 每步的观测、动作、回执和判分证据均来自对应 JSONL。时间单位为仿真秒。</span><a href="#viewer">返回复盘 ↑</a></footer>
</main>
<script type="application/json" id="data">__EPISODES__</script>
<script>
'use strict';
const rows=JSON.parse(document.getElementById('data').textContent);
const routes={direct:'手递手',relay:'桌面中转',conveyor:'输送线'};
const conditions={clean:'正常',miss:'接取抓空',occluded:'视觉遮挡',uncertain:'夹爪回执丢失',parking:'停车越界',
 start_miss:'启动按空',stop_miss:'停止按空',camera:'到位信号丢失',jam:'输送卡滞'};
const skills={dock:'小车驶入',check_dock:'核验整车入框',repark:'重新泊车',observe:'定位物品',pick:'抓取',
 switch_view:'切换斜视相机',query_gripper:'查询夹爪状态',
 verify_grasp:'核验夹持',retreat:'张开撤离',present:'递出并保持夹持',stage:'桌面 A 中转',release:'松手撤离',
 load:'装入输送盒',check_load:'核验装载',press_start:'按启动按钮',check_run:'检查绿灯与带速',watch:'等待到位信号',
 query_camera:'主动查询全局相机',press_stop:'按停止按钮',check_stop:'核验黄灯与停车',reset_drive:'停带复位',
 deliver:'放置到桌面 B',verify_delivery:'核验交付',finish:'结束回合'};
const fields={object_id:Object.fromEntries(rows.map(r=>[r.object_id,r.label])),route:routes,seed:{},condition:conditions};
const $=id=>document.getElementById(id);
function el(tag,text,cls){
 const node=document.createElement(tag);
 if(text!==undefined)node.textContent=text;
 if(cls)node.className=cls;
 return node;
}
function btn(text,fn,cls){const b=el('button',text,cls);b.onclick=fn;return b}
function option(select,text,value){const o=el('option',text);o.value=String(value);select.append(o)}
const fmt=(key,value)=>fields[key][value]??String(value);
const secs=x=>Number(x).toFixed(2)+' s';
const rate=(num,den)=>den?(100*num/den).toFixed(1)+'%':'—';
const unique=key=>[...new Set(rows.map(r=>r[key]))];
function values(key){
 const known=Object.keys(fields[key]),order=x=>known.includes(x)?known.indexOf(x):known.length;
 return unique(key).sort((a,b)=>key==='seed'?a-b:order(a)-order(b));
}
const check={
 success:r=>r.success,failure:r=>!r.success,triggered:r=>r.triggered,recovered:r=>r.triggered&&r.recovered,
 inactive:r=>r.condition!=='clean'&&!r.triggered,unrecovered:r=>r.triggered&&!r.recovered
};
function stats(list){
 const s={total:list.length};
 for(const [k,p] of Object.entries(check))s[k]=list.filter(p).length;
 return s;
}
function outcome(r){
 return !r.success?['未完成','bad']:r.recovered?['恢复成功','ok']:['交付成功','neutral'];
}
function status(r){
 const [label,cls]=outcome(r);
 return el('span',label,'tag '+cls);
}
const movies=rows.filter(r=>r.movie);
function summary(){
 const s=stats(rows);
 function kpi(label,value,unit,info){
  const box=el('div',undefined,'kpi'),n=el('strong',value);
  n.append(el('small',unit));box.append(el('span',label,'muted'),n,el('span',info,'sub'));$('kpis').append(box);
 }
 kpi('仿真回合',s.total,movies.length+' 段视频',unique('object_id').length+' 种物品 · '+unique('route').length+' 条路线 · '+unique('seed').length+' 个种子');
 kpi('交付成功率',rate(s.success,s.total),s.success+' / '+s.total,'最终核验通过 / 全部回合');
 kpi('故障恢复率',rate(s.recovered,s.triggered),s.recovered+' / '+s.triggered,'恢复成功 / 症状已触发');
 kpi('未完成',s.failure,'回合','故障未触发 '+s.inactive+' 回合 · 触发后未恢复 '+s.unrecovered+' 回合');
 for(const [key,id,title] of [['route','byRoute','按路线'],['condition','byCondition','按故障条件']]){
  const box=$(id),sc=el('div',undefined,'scroll'),table=el('table',undefined,'numbers'),head=el('thead'),tr=el('tr'),body=el('tbody');
  for(const label of [title.slice(1),'成功 / 全部','恢复 / 触发','未触发','未完成'])tr.append(el('th',label));
  head.append(tr);table.append(head,body);sc.append(table);box.append(el('h3',title),sc);
  for(const value of values(key)){
   const group=stats(rows.filter(r=>r[key]===value)),line=el('tr'),name=el('td');
   name.append(btn(fmt(key,value),()=>filterBy({[key]:value}),'link'));line.append(name);
   for(const [n,d] of [[group.success,group.total],[group.recovered,group.triggered]]){
    const cell=el('td',n+' / '+d);cell.append(el('small',rate(n,d)));line.append(cell);
   }
   line.append(el('td',group.inactive),el('td',group.failure));body.append(line);
  }
 }
 $('showFailures').hidden=!s.failure;
 $('showFailures').onclick=()=>filterBy({outcome:'failure'});
 const reasons=new Map();
 for(const r of rows.filter(check.failure)){
  const why=failureReason(r);reasons.set(why,(reasons.get(why)||0)+1);
 }
 if(!reasons.size)$('reasons').append(el('p','全部回合均通过最终核验。','muted'));
 for(const [why,n] of [...reasons].sort((a,b)=>b[1]-a[1])){
  const b=btn(why,()=>filterBy({outcome:'failure'},why));b.append(el('span',n+' 回合','tag bad'));$('reasons').append(b);
 }
}
function failureReason(r){return r.reason||r.errors?.[0]||'日志未记录原因'}
let selected=null,active=-1,tab='result',reasonFilter='',buttons=[];
const tabs={observation:'观测',action:'动作',result:'回执',evidence:'判分证据',all:'完整步骤'};
function showData(){
 const event=selected.trace[active];
 for(const b of $('tabs').children)b.setAttribute('aria-pressed',String(b.dataset.field===tab));
 $('json').textContent=JSON.stringify(tab==='all'?event:(event[tab]??null),null,2);
 $('json').scrollTop=0;
}
for(const [key,label] of Object.entries(tabs)){
 const b=btn(label,()=>{tab=key;showData()});b.dataset.field=key;$('tabs').append(b);
}
function signals(e){
 const states=[],locations={air:'悬空',cart:'车筐',table_A:'桌面 A',table_B:'桌面 B',tray:'输送盒',floor:'地面'};
 if(e.surface)states.push('支撑面 '+(locations[e.surface]||e.surface));
 if(Array.isArray(e.two_fingers)){
  const arms=['i10H','i5H'].filter((_,j)=>e.two_fingers[j]);
  states.push('双指接触 '+(arms.join(' + ')||'无'));
 }
 if(e.lights)states.push(({green:'绿灯',yellow:'黄灯'})[e.lights]||e.lights);
 if(Array.isArray(e.button_toggles))states.push('左右触发 '+e.button_toggles.join(' / '));
 return states.length?'步末 · '+states.join(' · '):'';
}
function focusStep(i,follow=true){
 if(i===active)return;
 if(active>=0)buttons[active].removeAttribute('aria-current');
 active=i;
 const event=selected.trace[i],b=buttons[i],list=$('steps');
 b.setAttribute('aria-current','step');
 $('inspectName').textContent='第 '+event.step+' 步 · '+event.action.skill;
 $('timing').textContent=secs(event.t0)+' – '+secs(event.t1);
 $('signals').textContent=signals(event.evidence||{});
 if(follow&&(b.offsetTop<list.scrollTop||b.offsetTop+b.offsetHeight>list.scrollTop+list.clientHeight)){
  list.scrollTop=Math.max(0,b.offsetTop-list.clientHeight*.35);
 }
 showData();
}
function jump(i){
 const v=$('movie');
 if(selected.movie&&!v.hidden){
  v.pause();
  // Seek into the first full video frame of this step. The final decision has a 1 s hold.
  const e=selected.trace[i],duration=e.t1-e.t0;
  const inset=duration>0 ? Math.min(.095,duration*.96) : (i===selected.trace.length-1 ? .10 : 0);
  v.currentTime=e.t0+inset;
 }
 focusStep(i);
}
function trace(r){
 const list=$('steps');list.replaceChildren();buttons=[];active=-1;
 $('stepHint').textContent=r.movie?'点选步骤会暂停并定位视频，在下方切换证据。':'点选步骤，在下方查看观测、回执与判分证据。';
 $('raw').href=r.log;
 r.trace.forEach((e,i)=>{
  const a=e.action,b=btn(undefined,()=>jump(i),'step'+(e.symptom?' issue':''));
  const item=el('span'),line=el('span',undefined,'split'),name=el('span');
  name.append(el('b',skills[a.skill]||a.skill),el('span',a.arm==='system'?'系统':a.arm,'arm'));
  line.append(name,el('span',secs(e.t0),'when'));
  item.append(line,el('span',a.reason||'','why'));
  if(e.symptom)item.append(el('span',e.symptom,'tag warn'));
  if(e.result?.status==='failed')item.append(el('span','执行失败','tag bad'));
  b.append(el('span',String(e.step).padStart(2,'0'),'num'),item);buttons.push(b);list.append(b);
 });
 list.scrollTop=0;focusStep(0,false);
}
function media(r){
 const old=$('movie');old.pause();
 const v=old.cloneNode(false);v.removeAttribute('src');old.replaceWith(v);
 $('instruction').textContent=r.trace[0].observation?.instruction||'';
 function fallback(why){v.hidden=true;$('noMovie').hidden=false;$('noTitle').textContent=why}
 if(!r.movie){fallback('此回合仅保存了轨迹');return}
 v.hidden=false;$('noMovie').hidden=true;
 v.onerror=()=>{if($('movie')===v)fallback('视频无法加载，请检查本地 MP4 文件和浏览器解码支持。')};
 function sync(){
  if($('movie')!==v)return;
  let i=r.trace.length-1;
  while(i>0&&r.trace[i].t0>v.currentTime)i--;
  focusStep(i);
 }
 v.ontimeupdate=()=>{if(!v.paused)sync()};
 v.onseeked=sync;
 v.onended=()=>{if($('movie')===v)focusStep(r.trace.length-1)};
 v.src=r.movie;
}
const sameCase=(r,t)=>r.object_id===t.object_id&&r.route===t.route&&r.seed===t.seed;
function compare(r){
 const all=rows.filter(t=>sameCase(r,t)),clean=all.find(t=>t.condition==='clean');
 const order=values('condition');all.sort((a,b)=>order.indexOf(a.condition)-order.indexOf(b.condition));
 $('variants').replaceChildren();
 for(const t of all){
  const b=btn(fmt('condition',t.condition),()=>select(t));
  b.append(el('span',outcome(t)[0]+' · '+t.steps+' 步'+(t.movie?' ▶':'')));
  b.setAttribute('aria-pressed',String(r===t));$('variants').append(b);
 }
 const signed=x=>(x>0?'+':'')+x;
 $('comparison').textContent=!clean?'本组没有正常回合作为对照。':clean===r?'当前为正常回合。带 ▶ 的回合可播放视频。':
  '相比正常回合，步数 '+signed(r.steps-clean.steps)+'，仿真用时 '+signed(Number((r.sim_s-clean.sim_s).toFixed(2)))+' s。';
}
function select(r,scroll=false){
 selected=r;
 $('caseTitle').textContent=r.label+' · '+fmt('route',r.route);
 $('state').replaceChildren(status(r));
 $('meta').textContent=[fmt('condition',r.condition),'种子 '+r.seed,r.steps+' 步',secs(r.sim_s)].join('   /   ');
 $('videos').value=r.movie?r.id:'';
 $('symptoms').replaceChildren();
 r.trace.forEach((e,i)=>{
  if(!e.symptom)return;
  const b=btn(undefined,()=>jump(i));
  b.append(el('b','定位第 '+e.step+' 步  ↗'),el('span',e.symptom));$('symptoms').append(b);
 });
 const recovery=$('recovery');recovery.replaceChildren();recovery.hidden=r.condition==='clean'&&!r.triggered;
 if(r.triggered){
  recovery.append(el('b',r.recovered?'已恢复  ':'未恢复  ',r.recovered?'tag ok':'tag bad'),el('span',' '+(r.recovery||'未记录恢复动作。')));
 }else if(!recovery.hidden)recovery.append(el('span','已安排故障，本回合未观测到对应症状。','tag warn'));
 $('conclusion').textContent=r.reason||'';
 $('errors').hidden=!r.errors?.length;
 $('errors').textContent=(r.errors||[]).join(' / ');
 const pose=r.initial_pose,xyz=r.final_xyz_m;
 const coords=v=>v.map(x=>Number(x).toFixed(3)).join(', ');
 $('pose').textContent=[pose?'初始 XY ('+coords(pose.slice(0,2))+') m · 偏航 '+Number(pose[2]).toFixed(1)+'°':'',
  xyz?'最终 XYZ ('+coords(xyz)+') m':''].filter(Boolean).join('  /  ');
 trace(r);media(r);compare(r);
 for(const tr of $('records').children)tr.classList.toggle('selected',tr.dataset.id===r.id);
 if(scroll)$('viewer').scrollIntoView({block:'start'});
}
function renderTable(){
 const state=$('outcome').value;
 const found=rows.filter(r=>Object.keys(fields).every(key=>!$(key).value||String(r[key])===$(key).value)
  &&(!state||check[state](r))&&(!$('onlyVideos').checked||r.movie)&&(!reasonFilter||failureReason(r)===reasonFilter));
 $('count').textContent=found.length+' / '+rows.length+' 回合'+(reasonFilter?' · '+reasonFilter:'');
 $('empty').hidden=!!found.length;
 const body=$('records');body.replaceChildren();$('episodes').scrollTop=0;
 for(const r of found){
  const tr=el('tr');tr.dataset.id=r.id;tr.classList.toggle('selected',selected===r);
  tr.onclick=()=>select(r,true);
  for(const value of [r.label,fmt('route',r.route),r.seed,fmt('condition',r.condition)])tr.append(el('td',value));
  const triggered=el('td'),result=el('td'),open=el('td');
  triggered.append(r.triggered?el('span','已触发','tag warn'):el('span',r.condition==='clean'?'—':'未触发','muted'));
  result.append(status(r));
  open.append(el('button',r.movie?'▶ 视频与轨迹':'逐步轨迹','link'));
  tr.append(triggered,result,el('td',r.steps),el('td',secs(r.sim_s)),open);
  body.append(tr);
 }
}
function filterBy(selection={},reason='',scroll=true){
 for(const key of [...Object.keys(fields),'outcome'])$(key).value=String(selection[key]??'');
 $('onlyVideos').checked=false;reasonFilter=reason;renderTable();
 if(scroll)$('library').scrollIntoView({block:'start'});
}
for(const key of Object.keys(fields)){
 option($(key),'全部','');
 for(const v of values(key))option($(key),fmt(key,v),v);
}
for(const key of [...Object.keys(fields),'outcome','onlyVideos'])$(key).onchange=()=>{reasonFilter='';renderTable()};
$('clear').onclick=()=>filterBy({},'',false);
option($('videos'),'全部视频 · '+movies.length+' 段','');
for(const r of movies)option($('videos'),'▶ '+[r.label,fmt('route',r.route),fmt('condition',r.condition),'种子 '+r.seed].join(' / '),r.id);
$('videos').disabled=!movies.length;
$('videos').onchange=()=>{
 const r=movies.find(t=>t.id===$('videos').value);
 if(r)select(r);else $('videos').value=selected.movie?selected.id:'';
};
function rank(r){
 return 32*Number(!!r.movie)+16*Number(r.recovered)+8*Number(r.route==='conveyor')+
  4*Number(r.object_id==='018_microphone'||r.label==='麦克风')+2*Number(r.condition==='start_miss')+Number(r.seed===0);
}
summary();renderTable();select(rows.reduce((best,r)=>rank(r)>rank(best)?r:best));
</script>
</body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成 RUA 本地离线交互报告")
    parser.add_argument("run", type=Path)
    build(parser.parse_args().run)
