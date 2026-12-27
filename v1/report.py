"""python report.py <run目录>  从实际 results.json 和每回合 JSONL 生成离线报告。

index.html 内嵌决策记录，无需服务端。已生成的录像和日志从仿真零秒起按 1 倍速对齐。
"""
import argparse
import json
from pathlib import Path


def load_episodes(root, controls=False):
    """只读本次运行目录内的本地文件。不将缺失的记录视为成功。"""
    root = Path(root).resolve()
    rows = json.loads((root / "results.json").read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("results.json 应包含至少一个回合")
    seen = set()
    for row in rows:
        key = (row["object_id"], row["route"], row["condition"])
        if key in seen:
            raise ValueError(f"重复回合，无法唯一定位矩阵单元格 {key}")
        if key[1] not in ("direct", "relay") or key[2] not in (("persistent",) if controls else ("clean", "fault")):
            raise ValueError(f"无法识别的路线或实验条件 {key}")
        seen.add(key)
        path = (root / row["log"].replace(chr(92), "/")).resolve()
        row["log"] = path.relative_to(root).as_posix()
        stem=row['route'] if key[0]=='018_microphone' and key[2]=='fault' else row['id']
        movie=(root/'videos'/(stem+'.mp4')).resolve()
        prefix='controls/' if controls else ''
        row["movie"]=prefix+movie.relative_to(root).as_posix() if movie.is_file() else None
        row["log"]=prefix+row["log"]
        row["events"] = []
        if path.is_file():
            for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path.name} 第 {i} 行 JSON 无效") from exc
                if not isinstance(event, dict):
                    raise ValueError(f"{path.name} 第 {i} 行应为对象")
                if isinstance(event.get("action"), dict):
                    row["events"].append(event)
    if not controls and (root/'controls/results.json').is_file():
        rows.extend(load_episodes(root/'controls',True))
    return rows


def render(rows):
    data = json.dumps(rows, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    # 日志中的任意文本均不可结束数据块或进入可执行脚本。
    data = data.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    return PAGE.replace("__EPISODES__", data)


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>双臂递送实验 · RUA 专家轨迹</title>
<style>
:root{
  color-scheme:light;--paper:#f3f6f7;--ink:#162f40;--muted:#536b78;--line:#dce5e8;
  --green:#036956;--greenBg:#e1f3ea;--blue:#31559a;--blueBg:#eaf0fc;
  --red:#a13834;--redBg:#fcebe7;--amber:#805100;--amberBg:#fff2d3;
  --mono:ui-monospace,Consolas,"SFMono-Regular","Microsoft YaHei",monospace;
}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:14px/1.55 "Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(25px,3vw,34px);line-height:1.18;letter-spacing:-.04em}
h2{font-size:19px;letter-spacing:-.02em}
h3{font-size:15px}
button,a{font:inherit;color:inherit;cursor:pointer}
button{background:none;border:0;padding:0}
button:focus-visible,a:focus-visible,summary:focus-visible{outline:3px solid #1486d1;outline-offset:2px}
button:disabled{opacity:.38;cursor:default}
a{color:var(--blue);text-decoration:none}
a:hover{text-decoration:underline}
[hidden]{display:none!important}
main{max-width:1430px;margin:auto;padding:29px clamp(14px,3vw,48px) 42px}
.line{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.row{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.mono{font-family:var(--mono);font-size:12px}
.brand{letter-spacing:.1em;color:var(--green);font:600 12px/1.5 var(--mono);text-transform:uppercase}
.brand svg{width:35px;height:20px}
.intro{margin:12px 0 22px}
.sub{font-size:13px;color:var(--muted)}
.intro .sub{margin-top:8px;font-size:14px}
.metricbar{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:1px;background:var(--line);border:1px solid var(--line);border-radius:14px;overflow:hidden;margin-bottom:19px}
.metric{padding:14px clamp(10px,1.7vw,24px);background:white}
.metric:first-child{background:#173745;color:white}
.metric:first-child .sub{color:#c7dee4}
.num{font:600 27px/1.3 var(--mono);letter-spacing:-.04em}
.num small{font:400 16px/1.3 var(--mono);opacity:.78}
.layout{display:grid;grid-template-columns:minmax(384px,34%) minmax(0,1fr);gap:19px;align-items:start}
.card{background:white;border:1px solid var(--line);border-radius:14px;min-width:0}
.left{padding:17px 14px;align-self:start}
.left h2{padding-left:3px}
.left .sub{font-size:12px}
table{width:100%;border-collapse:separate;border-spacing:5px 5px;margin:9px -5px 8px;width:calc(100% + 10px);table-layout:fixed}
th{font-weight:600;line-height:1.4}
thead th{font-size:13px}
thead th[colspan]{background:#eef2f4;border-radius:6px;padding:6px 0}
thead tr:nth-child(2) th{color:var(--muted);font-weight:400;font-size:12px;padding:2px 0}
td,th{padding:0;overflow-wrap:anywhere}
th[scope=row],.objectHead{text-align:left;padding-left:4px}
.objectHead{width:29%}
th[scope=row]{font-size:13px;font-weight:500}
tr.active th[scope=row]{font-weight:700;color:#123d56}
.cell{width:100%;min-height:35px;border-radius:6px;display:flex;align-items:center;justify-content:center;gap:4px;color:var(--muted);background:var(--paper);font:600 13px var(--mono)}
.cell:hover{filter:brightness(.955)}
.cell[aria-pressed=true]{outline:2px solid #163d51;outline-offset:1px}
.mark{font:600 15px/1 "Segoe UI Symbol",system-ui,sans-serif}
.pass{color:var(--green);background:var(--greenBg)}
.recovered{color:var(--blue);background:var(--blueBg)}
.fail{color:var(--red);background:var(--redBg)}
.warn{color:var(--amber);background:var(--amberBg)}
.neutral{background:#eef2f4;color:var(--muted)}
.legend{font-size:12px;gap:7px 14px;margin:14px 0 11px}
.legend i{font-style:normal;border-radius:4px;display:inline-grid;place-items:center;width:20px;height:20px;margin-right:4px;font-weight:600}
.footnote{border-top:1px solid var(--line);padding:12px 2px 0;font-size:12px;color:var(--muted);line-height:1.8}
.link{color:var(--blue);font-size:13px;font-weight:500;padding:2px}
.link:hover{text-decoration:underline}
#detail{scroll-margin-top:12px;overflow:hidden}
.panel{padding:20px}
.badge{display:inline-flex;align-items:center;gap:5px;border-radius:6px;padding:3px 8px;line-height:1.55;font-size:12px;font-weight:600}
#name{font-size:22px;overflow-wrap:anywhere}
#selMeta{margin-top:4px;gap:5px 13px;font-size:13px;color:var(--muted)}
#code{word-break:break-word;font:12px var(--mono)}
#reason{padding:9px 12px;margin-top:12px;overflow-wrap:anywhere;border-radius:7px}
#film{margin:16px 0 0}
video{width:100%;max-height:390px;aspect-ratio:16/9;display:block;object-fit:contain;background:#101d26;border-radius:9px}
#filmErr{padding:8px 12px;border-radius:6px}
.videoBar{margin-top:7px;min-height:28px}
.videoBar b{font-weight:600;font-size:13px}
.traceHead{padding:15px 20px;border-block:1px solid var(--line);background:#f8fafb}
.traceHead .sub{font-size:12px}
.ctl{display:inline-flex;gap:7px;align-items:center;padding:6px 10px;border-radius:7px;font-size:12px;font-weight:600;border:1px solid #ccdadd;background:white}
.ctl:hover:not(:disabled){background:#edf4f5;text-decoration:none}
.ctl.jump{color:var(--amber);background:var(--amberBg);border-color:#ecd69d}
.blank{padding:24px;text-align:center;color:var(--muted)}
.event{border-bottom:1px solid #e8edef}
.event:last-child{border:0}
.eventBtn{display:grid;grid-template-columns:27px 58px minmax(0,1fr) max-content 16px;align-items:center;gap:10px;text-align:left;width:100%;padding:12px 18px;min-height:65px;line-height:1.5}
.eventBtn:focus-visible{outline-offset:-3px}
.eventBtn:hover{background:#f4f8fa}
.event.current .eventBtn{background:#eef6f7;box-shadow:inset 3px 0 var(--green)}
.event.problem .eventBtn{background:#fffbef;box-shadow:inset 3px 0 #c38007}
.event.problem.current .eventBtn{background:#fff2ce}
.order{font:12px var(--mono);color:var(--muted)}
.arm{justify-self:start;white-space:nowrap;border-radius:5px;text-align:center;padding:4px 6px;font:600 12px var(--mono)}
.arm.giver{color:#12655d;background:#def2ed}
.arm.receiver{color:#365394;background:#e7edfc}
.title{display:flex;align-items:baseline;gap:3px 9px;flex-wrap:wrap;font-weight:600}
.title .mono{font-weight:400;color:var(--muted);font-size:11.5px}
.why{display:block;color:var(--muted);margin-top:2px;font-size:13px;overflow-wrap:anywhere}
.right{display:flex;align-items:flex-end;flex-direction:column;gap:4px}
.range{color:var(--muted);font:11px var(--mono)}
.plus{color:var(--muted);text-align:right;font-size:16px}
.raw{padding:5px 18px 16px}
.tabs{display:flex;flex-wrap:wrap;gap:6px 10px}
.tabs button{font-size:12px;font-weight:600;padding:6px 8px;color:var(--muted);border-radius:6px}
.tabs button[aria-pressed=true]{background:var(--ink);color:white}
.raw pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:350px;overflow:auto;background:#f1f5f7;color:#204352;padding:13px;border-radius:7px;margin:8px 0 0;font:12px/1.65 var(--mono)}
footer{margin-top:16px;padding:0 2px;font-size:12px;color:var(--muted)}
.mobileJump{display:none}
@media(min-width:985px) and (min-height:860px){.left{position:sticky;top:12px}}
@media(max-width:984px){
 .layout{grid-template-columns:1fr}
 main{max-width:850px;padding-top:19px}
 .mobileJump{display:inline-block}
 .cell{min-height:40px}
}
@media(max-width:640px){
 .metricbar{grid-template-columns:repeat(2,minmax(0,1fr));margin-bottom:13px}
 .metric{padding:11px 14px}
 .num{font-size:24px}
 .intro{margin-bottom:16px}
 .brand{font-size:11px}
 .intro .sub{font-size:13px}
 .left,.panel,.traceHead{padding:14px 11px}
 .eventBtn{grid-template-columns:21px 48px minmax(0,1fr) 17px;gap:5px 7px;padding:12px 10px}
 .eventBtn .right{grid-row:2;grid-column:3 / 5;flex-flow:row wrap;align-items:center;gap:6px}
 .eventBtn .plus{grid-row:1;grid-column:4}
 .eventBtn .order,.eventBtn .arm{align-self:start;margin-top:3px}
 .eventBtn .arm{font-size:11px}
 .why{font-size:12px}
 .raw{padding:2px 10px 12px}
 .tabs{gap:2px}
 .tabs button{padding:8px 7px}
 .objectHead{width:26%}
 th[scope=row]{font-size:12px}
 .cell{font-size:12px;gap:2px}
 .cell .mark{font-size:12px}
 .layout{gap:14px}
 .mono{font-size:11px}
 #name{font-size:19px}
}
@media(max-width:380px){
 main{padding-inline:8px}
 .left{padding-inline:8px}
 .legend{gap:6px}
}
</style>
<main>
  <div class="brand row">
    <svg viewBox="0 0 40 22" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" aria-hidden="true">
      <path d="M2 17V6h11M38 5v11H27"/><rect x="16" y="3" width="8" height="16" rx="2" fill="currentColor" stroke="none"/>
    </svg>
    MuJoCo &nbsp;/&nbsp; RUA 脚本专家
  </div>
  <div class="intro">
    <h1>双臂递送实验</h1>
    <p class="sub">i10H 从小车料筐取物，空中交接或经桌面 A 中转，i5H 将物体送至桌面 B。</p>
  </div>
  <div class="metricbar" id="metrics"></div>
  <div class="layout">
    <aside id="matrixCard" class="card left">
      <div class="line">
        <h2>回合矩阵</h2>
        <span class="sub" id="counts"></span>
        <a class="mobileJump link" href="#detail">查看当前回合 ↓</a>
      </div>
      <table aria-label="按物体、递送方式与实验条件选择回合">
        <thead>
          <tr><th class="objectHead" rowspan="2" scope="col">物体</th>
            <th colspan="2" scope="colgroup">空中交接</th>
            <th colspan="2" scope="colgroup">桌面中转</th></tr>
          <tr><th scope="col">常规</th><th scope="col">故障</th><th scope="col">常规</th><th scope="col">故障</th></tr>
        </thead>
        <tbody id="matrix"></tbody>
      </table>
      <div class="legend row">
        <span><i class="pass">✓</i>完成</span>
        <span><i class="recovered">↻</i>恢复后完成</span>
        <span><i class="fail">×</i>未完成</span>
        <span><i class="neutral">–</i>无记录</span>
      </div>
      <p class="footnote">格内是决策步数。故障组仅在 i5H 首次定位时引入 Y 方向 −117 mm 偏差。每格为一个固定初态回合。</p>
      <div class="row" id="extras"></div>
      <button class="link" id="demo" type="button" hidden>查看麦克风故障录像 →</button>
      <div id="contrast" hidden style="margin-top:14px;border-top:1px solid var(--line);padding-top:12px">
        <b>麦克风对照实验 · 持续偏差</b>
        <p class="footnote">重试时保留偏差，查看两次抓空后如何停止。对照组单独统计。</p>
        <div class="row" id="stops"></div>
      </div>
    </aside>
    <article id="detail" class="card">
      <div class="panel">
        <div class="line">
          <div class="row"><h2 id="name" aria-live="polite"></h2><span id="status"></span></div>
          <a class="mobileJump link" href="#matrixCard">返回矩阵 ↑</a>
        </div>
        <div id="selMeta" class="row"></div>
        <div id="reason" hidden></div>
        <div id="film" hidden>
          <video controls playsinline muted preload="metadata" id="movie" aria-label="本回合仿真录像"></video>
          <div id="filmErr" class="warn sub" hidden>未能加载录像。请保留同级 videos 目录，使用支持 MP4 的浏览器打开此页。</div>
          <div id="videoBar" class="line videoBar">
            <div class="row"><span class="sub">当前动作</span><b id="now"></b></div>
            <button id="watch" type="button" class="link">从头播放 ↺</button>
          </div>
        </div>
      </div>
      <div class="traceHead">
        <div class="line">
          <h3>专家决策轨迹</h3>
          <div class="row">
            <button type="button" id="jump" class="ctl jump" hidden>定位首次异常</button>
            <a class="ctl" id="log" download>下载 JSONL ↓</a>
          </div>
        </div>
        <p id="hint" class="sub"></p>
      </div>
      <div id="steps"></div>
    </article>
  </div>
  <footer class="line"><span>物理仿真实验 · 全部时间为仿真秒。技能执行完成与任务成功分别记录。</span><a href="results.json" download>下载结果汇总 ↓</a></footer>
</main>
<script type="application/json" id="episodes">__EPISODES__</script>
<script>
(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const records = JSON.parse($("episodes").textContent);
  const rows = records.filter(r=>r.condition!=="persistent"), controls = records.filter(r=>r.condition==="persistent");
  const node = (tag,cls,text) => {
    const n = document.createElement(tag);
    if(cls) n.className=cls;
    if(text!==undefined) n.textContent=text;
    return n;
  };
  const groups = new Map(), cells = new Map();
  const titleOf = r => r.label || r.object_id;
  const mode = r => r.route==="direct" ? "空中交接" : "桌面中转";
  const condition = r => ({"fault":"首次定位偏差","clean":"常规回合","persistent":"持续偏差对照"})[r.condition];
  const isDemo = r => !!r.movie;
  const sec = t => typeof t==="number" ? t.toFixed(2) : "–";
  const outcome = r => r.success===true ? (r.recovered===true ? ["recovered","↻","恢复后完成"] : ["pass","✓","完成"]) :
                      (r.success===false ? ["fail","×","未完成"] : ["neutral","?","未确认"]);
  const names={observe:"观测目标",pick:"执行抓取",verify_grasp:"核验抓取",present:"递至交接位",stage:"中转放置",
    retreat:"张爪撤离",release:"递出臂释放",deliver:"交付至桌面 B",verify_delivery:"核验交付",finish:"回合结束"};
  const stepName = e => names[e.action.skill] || e.action.skill || "未标注技能";
  const armText = a => a==="system" ? "系统" : (a || "–");
  const stepText = e => e.step==null ? "–" : String(e.step).padStart(2,"0");
  function verdict(e){
    const a=e.action, r=e.result||{};
    if (a.skill==="finish") {
      const v=a.args?.success;
      return v===true?["pass","成功"]:v===false?["fail","失败"]:["neutral","未确认"];
    }
    if (r.status==="failed") return ["fail","执行失败"];
    if (r.status==="unknown") return ["warn","回执未知"];
    if (a.skill==="verify_grasp")
      return r.held===true?["pass","已抓稳"]:r.held===false?["warn","未抓稳"]:["neutral","待核验"];
    if (a.skill==="verify_delivery")
      return r.success===true?["pass","核验通过"]:r.success===false?["fail","未通过"]:["neutral","待核验"];
    if (r.status==="completed") return ["neutral","执行完成"];
    return ["neutral",r.status || "无回执"];
  }
  const issue = e => ["warn","fail"].includes(verdict(e)[0]);
  for(const r of rows){
    if(!groups.has(r.object_id)) groups.set(r.object_id,new Map());
    groups.get(r.object_id).set(r.route+"."+r.condition,r);
  }
  function metric(label,list,restored=false){
    const n=list.filter(r=>r.success===true && (!restored || r.recovered===true)).length;
    const box=node("div","metric"), num=node("div","num",String(n));
    num.append(node("small","", " / "+list.length));
    box.append(node("div","sub",label),num);
    $("metrics").append(box);
  }
  metric("完成回合",rows);
  metric("空中交接完成",rows.filter(r=>r.route==="direct"));
  metric("桌面中转完成",rows.filter(r=>r.route==="relay"));
  metric("故障回合中恢复并完成",rows.filter(r=>r.condition==="fault"),true);
  $("counts").textContent=groups.size+" 种物体 · "+rows.length+" 个回合";
  for(const group of groups.values()){
    const tr=node("tr"), name=node("th","",titleOf(group.values().next().value));
    name.scope="row";
    tr.append(name);
    for(const key of ["direct.clean","direct.fault","relay.clean","relay.fault"]){
      const r=group.get(key),td=node("td");
      tr.append(td);
      if(!r){td.append(node("span","cell","–"));continue;}
      const [cls,mark,label]=outcome(r);
      const button=node("button","cell "+cls);
      button.type="button";
      button.append(node("span","mark",mark),node("span","",r.steps??"–"));
      const desc=[titleOf(r),mode(r),condition(r),label,(r.steps??"–")+" 步",sec(r.sim_s)+" 秒"].join(" · ");
      button.setAttribute("aria-label",desc);
      button.title=desc;
      button.onclick=()=>select(r,true);
      cells.set(r,button);
      td.append(button);
    }
    $("matrix").append(tr);
  }
  let movie=$("movie"), current, target=-1, entries=[], pendingSeek=null;
  function highlight(i){
    if(i<0 || !entries[i] || i===target) return;
    if(entries[target]) entries[target].classList.remove("current");
    target=i;
    entries[i].classList.add("current");
    const e=current.events[i];
    $("now").textContent="#"+stepText(e)+" · "+armText(e.action.arm)+" · "+stepName(e);
  }
  function seek(i){
    highlight(i);
    if(!isDemo(current)||movie.hidden)return;
    movie.pause();
    const t=current.events[i].t0;
    if(typeof t!=="number")return;
    const seekTime=t+Math.min(.115,Math.max(.06,(current.events[i].t1-t)*.45));
    if(movie.readyState>=1) movie.currentTime=Math.min(Math.max(0,seekTime),movie.duration);
    else pendingSeek=seekTime;
  }
  function video(r){
    movie.pause();
    const next=movie.cloneNode(false);
    next.removeAttribute("src"); movie.replaceWith(next); movie=next;
    pendingSeek=null;
    $("film").hidden=!isDemo(r);
    $("filmErr").hidden=true; movie.hidden=false; $("videoBar").hidden=false;
    if(!isDemo(r))return;
    const v=movie;
    v.setAttribute("aria-label",titleOf(r)+" · "+mode(r)+" · "+condition(r));
    v.onerror=()=>{
      if(v!==movie)return;
      v.hidden=true; $("videoBar").hidden=true; $("filmErr").hidden=false;
    };
    v.onloadedmetadata=()=>{
      if(v===movie&&pendingSeek!==null){ v.currentTime=Math.min(v.duration,Math.max(0,pendingSeek)); pendingSeek=null; }
    };
    v.ontimeupdate=()=>{
      if(v!==movie || v.paused)return;
      const t=v.currentTime;
      const i=r.events.findIndex(e=>e.t0<=t && t<e.t1);
      if(i>=0)highlight(i);
    };
    v.onended=()=>{ if(v===movie)highlight(r.events.length-1); };
    v.src=r.movie;
    $("watch").onclick=()=>{ v.currentTime=0; v.play().catch(()=>{}); };
  }
  function expandRaw(box,e){
    const tabs=node("div","tabs"), pre=node("pre");
    const items=[["观测","observation"],["决策","action"],["回执","result"],["物理证据","evidence"],["整步记录","*"]];
    function display(k){
      for(const b of tabs.children)b.setAttribute("aria-pressed",String(b.dataset.field===k));
      const value=k==="*"?e:e[k];
      pre.textContent=value===undefined?"日志中无此字段":JSON.stringify(value,null,2);
      pre.scrollTop=0;
    }
    for(const [label,k] of items){
      const b=node("button","",label);
      b.type="button";b.dataset.field=k;b.onclick=()=>display(k);
      tabs.append(b);
    }
    box.replaceChildren(tabs,pre); display("result");
  }
  function toggle(i,open){
    const row=entries[i], b=row.firstElementChild, raw=row.lastElementChild;
    b.setAttribute("aria-expanded",String(open));
    b.lastElementChild.textContent=open?"−":"+";
    raw.hidden=!open;
    if(!open)return;
    if(!raw.childElementCount)expandRaw(raw,current.events[i]);
    seek(i);
  }
  function trace(r){
    const steps=$("steps"); steps.replaceChildren(); entries=[];target=-1;
    if(!r.events.length)steps.append(node("p","blank","此回合无可读取的决策记录。"));
    r.events.forEach((e,i)=>{
      const a=e.action;
      const row=node("section","event"+(issue(e)?" problem":""));
      const b=node("button","eventBtn");
      b.type="button";b.setAttribute("aria-expanded","false");
      b.setAttribute("aria-controls","entry-"+i);
      const body=node("span"), title=node("span","title",stepName(e));
      title.append(node("span","mono",a.skill||""));
      if(a.args?.retry>0&&["retreat","observe","pick","verify_grasp"].includes(a.skill)){
        title.append(node("span","badge recovered","恢复 "+a.args.retry));
      }
      body.append(title,node("span","why",a.reason || ""));
      const right=node("span","right"),[tone,label]=verdict(e);
      right.append(node("span","badge "+tone,label),node("span","range",sec(e.t0)+"–"+sec(e.t1)+" s"));
      b.append(node("span","order",stepText(e)),
               node("span","arm "+(a.arm==="i10H"?"giver":a.arm==="i5H"?"receiver":"neutral"),armText(a.arm)),
               body,right,node("span","plus","+"));
      const raw=node("div","raw"); raw.id="entry-"+i;raw.hidden=true;
      b.onclick=()=>toggle(i,raw.hidden);
      row.append(b,raw); entries.push(row);steps.append(row);
    });
    const failure=r.events.findIndex(issue);
    $("jump").hidden=failure<0;
    if(failure>=0){
      $("jump").textContent="定位异常 #"+stepText(r.events[failure]);
      $("jump").onclick=()=>{
        toggle(failure,true);
        entries[failure].scrollIntoView({block:"center"});
      };
    }
    $("hint").textContent=isDemo(r)?"展开任一步查看原始记录，录像同步定位到该步。":"展开任一步查看原始观测、决策、回执和物理证据。";
    $("now").textContent="—";
    if(isDemo(r)&&r.events.length)highlight(0);
  }
  function select(r,scroll){
    current=r;
    for(const [record,cell] of cells) cell.setAttribute("aria-pressed",String(record===r));
    for(const tr of $("matrix").children)tr.classList.toggle("active",tr===cells.get(r).closest("tr"));
    $("name").textContent=[titleOf(r),mode(r)].join(" · ");
    const [cls,mark,label]=outcome(r);
    $("status").className="badge "+cls; $("status").textContent=mark+" "+label;
    const code=node("span","",r.id);code.id="code";
    $("selMeta").replaceChildren(node("span","",condition(r)),node("span","",(r.steps??"–")+" 步"),
      node("span","",sec(r.sim_s)+" 秒"),code);
    $("reason").hidden= !r.reason || r.success===true;
    $("reason").textContent=r.reason||"";$("reason").className=cls;
    $("log").href="./"+r.log.split("/").map(encodeURIComponent).join("/");
    $("log").hidden=!r.events.length;
    video(r);trace(r);
    if(scroll && (window.matchMedia("(max-width:984px)").matches||$("detail").getBoundingClientRect().top<0)){
      $("detail").scrollIntoView({block:"start"});
    }
  }
  for(const r of controls){
    $("contrast").hidden=false;
    const b=node("button","ctl",mode(r)+" · 查看停止");
    b.type="button"; b.onclick=()=>select(r,true); cells.set(r,b); $("stops").append(b);
  }
  const first=rows.find(r=>r.object_id==="018_microphone"&&r.condition==="fault"&&r.route==="direct") || rows.find(r=>r.condition==="fault");
  if(first&&isDemo(first)&&first.object_id==="018_microphone"){ $("demo").hidden=false; $("demo").onclick=()=>select(first,true); }
  select(first||rows[0],false);
})();
</script>
</html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    rows = load_episodes(args.run)
    path = args.run / "index.html"
    links=[('objects.png','物体图鉴'),('audit.json','轨迹复核'),('rua/sft.jsonl','RUA 样本')]
    extra=' &nbsp; '.join(f'<a href="{f}" class="link" target="_blank" rel="noopener">{label}</a>' for f,label in links if (args.run/f).is_file())
    path.write_text(render(rows).replace('id="extras"></div>',f'id="extras">{extra}</div>'), encoding="utf-8")
    print(f"{len(rows)} episodes -> {path}")


if __name__ == "__main__":
    main()
