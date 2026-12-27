"""Build a standalone offline browser for Factory v1 reference evidence.

Run python -B -m benchmark.factory.explore after freezing. Use --preview DIR
for an explicitly marked preview assembled from *.json.gz work files.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path

from PIL import Image

from .assets import catalog
from .core import DT, RELEASE, cases, compact, tasks
from .gallery import AT, CARGO, OUT, STYLE


def read_records(preview):
    if preview:
        for path in sorted(preview.glob("*.json.gz")):
            row = json.loads(gzip.decompress(path.read_bytes()))
            yield row["spec"]["split"], row
    else:
        from .release import checksum
        checksums = json.loads((RELEASE / "SHA256SUMS.json").read_bytes())
        if checksum(RELEASE) != checksums:
            raise ValueError("Published evidence checksum mismatch")
        if json.loads((RELEASE / "tasks.json").read_bytes()) != tasks():
            raise ValueError("Task definitions differ from frozen release")
        for split in ("train", "dev", "test"):
            path = RELEASE / "witness" / (split + ".jsonl.gz")
            with gzip.open(path, "rb") as data:
                for line in data:
                    yield split, json.loads(line)


def validate(preview):
    expected = {c.key: c.spec() for c in cases()}
    rows = {}
    for split, row in read_records(preview):
        spec = row["spec"]
        key = spec["id"]
        if spec != expected.get(key) or key in rows or spec["split"] != split:
            raise ValueError(f"Unexpected, duplicated or misplaced case {key}")
        if not row["solved"] or not row["grade"]["passed"] or row["grade"]["violations"]:
            raise ValueError(f"Not a positive witness {key}")
        n = 0
        for step in row["steps"]:
            if n != step["start"] or not 0 <= step["wait_ticks"] <= step["end"] - n:
                raise ValueError(f"Invalid timing {key}")
            n = step["end"]
        if not n or n != row["ticks"] or step["action"] != "finish":
            raise ValueError(f"Invalid end {key}")
        for t in row["grade"]["events"].values():
            tick = round((t - row["reset"]["initial_time"]) / DT)
            if not 0 < tick <= n:
                raise ValueError(f"Event outside action interval {key}")
        rows[key] = row
    if not rows or (not preview and set(rows) != set(expected)):
        raise ValueError(f"Found {len(rows)} records, expected {len(expected)}")
    return [rows[key] for key in expected if key in rows]


def thumbnails():
    """Embed training examples from the corresponding published gallery panels."""
    pics = {}
    for group, (stem, _, _) in STYLE.items():
        with Image.open(OUT / (stem + ".jpg")) as sheet:
            for i, t in enumerate(AT[group]):
                x, y = 32 + (i % 2) * 790, 124 + (i // 2) * 464
                img = sheet.crop((x, y, x + 768, y + 384))
                buf = io.BytesIO()
                img.resize((440, 220), Image.Resampling.LANCZOS).save(
                    buf, "JPEG", quality=82, optimize=True)
                example = CARGO[i] if group == "A" else f"seed {(11, 47, 61)[i%3]}"
                pics[f"{group}{i+1:02d}"] = [
                    base64.b64encode(buf.getvalue()).decode("ascii"), example, t]
    return pics


def build(out, preview=None):
    rows = validate(preview)
    data = dict(rows=rows, dt=DT, preview=bool(preview), tasks=tasks(), pics=thumbnails(),
                labels={x["id"]: x["label"] for x in catalog()},
                groups={k: v[1] for k, v in STYLE.items()})
    payload = gzip.compress(compact(data).encode("utf-8"), compresslevel=9, mtime=0)
    b64 = base64.b64encode(payload).decode("ascii")
    page = PAGE.replace("%%DATA%%", b64).encode("utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(page)
    print(out, len(rows), "records", len(page), "bytes", "sha256", hashlib.sha256(page).hexdigest())


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
<title>Factory v1 · 轨迹浏览器</title>
<style>
:root{--paper:#f1f4f6;--ink:#142936;--hint:#526776;--line:#d6dfe5;--soft:#ecf2f6;--navy:#0d2333;--teal:#087768;--blue:#16568b;--amber:#a95800;--mono:Consolas,"Liberation Mono",monospace}
*{box-sizing:border-box}
[hidden]{display:none!important}
body{margin:0;background:var(--paper);color:var(--ink);font:14px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
button,input,select{color:inherit;font:inherit}
button,select{cursor:pointer}
button,select,input[type=search]{background:white;border:1px solid var(--line);border-radius:6px;padding:6px 10px;min-width:0}
button:hover:not(:disabled),select:hover{background:#edf5f9;border-color:#9ebccd}
button:disabled{opacity:.4;cursor:default}
:focus-visible{outline:3px solid #d77b17;outline-offset:2px}
button,summary{-webkit-tap-highlight-color:transparent}
h1,h2,h3,p,figure,pre{margin:0}
h1{font-size:26px;line-height:1.35;letter-spacing:.01em}
h2{font-size:16px}
h3{font-size:14px}
small,.note,figcaption{font-size:12px;color:var(--hint)}
small{display:block}
code,.mono,pre,time{font-family:var(--mono)}
code{font-size:13px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12.5px;line-height:1.55}
.wrap{width:min(1600px,100%);margin:auto;padding:0 3%}
header{background:var(--navy);color:white}
header .wrap,.flex,.titlebar,.tags,.legend{display:flex;align-items:center;gap:12px}
header .wrap{min-height:74px;gap:20px}
.logo{line-height:1.3;border-left:5px solid #68ddc6;padding-left:13px;font-size:20px;font-weight:700}
.logo small{color:#a1c2d8;font:12px var(--mono);letter-spacing:.11em;margin-top:5px}
#stats{margin-left:auto;text-align:right;color:#d5e5ef;font-size:13px}
#mode{font-size:12px;color:#8ee9d0;border:1px solid #416469;padding:4px 10px;border-radius:5px}
#mode.draft{color:#ffcd86;border-color:#91733e}
#notice{margin:38px 3%;font-size:16px}
#root{display:grid;grid-template-columns:264px minmax(0,1fr);align-items:start;gap:20px;padding-top:18px;padding-bottom:40px}
aside,section,article,details{background:white;border:1px solid var(--line);border-radius:10px;min-width:0}
aside{position:sticky;top:14px;display:flex;flex-direction:column;max-height:calc(100vh - 28px);overflow:hidden}
#filters{padding:14px;display:grid;gap:9px}
#filters .flex{gap:8px}
#filters .flex>*{flex:1;width:50%}
#filters button{padding:3px 9px;color:var(--blue);font-size:12px}
.titlebar{justify-content:space-between;flex-wrap:wrap}
#matches{font-size:12px;color:var(--hint)}
#list{overflow-y:auto;border-top:1px solid var(--line);min-height:130px;scrollbar-width:thin}
#list button{display:block;width:100%;border:0;border-radius:0;border-left:4px solid transparent;border-bottom:1px solid #edf1f3;padding:8px 11px;text-align:left;line-height:1.45;overflow-wrap:anywhere}
#list button[aria-current=true]{background:#e5f5f0;border-left-color:#078476}
#list button:focus-visible{outline-offset:-3px}
#list b{color:var(--teal);font:600 12px var(--mono)}
#list small{margin-top:4px;font:12px var(--mono);color:#516776}
#list em{float:right;font-size:11px;color:var(--hint);font-style:normal}
main{display:grid;gap:14px;min-width:0}
#intro{display:grid;grid-template-columns:minmax(0,1fr) minmax(222px,27%);gap:18px;align-items:center;padding:18px 20px}
.tags{gap:8px;font-size:12px;color:var(--hint);margin-bottom:5px;flex-wrap:wrap}
.chip{font-weight:600;color:#086255;background:#dff4ee;padding:2px 8px;border-radius:4px}
#instruction{margin:9px 0;font-size:15px;line-height:1.65}
#metrics{display:flex;gap:10px 18px;flex-wrap:wrap;color:var(--hint);font-size:12px}
#metrics strong{font:600 16px var(--mono);color:var(--ink)}
#image{width:100%;display:block;border-radius:6px;aspect-ratio:2}
figcaption{margin-top:5px;text-align:center;overflow-wrap:anywhere}
#timeline{padding:15px 20px 12px}
.legend{font-size:12px;gap:14px;color:var(--hint);flex-wrap:wrap}
.legend label{cursor:pointer;display:flex;align-items:center;gap:4px}
input[type=checkbox]{margin:0;accent-color:var(--teal)}
#bar{height:35px;display:flex;margin:15px 0 4px;border-radius:4px;background:var(--soft)}
#bar button{flex-shrink:0;min-width:0;border:none;border-right:2px solid white;border-radius:0;padding:0;overflow:hidden;background:#d7e5ee;color:#254f69;position:relative;font:600 13px var(--mono)}
#bar button:nth-child(even){background:#bfd6e5}
#bar button[aria-pressed=true],#bar button:hover{background:var(--teal);color:white}
#bar button:first-child{border-radius:4px 0 0 4px}
#bar button:last-child{border-right:0;border-radius:0 4px 4px 0}
#bar button i{display:block;position:absolute;left:0;bottom:0;height:4px;background:#d88324}
#marks{position:relative;height:11px;border-bottom:1px solid #dce4e9}
#marks span{position:absolute;width:8px;height:8px;transform:translateX(-50%) rotate(45deg);background:#bd6c1b;top:1px}
#ticks{display:flex;justify-content:space-between;font:12px var(--mono);color:var(--hint);padding:4px 0}
#events{display:flex;gap:5px;flex-wrap:wrap;padding-top:6px}
#events button{font:12px var(--mono);padding:4px 7px;color:#854512;background:#fff9ef;border-color:#f2dfbd}
#events button[aria-pressed=true],#events button:hover{color:white;background:#96510a;border-color:#96510a}
#events span{opacity:.8}
#sequence{padding:8px 0 0;border:0;border-radius:0}
#sequence summary{color:var(--blue);font-size:13px}
#steps button{display:grid;grid-template-columns:36px minmax(115px,1fr) 95px minmax(140px,2fr);align-items:baseline;gap:5px;width:100%;text-align:left;padding:6px 8px;border-radius:0;border:0;border-bottom:1px solid var(--line);font-size:13px}
#steps [aria-pressed=true]{background:#e5f5f0;color:#06584f}
#steps code{overflow-wrap:anywhere}
#steps time,#steps small{font:12px var(--mono)}
#offset{margin-top:4px;color:var(--hint);font-size:12px}
#actionHeader{padding:12px 18px;background:#122e41;color:white;display:flex;align-items:center;gap:14px;flex-wrap:wrap;border-radius:10px 10px 0 0}
#actionHeader button{background:#23485d;color:white;border-color:#43627a;font-size:12px;padding:4px 9px}
#actionHeader button:hover{background:#38718a}
#counter{color:#8fe1d1;font:600 14px var(--mono)}
#skill{color:#fff;font:600 16px var(--mono)}
#clock{margin-left:auto;color:#d0e1eb;font:13px var(--mono)}
#actionDesc{padding:10px 18px;font-size:14px;border-bottom:1px solid var(--line)}
#actionDesc span{color:var(--hint);font-size:12px;margin-left:10px}
#columns{display:grid;grid-template-columns:minmax(0,.94fr) minmax(0,1.1fr) minmax(0,1fr)}
#columns.twocol{grid-template-columns:1fr 1fr}
#columns>div{padding:14px 16px;min-width:0}
#columns>div+div{border-left:1px solid var(--line)}
#columns h3{margin-bottom:9px;color:var(--blue)}
#columns h3 code{font-weight:400;color:var(--hint);margin-left:6px}
#columns #truth{background:#fffbf3;border-radius:0 0 10px}
#truth h3{color:var(--amber)}
#rubric{font-size:13px;line-height:1.65;overflow-wrap:anywhere}
#rubric b{color:var(--amber);font-size:12px;margin-right:6px}
#rubric p+p{margin-top:8px}
#truth pre{margin-top:9px;padding-top:9px;border-top:1px solid #efdfc0}
details{padding:12px 18px}
summary{cursor:pointer;font-weight:600}
details p{margin-top:8px;line-height:1.7}
details pre{margin-top:12px;background:#f2f6f8;padding:12px;max-height:400px;overflow:auto}
#export{margin-top:10px}
#empty{padding:26px}
footer{color:var(--hint);font-size:12px}
@media(max-width:1100px){
  .wrap{padding:0 14px}
  #root{grid-template-columns:226px minmax(0,1fr);gap:12px}
  #intro{grid-template-columns:1fr 198px;gap:10px}
  #columns{grid-template-columns:1fr 1fr}
  #columns #truth{grid-column:1/-1;border-left:0;border-top:1px solid var(--line)}
  #clock{margin-left:0}
  #intro,#timeline{padding:14px}
}
@media(max-width:790px){
  header .wrap{flex-wrap:wrap;gap:8px;padding:12px 14px}
  .logo{font-size:18px}
  #mode{margin-left:auto}
  #stats{width:100%;text-align:left}
  #root{display:flex;flex-direction:column;align-items:stretch;padding-top:12px}
  aside{position:static;max-height:none}
  #filters{grid-template-columns:1fr 1fr;padding:10px;gap:6px}
  #filters .titlebar,#matches{grid-column:1/-1}
  #filters .flex{grid-column:1/-1}
  #list{display:flex;min-height:0;overflow-x:auto}
  #list button{min-width:216px}
  #intro{grid-template-columns:1fr}
  figure{max-width:350px;margin:auto}
  #columns,#columns.twocol{display:block}
  #columns>div+div{border-left:0;border-top:1px solid var(--line)}
  #bar button{font-size:11px}
  #steps button{grid-template-columns:26px 1fr 73px}
  #steps button span{grid-column:2/-1}
  #actionHeader{gap:8px}
  #clock{width:100%}
  #ticks{font-size:10px}
  h1{font-size:22px}
}
</style>
</head>
<body>
<header><div class="wrap">
  <div class="logo">工业任务轨迹浏览器<small>FACTORY v1 &nbsp; / &nbsp; MuJoCo</small></div>
  <div id="stats"></div><div id="mode">本地离线</div>
</div></header>
<p id="notice" role="status">正在解压内嵌的参考轨迹。若一直没有变化，请在新版浏览器中启用 JavaScript 后重新打开此文件。</p>
<div id="root" class="wrap" hidden>
<aside aria-label="案例筛选">
  <div id="filters">
    <div class="titlebar"><h2>案例索引</h2><button id="reset">清空筛选</button></div>
    <input type="search" id="query" placeholder="麦克风、L03、动作…" aria-label="搜索案例、物体、动作或判分事件">
    <select id="task" aria-label="选择任务"><option value="">全部任务</option></select>
    <div class="flex">
      <select id="group" aria-label="选择类别"><option value="">全部类别</option><option value="A">A 转运</option><option value="L">L 物流</option><option value="M">M 工位</option></select>
      <select id="split" aria-label="选择数据划分"><option value="">全部划分</option><option value="train">训练集</option><option value="dev">开发集</option><option value="test">测试集</option></select>
    </div>
    <div id="matches" role="status"></div>
  </div>
  <div id="list" aria-label="匹配的案例"></div>
</aside>
<section id="empty" hidden>没有匹配的案例。可以缩短关键词或清空筛选。</section>
<main id="view">
<section id="intro">
  <div>
    <div class="tags"><span id="family" class="chip"></span><span id="caseID" class="mono"></span><span id="splitName"></span></div>
    <h1 id="title"></h1>
    <p id="instruction"></p>
    <div id="metrics"></div>
  </div>
  <figure><img id="image" alt=""><figcaption id="caption"></figcaption></figure>
</section>
<section id="timeline">
  <div class="titlebar">
    <h2>动作时间线</h2>
    <div class="legend"><span>点击色块选步骤　← → 切换</span>
      <label><input id="showGT" type="checkbox" checked> 显示判分真值</label>
    </div>
  </div>
  <div id="bar" aria-label="按仿真时间比例排列的动作段"></div>
  <div id="marks" aria-hidden="true"></div>
  <div id="ticks"></div>
  <div id="events" aria-label="点击事件定位到对应动作"></div>
  <div id="offset"></div>
  <details id="sequence"><summary>展开完整技能序列，点击任意行定位</summary><div id="steps"></div></details>
</section>
<article>
  <div id="actionHeader">
    <button id="prev" aria-label="上一步">←</button><span id="counter"></span><button id="next" aria-label="下一步">→</button>
    <span id="skill"></span><span id="clock"></span>
  </div>
  <div id="actionDesc"></div>
  <div id="columns">
    <div><h3>决策前观测<code>obs</code></h3><pre id="obs"></pre></div>
    <div><h3>执行后回执<code>receipt</code></h3><pre id="receipt"></pre></div>
    <div id="truth"><h3>判分器专用<code>GT</code></h3><div id="rubric"></div><pre id="grade"></pre></div>
  </div>
</article>
<details id="explain"><summary>读图方法与实验边界</summary>
  <p><strong>这是一条可行轨迹。</strong> 规则参考控制器根据公开观测选择技能，执行器推进 MuJoCo。每个案例另用同一动作序列重放，并在相同初态用立即结束的空策略做负对照。入选条件包括重放一致、存在达标事件、无违规且空策略失败。通过只说明存在已验证解，不能推断唯一动作序列、模型成功率或真实设备表现。</p>
  <p><strong>仿真时钟。</strong> 一步物理积分为 2 ms。色块宽度对应本步等待和技能执行的总时长。无耗时的 finish 只出现在末步，用 → 可查看。参考轨迹采用冻结决策时钟，未加入商用模型的推理时延。页面内的时长均为仿真时间。</p>
  <p><strong>事件时刻。</strong> 时间线以初态记录为零点。菱形和橙色按钮取自判分器，点击后定位到首次达标的动作。若原始时钟有初始化偏移，时间线先扣除 reset.initial_time。边界点归属刚结束的动作。下方 grade 和导出的记录保留原始时间戳。</p>
  <p><strong>可见性。</strong> 先看左侧观测，再看选中的技能和回执。橙色区域显示整条轨迹的判分条件、违规和最终值。策略在决策时看不到真值。隐藏真值只改变页面显示，文件本身包含测试参考答案，不要将测试答案作为策略输入、检索语料或训练样本。</p>
  <p><strong>覆盖范围。</strong> 转运组按载荷类别隔离划分，使用标准载具和缩比几何。物流和机械工位按复位种子划分。每张示意图来自同一任务的一条训练轨迹，不随步骤播放。contact 计数是逐物理步累加的接触点数量，不能当作碰撞次数。</p>
</details>
<details id="raw"><summary>查看当前案例的完整见证与校验摘要</summary>
  <p class="note">包含物理初态、公开技能、全部步骤、最终状态及 trace_sha256。下方 JSON 为浏览器重排的可读版本，原始校验请使用发布包。</p>
  <button id="export">导出当前案例 JSON</button>
  <pre id="record"></pre>
</details>
<footer>只读 · 无网络请求 · 规则参考轨迹 · 时间单位为秒　/　筛选可组合任务、载荷名称、动作与事件关键词。</footer>
</main>
</div>
<script id="archive" type="application/octet-stream">%%DATA%%</script>
<script>
"use strict";
const by = id => document.getElementById(id);
const fmt = value => value.toFixed(3);
const pretty = obj => JSON.stringify(obj,null,2);
const pad = n => String(n).padStart(2,"0");
const esc = x => String(x).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const splitNames = {train:"训练集",dev:"开发集",test:"测试集"};
async function boot(){
  if(!window.DecompressionStream) throw Error("请使用支持 DecompressionStream 的新版 Chrome、Edge、Firefox 或 Safari。");
  const packed=Uint8Array.from(atob(by("archive").textContent),ch=>ch.charCodeAt(0));
  const stream=new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"));
  const {rows,dt,pics,labels,tasks,groups,preview}=await new Response(stream).json();
  const taskCodes=Object.keys(tasks).filter(t=>rows.some(x=>x.spec.task===t));
  const names=Object.keys(splitNames).map(s=>splitNames[s]+" "+rows.filter(x=>x.spec.split===s).length);
  by("stats").textContent=taskCodes.length+" 项任务　"+rows.length.toLocaleString("en-US")+" 个案例　/　"+names.join("　");
  by("mode").textContent=preview?"构建预览 · 数据不全":"发布版 · 规则参考轨迹";
  by("mode").classList.toggle("draft",preview);
  const index=rows.map(({spec:s,reset,steps,grade})=>[
    s.id,s.seed,s.split,tasks[s.task].title,reset.instruction,labels[s.asset]||"",
    ...steps.map(r=>r.action),...Object.keys(grade.events)
  ].join(" ").toLowerCase());
  const counts=Object.fromEntries(taskCodes.map(t=>[t,rows.filter(x=>x.spec.task===t).length]));
  function rebuildTasks(){
    const target=by("task"), group=by("group").value, prior=target.value;
    target.replaceChildren(new Option("全部任务",""));
    for(const t of taskCodes.filter(t=>t.startsWith(group))){
      target.add(new Option(t+"  "+tasks[t].title+"  ·  "+counts[t],t));
    }
    if(prior.startsWith(group))target.value=prior;
  }
  const focusCase=location.hash.slice(1).split("/");
  let current=rows.findIndex(x=>x.spec.id===focusCase[0]), first=-1;
  if(current>=0)first=Number(focusCase[1])-1;
  else current=rows.findIndex(x=>x.spec.task==="A01" && x.spec.asset==="018_microphone");
  let selectedStep=0, currentEvents=[];
  function filter(){
    const keywords=by("query").value.toLowerCase().trim().split(/\s+/);
    const task=by("task").value,split=by("split").value,group=by("group").value;
    const options=[];
    for(let i=0;i<rows.length;i++){
      const s=rows[i].spec;
      if((split&&s.split!==split)||(task&&s.task!==task)||!s.task.startsWith(group))continue;
      if(keywords.every(word=>index[i].includes(word)))options.push(i);
    }
    by("matches").textContent="匹配 "+options.length+" / "+rows.length+" 个案例";
    by("list").innerHTML=options.map(i=>{
      const s=rows[i].spec, descriptor=s.asset?labels[s.asset]:"种子 "+s.seed;
      return '<button id="case'+i+'" data-case="'+i+'"><em>'+splitNames[s.split]+'</em><b>'+s.task+'</b>　'+
             esc(descriptor)+'<small>'+esc(s.id)+'</small></button>';
    }).join("");
    by("empty").hidden=options.length>0;
    by("view").hidden=!options.length;
    if(options.length)choose(options.includes(current)?current:options[0]);
  }
  function choose(i){
    const prev=by("case"+current);
    if(prev)prev.removeAttribute("aria-current");
    current=i;
    const node=by("case"+i);
    node.setAttribute("aria-current","true");
    const list=by("list");
    list.scrollTop=node.offsetTop-list.offsetTop-list.clientHeight/2+node.clientHeight/2;
    list.scrollLeft=node.offsetLeft-list.offsetLeft-list.clientWidth/2+node.clientWidth/2;
    const {spec:s,reset,steps,ticks,grade}=rows[i];
    by("family").textContent=groups[s.task[0]];
    by("caseID").textContent=s.id;
    by("splitName").textContent=splitNames[s.split];
    by("title").textContent=s.task+"　"+tasks[s.task].title;
    by("instruction").textContent=reset.instruction;
    by("metrics").innerHTML=[[steps.length,"步，含结束"],[fmt(ticks*dt),"s 仿真"],[ticks,"物理步"],[s.seed,"种子"]]
      .map(([v,label])=>"<span><strong>"+v+"</strong> "+label+"</span>").join("");
    const [image,ex,t]=pics[s.task];
    by("image").src="data:image/jpeg;base64,"+image;
    by("image").alt=tasks[s.task].title+"训练示例";
    by("caption").textContent="训练示例 · "+(labels[ex]||ex)+" · "+t.toFixed(2)+" s";
    by("bar").innerHTML=steps.map((step,j)=>{
      const width=step.end-step.start;
      if(!width)return "";
      const title=pad(j+1)+" · "+step.action+" · "+fmt(width*dt)+" s";
      return '<button data-step="'+j+'" style="width:'+width*100/ticks+'%" title="'+esc(title)+'" aria-label="'+esc(title)+'">'+
          (width/ticks>=.037?pad(j+1):"")+'<i style="width:'+100*step.wait_ticks/width+'%"></i></button>';
    }).join("");
    by("ticks").innerHTML=Array.from({length:5},(_,j)=>"<span>"+fmt(ticks*dt*j/4)+(j===4?" s":"")+"</span>").join("");
    currentEvents=Object.entries(grade.events).sort((a,b)=>a[1]-b[1]).map(([name,time])=>{
      const tick=Math.round((time-reset.initial_time)/dt);
      return {name,tick,j:steps.findIndex(step=>step.start<tick&&tick<=step.end)};
    });
    by("marks").innerHTML=currentEvents.map(e=>'<span style="left:'+(100*e.tick/ticks)+'%"></span>').join("");
    by("events").innerHTML=currentEvents.map(e=>'<button data-step="'+e.j+'" title="定位第 '+(e.j+1)+' 步">'+
        esc(e.name)+" <span>"+fmt(e.tick*dt)+" s</span></button>").join("");
    by("offset").textContent="橙色菱形对应达标事件，点击事件名定位动作。"+
      (reset.initial_time>1e-6?"时间线已从原始事件时刻扣除初态稳定时间 "+fmt(reset.initial_time)+" s。":"");
    by("steps").innerHTML=steps.map((step,j)=>{
      const desc=step.action==="finish"?"结束任务并提交判分。":reset.skills[step.action];
      return '<button data-step="'+j+'"><small>'+pad(j+1)+'</small><code>'+esc(step.action)+
        '</code><time>'+fmt((step.end-step.start)*dt)+' s</time><span>'+esc(desc)+'</span></button>';
    }).join("");
    by("grade").textContent=pretty(grade);
    by("record").textContent=pretty(rows[i]);
    showStep(Number.isInteger(first)&&first>=0&&first<steps.length?first:
      (s.task==="A01"?currentEvents.find(e=>e.name==="dual")?.j||0:0));
    first=-1;
  }
  function showStep(j){
    const {spec,reset,steps}=rows[current];
    if(!steps[j]) return;
    selectedStep=j;
    const step=steps[j],task=tasks[spec.task];
    by("prev").disabled=j===0;
    by("next").disabled=j===steps.length-1;
    by("counter").textContent=pad(j+1)+" / "+pad(steps.length);
    by("skill").textContent=step.action;
    by("clock").textContent=fmt(step.start*dt)+" → "+fmt(step.end*dt)+" s";
    const desc=step.action==="finish"?"结束任务并提交判分。":reset.skills[step.action];
    by("actionDesc").innerHTML=esc(desc)+'<span>等待 '+fmt(step.wait_ticks*dt)+' s　执行 '+fmt((step.end-step.start-step.wait_ticks)*dt)+' s</span>';
    by("obs").textContent=pretty(step.obs);
    by("receipt").textContent=pretty(step.receipt);
    const active=currentEvents.filter(e=>e.j===j).map(e=>e.name).join(" / ");
    by("rubric").innerHTML=[["本步事件",active||"无新增事件"],["判定条件",task.success],["失败示例",task.failure]]
      .map(([k,v])=>"<p><b>"+k+"</b>"+esc(v)+"</p>").join("");
    document.querySelectorAll("[data-step]").forEach(el=>el.setAttribute("aria-pressed",String(+el.dataset.step===j)));
    try{history.replaceState(null,"","#"+spec.id+"/"+(j+1))}catch{}
  }
  function visibility(){
    const hide=!by("showGT").checked;
    for(const k of ["truth","marks","events","raw","offset"])by(k).hidden=hide;
    by("columns").classList.toggle("twocol",hide);
  }
  by("showGT").onchange=visibility;
  by("prev").onclick=()=>showStep(selectedStep-1);
  by("next").onclick=()=>showStep(selectedStep+1);
  by("list").onclick=e=>{
    const el=e.target.closest("[data-case]");
    if(el)choose(+el.dataset.case);
  };
  by("timeline").onclick=e=>{
    const el=e.target.closest("[data-step]");
    if(el)showStep(+el.dataset.step);
  };
  document.addEventListener("keydown",e=>{
    if(e.altKey||e.ctrlKey||e.metaKey||by("view").hidden||e.target.matches("input,select,textarea"))return;
    if(e.key==="ArrowLeft"||e.key==="ArrowRight"){
      e.preventDefault();
      showStep(selectedStep+(e.key==="ArrowLeft"?-1:1));
    }
  });
  by("export").onclick=()=>{
    const row=rows[current],file=new Blob([pretty(row)],{type:"application/json"});
    const link=document.createElement("a");
    link.download=row.spec.id+".json";
    link.href=URL.createObjectURL(file);
    link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),1000);
  };
  by("reset").onclick=()=>{
    for(const id of ["query","task","group","split"])by(id).value="";
    rebuildTasks(); filter();
  };
  by("query").oninput=filter;
  by("group").onchange=()=>{rebuildTasks();filter()};
  by("split").onchange=by("task").onchange=filter;
  by("notice").hidden=true;
  by("root").hidden=false;
  rebuildTasks();filter();visibility();
}
boot().catch(err=>{
  by("notice").hidden=false;
  by("root").hidden=true;
  by("notice").textContent="无法打开参考轨迹。"+err.message;
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, metavar="DIR", help="Partial work files only")
    parser.add_argument("--out", type=Path, default=OUT / "explorer.html")
    args = parser.parse_args()
    build(args.out, args.preview)
