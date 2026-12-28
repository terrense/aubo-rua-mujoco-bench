"""Generate an offline gallery from run directories in chronological order.

python -B -m factorybench.gallery --run runs/live03 runs/live04 \
    --films runs/film1 runs/film2 --out runs/gallery.html

Append --review-run live04 to label a review batch explicitly. #B01 opens
the latest B01 attempt. #B01/1 opens the first B01 attempt in this export.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import zipfile
from urllib.parse import quote

import numpy as np

from catalog import resolve, tasks
from . import DT

PNG = b"\x89PNG\r\n\x1a\n"


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def label(value):
    # Do not embed host paths, terminal traces or external links in text.
    text = str(value).strip().splitlines()[0] if str(value).strip() else ""
    if re.search(r"[a-zA-Z]:[\\/]|\\\\|(?:^|[ '])/(?:home|Users|mnt|tmp|private|var|root|opt)/|://|Bearer |api[_-]?key", text, re.I):
        return "详细信息见本地记录"
    return text[:420]


def href(path, out):
    relative = Path(os.path.relpath(path.resolve(),out.parent.resolve()))
    need(not relative.is_absolute() and not any(
        part.casefold() in {"users","administrator","appdata","documents","home",".ssh",".codex"}
        for part in relative.parts), "请将结果页与证据放在同一工程目录内")
    return quote(relative.as_posix(),safe="/-._")


def settings(folder, code, report):
    """Allowlist summaries. No paths, command lines or per-step data from the run."""
    def read(name):
        try:
            obj=load(folder/name)
            return obj if isinstance(obj,dict) else {}
        except (ValueError,OSError):
            return {}

    def flag(value):
        return "启用" if value is True else "关闭" if value is False else "未声明"

    backend=read("backend.json")
    included=backend.get("tasks",[code])
    if not isinstance(included,list) or code not in included:
        backend={}
    legacy=read("legacy_camera.json").get("legacy_camera")
    fmt={6:"6 列 · 几何对、法向力、接触点 XYZ",3:"3 列 · 几何对、法向力"}
    samples={"step_start":"步首","step_end":"步末"}
    camera="旧版零矩阵" if legacy is True else "无旧版标记"
    phase=samples.get(str(backend.get("contacts_at")),"未声明")
    tip="不适用"
    if code in ("F01","F02"):
        tip=flag(backend.get("soft_tip"))
        if backend.get("soft_tip") is True:
            tip+=" · 代码估计 20 000 N/m，20 N·s/m"
    fields=[["接触记录",fmt.get(report.get("contact_width"),"未记录")],
            ["采样时刻",phase],["接触点配对",flag(backend.get("point_pair"))],
            ["相机回放",camera],["i10H 软压头",tip]]
    if not backend:
        fields.append(["批次来源","backend.json 缺失、损坏或工单未列入"])
    for key,title in (("ray_queries","射线查询"),("planning_queries","规划查询")):
        if type(report.get(key)) is int:
            fields.append([title,str(report[key])+" 次"])
    for key,title,codes in (("gentle","AGV 缓加速",("C01","C06","D01")),
                            ("brace","压合支撑",("F01","F02")),("compliant","垂直导纳",("H04",))):
        if code in codes:
            enabled=bool(report.get("compliance")) if key=="compliant" else report.get(key) is True
            fields.append([title,"批次"+flag(backend.get(key))+" · 工单"+("已使用" if enabled else "未声明使用")])
    adm=report.get("compliance")
    if isinstance(adm,dict):
        for key,title,unit in (("stiffness_N_m","导纳刚度","N/m"),("time_constant_s","时间常数","s"),
                               ("max_offset_m","偏移上限","m"),("max_correction_speed_m_s","修正速度上限","m/s"),
                               ("feedback_delay_steps","反馈延迟","步")):
            value=adm.get(key)
            if type(value) in (int,float) and math.isfinite(value):
                fields.append([title,f"{value:g} {unit}"])
    return fields


def trace(path):
    """Rebuild the expert observation/command digest from the archived wire format."""
    with np.load(path,allow_pickle=False) as z:
        q, v, u, points = (z[k] for k in ("q","v","ctrl","contacts"))
    n = len(q)
    need(n>0 and n==len(v)==len(u) and all(a.ndim==2 and a.dtype.kind=="f"
        and np.isfinite(a).all() for a in (q,v,u,points)), "轨迹矩阵无效")
    q,v,u,points = (np.ascontiguousarray(x,dtype="<f8") for x in (q,v,u,points))
    need(points.shape[1] in (4,7),"接触字段数量不符")
    ticks = points[:,0]
    need(((ticks>=0)&(ticks<n)&(ticks==np.floor(ticks))).all() and
         (np.diff(ticks)>=0).all(),"接触采样序号无效")
    offsets = np.searchsorted(ticks,np.arange(n+1))
    checksum = hashlib.sha256()
    for i,(a,b) in enumerate(zip(offsets,offsets[1:])):
        need(b-a<65536,"单步接触数量越界")
        checksum.update(b"S"+u[i].tobytes()+q[i].tobytes()+v[i].tobytes()+
                        struct.pack("<H",b-a)+points[a:b,1:].tobytes())
    return dict(steps=n,points=len(points),contact_width=points.shape[1]-1,
                duration_s=round(n*DT,6),sha256=checksum.hexdigest())


def diagnostics(report):
    evidence=report.get("evidence") or {}
    messages=[]
    for tag, value in (("异常",report.get("error")),("控制器",evidence.get("controller_error")),
                       ("异常",evidence.get("error")), ("异常",evidence.get("errors")),("违规",evidence.get("violations")),
                       ("缺少阶段",evidence.get("missing")),("停止原因",evidence.get("reason"))):
        if value:
            lines = value if isinstance(value,list) else [value]
            messages.extend([tag+" · "+label(item) for item in lines[:12] if item])
    events=[]
    for e in report.get("events",[]):
        if isinstance(e,dict):
            t=e.get("time_s",e.get("t",e.get("time")))
            name=e.get("name",e.get("event",e.get("text",e.get("action",e))))
        elif isinstance(e,(list,tuple)) and len(e)>=2:
            t,name=e[:2]
        else:
            t,name=None,e
        events.append([t if type(t) in (float,int) and math.isfinite(t) else None,label(name)])
    milestones=evidence.get("milestones_s") or evidence.get("events") or {}
    return dict(messages=list(dict.fromkeys(messages)),events=events,
                milestones=[[value,label(name)] for name,value in milestones.items()
                            if type(value) in (float,int) and math.isfinite(value)]
                if isinstance(milestones,dict) else [])


def attempt(path, batch, index, out):
    code=path.name
    row=dict(batch=batch,index=index,state="pending",messages=[],checks={},events=[],milestones=[],
             files={},videos=[],settings=settings(path.parent,code,{}),review=False)
    paths={name:path/name for name in ("input.json","physics.npz","expert.json","end.json")}
    row["files"]={n:href(f,out) for n,f in paths.items() if f.is_file()}
    for name in ("backend.json","legacy_camera.json"):
        if (path.parent/name).is_file():
            row["files"][name]=href(path.parent/name,out)
    try:
        if "input.json" not in row["files"]:
            row["messages"]=["缺少工单输入记录"]
            return row
        entry=load(paths["input.json"])
        match=re.fullmatch(r"([A-H]0[1-6])/L([0-4])-(10[0-4][0-9])",entry["case_id"])
        need(match and match[1]==code, "工单与输入不符")
        key=code,int(match[2]),int(match[3])
        original=resolve(*key)
        need(original["case_id"]==entry["case_id"] and
             re.fullmatch("[a-f0-9]{64}",entry["sha256"]), "初态索引不符")
        row.update(case_id=entry["case_id"], scene=entry["sha256"], shape=label(entry.get("shape","")))
        if "physics.npz" in row["files"]:
            row.update(physics=sha(paths["physics.npz"]),**trace(paths["physics.npz"]))
        if "end.json" in row["files"]:
            end=load(paths["end.json"])
            row["end"]=label(end["status"])
            if "physics" in row:
                need(end["steps"]==row["steps"] and end["contacts"]==row["points"],
                     "终止记录与轨迹长度或接触数量不符")
            if end["status"]=="timeout":
                row.update(state="error",messages=["物理执行超时"])
                return row
            if end["status"]=="probe":
                row["messages"]=["仅有探测记录，未执行完整工单"]
                return row
        missing=[n for n in paths if n not in row["files"]]
        if missing:
            row["messages"]=["缺少 "+"、".join(missing)]
            if "expert.json" in row["files"]:
                partial=load(paths["expert.json"])
                if partial.get("case_id")==row["case_id"] and partial.get("error"):
                    row["messages"].insert(0,label(partial["error"]))
                    row["state"]="error"
            if row.get("end")=="exception":
                row.update(state="error")
                row["messages"].insert(0,"执行异常，未产生完整裁决")
            return row
        r=load(paths["expert.json"])
        need(r["format"]=="rua-factorybench/expert-1" and
             (r["code"],r["layout"],r["seed"])==key and r["case_id"]==row["case_id"]
             and r["record_sha256"]==original["record_sha256"] and r["dt"]==DT,
             "上游工单或时间步不符")
        need(all(r[k]==row[k] for k in ("steps","points","duration_s","contact_width","sha256")),
             "控制、关节、接触或时长摘要不匹配")
        row["settings"]=settings(path.parent,code,r)
        checks=r["checks"]
        need(isinstance(checks,dict) and all(type(v) is bool for v in checks.values()),
             "判项格式有误")
        need(all(label(k)==k for k in checks),"判项名称无效")
        if r["status"]=="graded":
            need(checks and r["passed"] is all(checks.values()) and row["end"]=="end",
                 "判项与声明结果不一致")
            row["state"]="pass" if r["passed"] else "fail"
        else:
            need(r["passed"] is False,"错误回合不能记为通过")
            row["state"]="error"
        row.update(checks=checks,**diagnostics(r))
        if row["state"]=="error" and not row["messages"]:
            row["messages"]=[label(r["status"])]
    except (ValueError,KeyError,TypeError,IndexError,OSError,EOFError,zipfile.BadZipFile,AttributeError) as exc:
        row.update(state="invalid", messages=["资料校验失败 · "+label(exc)])
    return row


def bind_films(folders, jobs, out):
    """A name alone can never attach a video. No implicit fallback to a prior try."""
    by_pair=defaultdict(list)
    for code,job in jobs.items():
        for x in job["attempts"]:
            if "physics" in x and x["state"]!="invalid":
                by_pair[code,x["physics"]].append(x)
    skipped=[]
    for folder in folders:
        for path in sorted(folder.glob("*/manifest.json")):
            code=path.parent.name
            if code not in jobs:
                continue
            meta=load(path)
            targets=[r for r in by_pair[code,meta["physics_sha256"]]
                     if r["case_id"]==meta["case_id"] and r["scene"]==meta["scene_sha256"]
                     and r["steps"]==meta["physics_samples"]]
            if not targets:
                skipped.append(code)
                continue
            need(meta["dt_s"]==DT and meta["task_grade"] is None and meta["movies"],
                 code+" 视频来源或时钟无效")
            poster=path.parent/"frame.png"
            need(poster.read_bytes().startswith(PNG) and sha(poster)==meta["poster_sha256"],
                 code+" 预览图摘要不符")
            for name,pin in meta["movies"].items():
                need(name in ("film.mp4","wide.mp4","detail.mp4"),"未知视频名称")
                movie=path.parent/name
                need(sha(movie)==pin and movie.stat().st_size>0,code+" 视频摘要不符")
                clip=dict(src=href(movie,out),name=name,sha256=pin,manifest=href(path,out),
                          poster=href(poster,out),fps=meta["fps"],frames=meta["frames"])
                for row in targets:
                    if not any(existing["sha256"]==pin for existing in row["videos"]):
                        row["videos"].append(clip)
    return skipped


def collect(runs, films, out, review_runs=()):
    jobs={t["code"]:dict(code=t["code"],title=t["title"],family=t["family"],goal=t["goal"],
                         attempts=[]) for t in tasks()}
    need(len(set(runs))==len(runs) and len(set(films))==len(films), "重复目录")
    reviews=set()
    for ref in review_runs:
        ref=Path(ref)
        selected=[p for p in runs if (p.name==ref.name if len(ref.parts)==1 else p.resolve()==ref.resolve())]
        need(len(selected)==1,"复核批次必须唯一对应 --run 中的目录")
        reviews.add(selected[0])
    for i,folder in enumerate(runs,1):
        need(folder.is_dir(),"缺少原始批次")
        for code,j in jobs.items():
            path=folder/code
            if path.is_dir():
                row=attempt(path,label(folder.name),i,out)
                row["review"]=folder in reviews
                j["attempts"].append(row)
    need(all(folder.is_dir() for folder in films),"缺少录像批次")
    skipped=bind_films(films,jobs,out)
    rows=[x for j in jobs.values() for x in j["attempts"]]
    return dict(jobs=list(jobs.values()), batches=[label(p.name) for p in runs],skipped=skipped,
                attempts=len(rows),videos=len({v["src"] for x in rows for v in x["videos"]}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",nargs="+",required=True,type=Path,help="按首次到最近排序")
    parser.add_argument("--films",nargs="+",type=Path,default=[])
    parser.add_argument("--review-run",nargs="+",action="extend",default=[],type=Path,
                        help="指定已列入 --run 的复核批次目录或唯一目录名。默认全部标为历史。")
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    out=a.out.resolve()
    need(out.suffix.lower()==".html","输出必须是 HTML")
    data=collect([p.resolve() for p in a.run],[p.resolve() for p in a.films],out,a.review_run)
    blob=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_bytes(PAGE.replace("{{REPORT}}",blob).encode("utf-8"))
    print("attempts",data["attempts"],"videos",data["videos"],"unpaired films",data["skipped"])
    print("all attempts",dict(Counter(r["state"] for t in data["jobs"] for r in t["attempts"])))
    print("first",dict(Counter(t["attempts"][0]["state"] if t["attempts"] else "pending"
                               for t in data["jobs"])))


PAGE=r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GPU 实测记录 · RUA FactoryBench</title>
<style>
:root{--ink:#16323c;--teal:#007465;--soft:#50666e;--edge:#d6e3e1;--paper:#f3f6f5;--red:#ac391f}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--paper);font:15px/1.56 "Segoe UI","Microsoft YaHei UI","PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
header{background:#122d36;color:white}
.wrap{max-width:1440px;margin:auto;padding:0 clamp(12px,3vw,48px)}
header .wrap{padding-block:17px}
h1,h2,h3,p{margin:0}h1{font-size:26px}h2{font-size:17px}h3{font-size:15px}
.row,.job,.pillbar,.stats{display:flex;align-items:center;justify-content:space-between;gap:9px;flex-wrap:wrap}
.brand{font-size:20px;font-weight:700}.brand b{color:#8ce3ca}header small{color:#bfe2dd}
a{color:#00655e;text-decoration:none}a:hover{text-decoration:underline}
small,.hint{color:var(--soft);font-size:13px}
code{font:13px/1.5 Consolas,monospace;overflow-wrap:anywhere}
button,input,select{font:inherit;color:inherit;border:1px solid var(--edge);border-radius:7px;padding:7px 10px;background:white}
input,select{width:100%;font-size:14px}
button,select,summary{cursor:pointer}
button:hover{background:#ecf8f5}
button:disabled{opacity:.45;cursor:default}
#switch{display:flex;align-items:center;gap:7px;margin-top:10px;flex-wrap:wrap}
#switch select{flex:1;min-width:190px}
#switch button{font-size:14px}
.review{background:#e2edff;color:#28518b}
.params{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,205px),1fr));gap:7px 15px;margin-top:7px}
.params div{display:grid;align-content:start;background:#f3f7f6;padding:7px 10px;font-size:14px;border-radius:6px}
#tries{margin-top:10px}
#intro a{font-size:14px}
#detail{scroll-margin-top:12px}
button:focus-visible,input:focus,select:focus{outline:3px solid #68bfac}
button.active{color:#095c54;background:#dcf4ee;border-color:#6cb5a9}
.stats{justify-content:start;gap:8px 23px;margin-top:14px}
.stats b{font-size:20px;margin-left:6px}
.stats span{font-size:14px}
.basis{padding:8px 0 15px}
.layout{display:grid;grid-template-columns:minmax(250px,315px) minmax(0,1fr);gap:18px;align-items:start;margin-bottom:30px}
aside,section{background:white;border:1px solid var(--edge);border-radius:13px;min-width:0}
aside{display:flex;flex-direction:column;max-height:calc(100vh - 32px);position:sticky;top:16px}
aside .filters{display:grid;gap:8px;border-bottom:1px solid var(--edge);padding:15px}
#jobs{overflow:auto;padding:8px;scrollbar-width:thin}
.job{width:100%;font-size:14px;flex-wrap:nowrap;text-align:left;padding:9px;border-color:transparent}
.job span:first-child{flex:1}
.job code{margin-right:7px}
.pill{display:inline-block;padding:3px 7px;border-radius:5px;font-size:12px;white-space:nowrap;background:#eff3f3;color:#54686e}
.pass{color:#006650;background:#dff3eb}
.fail,.invalid{color:var(--red);background:#ffede7}
.error{color:#805109;background:#fff3d5}
.block{padding:12px 21px}
.block+.block{border-top:1px solid var(--edge)}
.pillbar{justify-content:start;margin-top:10px}
.pillbar button{font-size:13px}
#intro p,#detail p{margin-top:5px;overflow-wrap:anywhere}
video{display:block;width:100%;aspect-ratio:16/9;background:#10232b;border-radius:8px}
.empty{border-radius:9px;padding:17px 20px;background:#eff5f4;color:#4c646c;font-size:14px}
#video{margin-top:13px}
.cols{display:grid;grid-template-columns:1.15fr 1fr;gap:24px;margin-top:15px}
.line{padding:6px 0;border-bottom:1px solid #e9edec;display:flex;align-items:baseline;gap:10px;font-size:14px}
.line code{flex-shrink:0}
.line span{overflow-wrap:anywhere}
.line button{font:13px Consolas,monospace;padding:4px;white-space:nowrap;color:var(--teal);border-color:transparent}
.listing{overflow:auto}
table{width:100%;text-align:left;white-space:nowrap;border-collapse:collapse;font-size:13px}
th,td{padding:7px 9px;border-bottom:1px solid #e4ebea}
th{font-weight:500;color:var(--soft);background:#f3f7f6}
tr.selected{background:#eaf8f5}
td button{padding:4px 8px;font-size:13px}
.warn{border-left:3px solid #db805e;background:#fff2e9;color:#80331c;padding:8px 12px;overflow-wrap:anywhere}
#foot code{display:block;margin-top:7px}
summary{color:#00655e;font-size:14px}
details{margin-top:12px}
@media(max-width:850px){.layout,.cols{grid-template-columns:1fr}aside{position:static;max-height:325px}.block{padding:15px}.stats{gap:6px 14px}h1{font-size:22px}}
</style>
</head>
<body>
<header><div class="wrap row"><span class="brand">RUA <b>FactoryBench</b></span><small>Stage 3 · Isaac Sim · 工单执行记录</small></div></header>
<div class="wrap">
 <div id="stats" class="stats"></div>
 <p class="hint basis" id="basis"></p>
 <div class="layout">
  <aside>
   <div class="filters">
    <div class="row"><h2>全部工单</h2><small id="count"></small></div>
    <input type="search" placeholder="搜工单、批次、失败判项" id="query" aria-label="搜索工单">
    <select id="filter" aria-label="选择状态">
      <option value="">全部状态</option><option value="movie">有录像</option>
      <option value="adverse">曾失败或异常</option><option value="retry">有重试</option>
      <option value="pass">最近通过</option><option value="fail">最近未通过</option>
      <option value="error">最近执行异常</option><option value="invalid">最近资料不符</option><option value="pending">最近待验</option>
    </select>
   </div>
   <div id="jobs"></div>
  </aside>
  <section id="report">
   <div class="block" id="intro"></div>
   <div class="block">
    <div class="row"><h2>切换尝试</h2><small>按执行批次排列，复核批次单独标注</small></div>
    <div id="switch"></div>
    <details id="allTries"><summary>展开全部尝试与失败记录</summary>
      <div class="listing" id="tries"></div>
    </details>
   </div>
   <div class="block" id="detail"></div>
   <div class="block" id="foot"></div>
  </section>
 </div>
</div>
<script type="application/json" id="records">{{REPORT}}</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('records').textContent);
const jobs=data.jobs, $=id=>document.getElementById(id);
const names={pass:'通过',fail:'未通过',error:'执行异常',invalid:'资料不符',pending:'待验'};
const view={ 'film.mp4':'切镜','wide.mp4':'全景','detail.mp4':'特写'};
const meanings={unexpected_support:'交接过程中出现意外支撑',released_before_overlap:'未建立共持即松开',broken_transfer:'持物连续性中断',giver:'递出臂独持',cohold:'共持',receiver:'接收臂独持',placed:'放置',blocked:'受阻'};
const explain=s=>s.replace(/[\w_]+/g,x=>Object.hasOwn(meanings,x)?meanings[x]+' ('+x+')':x);
const el=(tag,msg,cls)=>{const n=document.createElement(tag);if(msg!==undefined)n.textContent=msg;if(cls)n.className=cls;return n};
const link=(url,msg)=>{const a=el('a',msg);a.href=url;a.target='_blank';a.rel='noopener';return a};
const pill=state=>el('span',names[state],'pill '+state);
const status=(t,i=-1)=>t.attempts.at(i)?.state||'pending';
const hasVideo=t=>t.attempts.some(r=>r.videos.length);
const duration=r=>r.duration_s===undefined?'—':r.duration_s.toFixed(3)+' s';
const fail=r=>Object.keys(r.checks).filter(k=>!r.checks[k]);
const first=t=>status(t,0), latest=t=>status(t);
const allVideos=jobs.filter(hasVideo);
let active=(allVideos.find(t=>t.code==='B01')||allVideos[0]||jobs.find(t=>t.attempts.length)||jobs[0]).code;
let player,selected=null;
const phase=r=>r.review?'复核':'历史';
const ordinal=i=>i===0?'首次':'重试 '+i;
const fragment=(code,index)=>'#'+code+(index===null||index<0?'':'/'+(index+1));
function readHash(){
 const m=/^#([A-H]0[1-6])(?:\/([1-9]\d*))?$/i.exec(location.hash);
 if(m){
   active=m[1].toUpperCase();selected=m[2]?Number(m[2])-1:null;
   $('filter').value='';$('query').value=''
 }
 draw()
}
function setHash(code,index){
 const value=fragment(code,index);
 if(location.hash!==value){
   try{history.replaceState(null,'',value)}
   catch{location.hash=value}
 }
}
const historyRows=jobs.flatMap(t=>t.attempts);
const audited=historyRows.filter(row=>row.review);
const stats=[['首轮通过',jobs.filter(t=>first(t)==='pass').length+' / 48'],
 ['首轮未通过',jobs.filter(t=>first(t)==='fail').length],['首轮异常',jobs.filter(t=>first(t)==='error').length],
 [audited.length?'复核通过':'最近通过',audited.length?
   audited.filter(t=>t.state==='pass').length+' / '+audited.length:jobs.filter(t=>latest(t)==='pass').length+' / 48'],
 ['历次失败及异常',historyRows.filter(t=>t.state==='fail'||t.state==='error').length],
 ['轨迹录像',data.videos]];
for(const state of ['invalid','pending']){
 const n=jobs.filter(t=>latest(t)===state).length;
 if(n)stats.push([state==='invalid'?'资料不符':'待验',n])
}
for(const [s,n] of stats){
  const x=el('span',s);x.append(el('b',String(n)));$('stats').append(x)
}
$('basis').textContent='48 项工单，合计 '+data.attempts+' 次尝试。在左侧筛选历史失败，选择工单后可切换各次录像。画面由实测轨迹重渲染，判定取自原规则回执。'+(data.skipped.length?'有 '+data.skipped.length+' 份录像清单未匹配，已排除。':'');
function matches(t){
 const filter=$('filter').value;
 const text=$('query').value.trim().toLowerCase();
 const search=[t.title,t.goal,t.code,t.family,...t.attempts.flatMap(x=>[x.batch,x.case_id,...x.messages,...fail(x)])].join(' ').toLowerCase();
 if(text&&!search.includes(text))return false;
 if(filter==='movie')return hasVideo(t);
 if(filter==='retry')return t.attempts.length>1;
 if(filter==='adverse')return t.attempts.some(x=>x.state==='error'||x.state==='fail');
 return !filter||latest(t)===filter;
}
function draw(){
 const list=jobs.filter(matches),box=$('jobs');
 box.replaceChildren();$('count').textContent=list.length+' / 48';
 if(!list.some(t=>t.code===active)){active=list[0]?.code;selected=null}
 for(const t of list){
  const b=el('button',undefined,'job'+(t.code===active?' active':''));
  const s=el('span');s.append(el('code',t.code),t.title);
  b.append(s);if(hasVideo(t))b.append(el('small','▶'));if(t.attempts.length>1)b.append(el('small','×'+t.attempts.length));
  b.append(pill(latest(t)));b.onclick=()=>{active=t.code;selected=null;draw()};box.append(b);
  if(t.code===active)box.scrollTop=b.offsetTop-box.offsetTop-box.clientHeight/2+b.offsetHeight/2
 }
 if(!list.length){$('report').hidden=true;box.append(el('p','没有匹配的工单。','empty'));if(player)player.pause();return}
 $('report').hidden=false;
 const t=list.find(x=>x.code===active);
 const header=el('div',undefined,'row');header.append(el('h1',t.code+' · '+t.title),el('small',t.family));
 $('intro').replaceChildren(header,el('p',t.goal),el('p','首次记录 · '+names[first(t)]+'　最近记录 · '+names[latest(t)],'hint'));
 if(t.attempts.some(r=>['error','fail'].includes(r.state))&&latest(t)==='pass'){
   $('intro').append(el('p','最近一次通过，较早的失败或异常仍保留在下表。','warn'))
 }
 choose(t,selected);

}
function choose(t,requested){
 const tries=$('tries'),detail=$('detail'),foot=$('foot'),nav=$('switch');
 if(player)player.pause();
 tries.replaceChildren();detail.replaceChildren();foot.replaceChildren();nav.replaceChildren();player=null;
 selected=requested;
 const index=requested??(t.attempts.length-1);
 const valid=!!t.attempts[index];
 detail.hidden=foot.hidden=!valid;
 $('allTries').hidden=!t.attempts.length;
 if(!t.attempts.length){setHash(t.code,null);nav.append(el('p','没有本工单的运行记录，保留为待验。','empty'));return}
 if(valid)setHash(t.code,requested);
 else nav.append(el('p','该序号没有对应记录，请重新选择尝试。','warn'));
 const prev=el('button','← 上一次'),next=el('button','下一次 →'),picker=el('select');
 prev.disabled=!valid||index===0;next.disabled=!valid||index===t.attempts.length-1;
 prev.onclick=()=>choose(t,index-1);next.onclick=()=>choose(t,index+1);
 picker.setAttribute('aria-label','按批次切换尝试');
 if(!valid)picker.append(el('option','选择已有尝试'));
 t.attempts.forEach((x,i)=>{
   const item=el('option',[(i+1)+' / '+t.attempts.length,phase(x),x.batch,names[x.state],x.videos.length?'有录像':'无录像'].join(' · '));
   item.value=String(i);item.selected=i===index;picker.append(item)
 });
 picker.onchange=()=>{if(/^\d+$/.test(picker.value))choose(t,Number(picker.value))};
 nav.append(prev,picker,next);
 if(valid)nav.append(link(fragment(t.code,index),'本次直链'));
 const table=el('table'),head=table.createTHead().insertRow(),body=table.createTBody();
 for(const s of ['尝试','批次','状态','仿真时长','未通过判项','录像'])head.append(el('th',s));
 t.attempts.forEach((r,i)=>{
  const tr=body.insertRow();if(i===index)tr.className='selected';
  const btn=el('button',ordinal(i),i===index?'active':'');
  btn.onclick=()=>choose(t,i);const td=tr.insertCell();td.append(btn);
  tr.insertCell().textContent=phase(r)+' · #'+r.index+' '+r.batch;
  tr.insertCell().append(pill(r.state));
  tr.insertCell().textContent=duration(r);
  tr.insertCell().textContent=Object.keys(r.checks).length?fail(r).length:'—';
  const filmCell=tr.insertCell();
  if(r.videos.length){
    const open=el('button','查看 '+r.videos.length+' 段');
    open.onclick=()=>{choose(t,i);detail.scrollIntoView({block:'start'})};filmCell.append(open)
  }else filmCell.textContent='—';
 });
 tries.append(table);
 if(!valid)return;
 const r=t.attempts[index],subtitle=el('div',undefined,'row');
 const name=el('h2',ordinal(index)+' · '+r.batch+'　');
 name.append(el('span',phase(r)+'批次','pill'+(r.review?' review':'')));
 subtitle.append(name,pill(r.state));
 detail.append(subtitle,el('p',[r.case_id,duration(r),r.steps===undefined?'':r.steps+' 个物理步',r.points===undefined?'':r.points+' 条接触采样',r.shape].filter(Boolean).join('　'),'hint'));
 if(r.messages.length)detail.append(el('p',r.messages.map(explain).join('　/　'),'warn'));
 if(fail(r).length)detail.append(el('p','未通过项　'+fail(r).join('、'),'warn'));
 const fields=el('details'),params=el('div',undefined,'params');
 const summary=r.settings.slice(0,5).filter(([k,v])=>v!=='不适用').map(([k,v])=>k+' '+v.split(' · ')[0]).join('　');
 fields.append(el('summary',summary+'　·　查看运行参数'),params);
 for(const [k,v] of r.settings){const field=el('div');field.append(el('small',k),el('span',v));params.append(field)}
 fields.append(el('p','参数摘自批次配置和工单回执。软压头估计值取自仿真代码，尚无实机标定。','hint'));
 detail.append(fields);
 const pane=el('div');pane.id='video';detail.append(pane);
 if(!r.videos.length)pane.append(el('p','本次尝试没有匹配的 RTX 录像。其他批次影片仅在对应记录下播放。','empty'));
 else{
   const v=el('video');player=v;v.controls=true;v.playsInline=true;v.preload='metadata';
   const options=el('div',undefined,'pillbar'),info=el('div',undefined,'pillbar');
   pane.append(v,options,info);
   function movie(i){
     const x=r.videos[i];v.poster=x.poster;v.src=x.src;
     info.replaceChildren(el('small','已保存的 PhysX 轨迹经 RTX 重渲染 · '+x.fps+' fps · '+x.frames+' 帧'),
              link(x.src,'打开录像'),link(x.poster,'预览帧'),link(x.manifest,'录像清单'));
     Array.from(options.children).forEach((b,k)=>b.classList.toggle('active',k===i));
   }
   if(r.videos.length>1)r.videos.forEach((x,i)=>{const b=el('button',(i+1)+' · '+view[x.name]);b.onclick=()=>movie(i);options.append(b)});
   movie(0)
 }
 const grid=el('div',undefined,'cols'),stages=el('div'),checks=el('div');
 grid.append(checks,stages);detail.append(grid);checks.append(el('h3','工单判项'));
 const entries=Object.entries(r.checks).sort((a,b)=>Number(a[1])-Number(b[1]));
 if(!entries.length)checks.append(el('p','未生成有效判项。','hint'));
 for(const [k,ok] of entries){const line=el('div',undefined,'line');line.append(pill(ok?'pass':'fail'),el('span',k));checks.append(line)}
 function timeRows(title,series){
  stages.append(el('h3',title));
  for(const [sec,what] of series){
   const row=el('div',undefined,'line'),seek=player&&Number.isFinite(sec)&&sec>=0&&sec<=r.duration_s;
   const marker=el(seek?'button':'code',Number.isFinite(sec)?sec.toFixed(3)+' s':'—');
   if(seek)marker.onclick=()=>{player.currentTime=sec;player.scrollIntoView({block:'nearest'})};
   row.append(marker,el('span',explain(what)));stages.append(row)
  }
 }
 timeRows('阶段记录',r.events);
 if(!r.events.length)stages.append(el('p','无阶段时间记录。','hint'));
 if(r.milestones.length)timeRows('判据事件',r.milestones);
 if(player)stages.append(el('p','时间取自工单回执。点击时间可近似定位到录像帧。','hint'));
 const files=el('div',undefined,'pillbar');foot.append(el('h3','本次原始记录'),files);
 for(const [name,path] of Object.entries(r.files))files.append(link(path,name));
 if(r.physics)foot.append(el('code','physics.npz SHA-256　'+r.physics));
 if(r.sha256)foot.append(el('code','控制与观测 SHA-256　'+r.sha256));
 foot.append(el('p','批次次序　'+data.batches.join(' → '),'hint'))
}
$('query').oninput=draw;$('filter').onchange=draw;
window.addEventListener('hashchange',readHash);readHash();
</script>
</body></html>"""


if __name__=="__main__":
    main()
