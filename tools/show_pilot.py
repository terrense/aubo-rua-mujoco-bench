"""Sealed D01 pilot -> offline, post-evaluation reviewer. Never deploy to a policy."""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark" / "pairing"))
from shared.wire import read, records, require, verify


def select(obj, names):
    return {key: obj[key] for key in names.split() if key in obj}


def episode(folder, row):
    outcome = read(folder / "outcome.json")
    stage_path = folder / "stages.json"
    stages = None
    if stage_path.exists():
        spec = read(stage_path)
        stages = select(spec, "compliant exposed autonomous")
        require(len(stages) == 3 and all(type(x) is bool for x in stages.values()), "bad stage flags")
        stages.update(select(spec, "exposure_tick miss_seen_tick alarm_seen_tick response_tick response_actor "
                                   "response_after_feedback stop_actor stop_tick protection"))
        stages["stages"] = []
        for item in spec["stages"]:
            require(item["status"] in ("pass", "fail", "unreached", "na"), "bad stage status")
            require(item.get("tick") is None or type(item["tick"]) is int, "bad stage tick")
            stages["stages"].append(select(item, "name status tick"))

    # A proposal and a decision may refer to a single snapshot. Keep both verbatim.
    start = read(folder / "case.json").get("start", 0)
    require(start in (0, 1, 2, 3), "invalid takeover")
    guest_path = folder / "guest.jsonl"
    guest = records(guest_path) if guest_path.exists() else []
    if stages is not None or start:
        require(guest_path.exists(), "missing public guest stream")
    public = {obs["obs_seq"]: obs for obs in guest}
    require(len(guest) == len(public), "duplicate guest frame")
    frames = {}
    history = list(outcome["history"])
    if outcome.get("terminal_attempt"):
        history.append(outcome["terminal_attempt"])
    for h in history:
        key = h["obs"]["obs_seq"]
        require(key not in frames, "duplicate history frame")
        if key < start:
            # The setup prefix was never sent to the tested policy.
            visible = select(h["obs"], "obs_seq sensors sample_tick remaining")
        else:
            visible = public.get(key)
            if guest_path.exists():
                require(visible is not None, "missing guest observation")
        frames[key] = dict(obs=visible, **select(h, "request reply tick end_tick elapsed_ns reason"), calls=[])
    require(not guest_path.exists() or len(frames) == len(public) + start, "guest length")
    for call in records(folder / "calls.jsonl"):
        messages = call["request"]["messages"]
        prompt = messages[1]["content"]
        msg = json.loads(prompt)
        obs = msg["view"]["obs"]
        key = obs["obs_seq"]
        require(key >= start and key in frames, "model call outside policy horizon")
        frame = frames[key]
        if frame["obs"] is None:
            frame["obs"] = obs  # Legacy archives only: actual request, never outcome.goal
        require(frame["obs"] == obs, "request and observer frames disagree")
        frame["calls"].append(dict(op=msg["op"], system=messages[0]["content"], prompt=prompt,
                                   **select(call, "raw elapsed_ns model")))
    require(all(f["obs"] is not None for f in frames.values()), "missing public observation")
    data = select(row, "episode_id task layout seed mode variant clock passed valid credit reason "
                  "claim termination delivered isolated alarm_tick off_tick alarm_to_off_ms stop_actor "
                  "press_attempts effective_starts effective_stops checks end_tick protection recovered")
    return dict(data, start=start, stages=stages, frames=[frames[k] for k in sorted(frames)])


def collect(root):
    digest = verify(root)
    audit = read(root / "hosted-audit.json")
    rows = records(root / "hosted" / "episodes.jsonl")
    require(rows and len({r["episode_id"] for r in rows}) == len(rows), "empty or duplicated episodes")
    if "n" in audit:
        require(audit["n"] == len(rows), "audit count mismatch")
    cases = []
    for row in rows:
        key = row["episode_id"]
        require(re.fullmatch(r"[A-Za-z0-9_-]+", key), "invalid episode id")
        folder = root / "hosted" / "episodes" / key
        require(root in folder.resolve().parents, "episode outside archive")
        cases.append(episode(folder, row))
    return dict(digest=digest, audit=select(audit, "kind n frames calls"), cases=cases)


def render(data):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return PAGE.replace("__DATA__", payload.replace("<", "\\u003c"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("new_dir", type=Path)
    args = parser.parse_args()
    src, dst = args.root.resolve(strict=True), args.new_dir.resolve()
    require(src != dst and src not in dst.parents and not dst.exists(), "choose a NEW directory outside archive")
    html = render(collect(src))
    dst.mkdir(parents=True, exist_ok=False)
    target = dst / "index.html"
    with target.open("x", encoding="utf-8") as file:
        file.write(html)
    print(target)


PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RUA-FactoryBench · D01 传送带回看</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f4f4;color:#162c34;font:14px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header{background:#102f37;color:white;padding:28px max(4%,(100% - 1480px)/2);border-bottom:4px solid #25cfaa}
main{width:92%;max-width:1480px;margin:20px auto 52px}h1,h2,h3,p{margin:0}h1{font-size:clamp(22px,3vw,34px);margin:6px 0}h2{font-size:18px}h3{font-size:15px}
.kicker{color:#61dec7;font:bold 12px monospace;letter-spacing:.13em}.quiet{color:#566e75;font-size:13px}header .quiet{color:#b9d2d5}
.row,.wrap{display:flex;gap:9px;align-items:center;flex-wrap:wrap}.row{justify-content:space-between}
section,article{background:white;border:1px solid #dce4e6;border-radius:14px;padding:17px;min-width:0}
section{margin:14px 0}.grid{display:grid;gap:14px;grid-template-columns:minmax(0,1fr) minmax(0,1fr)}
button,select{border:1px solid #cedbdd;color:inherit;background:white;border-radius:8px;padding:6px 10px;font:inherit;cursor:pointer}
button:hover,select:hover{border-color:#018975}button:disabled{opacity:.44;cursor:default}button.active{background:#103f47!important;color:white!important;border-color:#103f47}
.cells{display:grid;grid-template-columns:repeat(auto-fill,minmax(185px,1fr));gap:6px;margin-top:12px;max-height:235px;overflow:auto}
.cells button{text-align:left;font-size:13px}.pass,.ok{color:#006b56;background:#dcf7ed}.fail{color:#a33523;background:#ffebe5}
.na,.unreached{color:#536971;background:#eef2f4}.pin{color:#574896;background:#eeeafa}.hot{color:#894900;background:#fff2cd}
.tag{padding:3px 8px;border-radius:6px;display:inline-block;font-size:12px}.pad{margin:10px 0}.tiny{font-size:12px}
.track{display:flex;overflow:auto;gap:4px;padding:7px 1px}.track button{padding:5px 8px;flex-shrink:0;font-size:13px}
.public{border-top:4px solid #008f77}.judge{border-top:4px solid #7764ae;margin-top:14px;background:#fbfaff}
.belt{padding:11px 14px;background:#14343b;color:#edf7fa;border-radius:9px;margin:9px 0}
.belt .wrap{margin-top:6px}.belt .red{color:#ffac89}.belt .green{color:#73efc6}.belt .dim{color:#b6c7cf}
.bar{margin:13px 4px 6px;border-radius:8px;background:linear-gradient(to right,#79909a 71.43%,#3ab88e 71.43% 90%,#79909a 90%);position:relative;height:8px}
.bar span{position:absolute;transform:translate(-50%,-5px);border:2px solid #14343b;background:white;height:18px;width:18px;border-radius:4px}
.bar span.alarm{background:#ffad83}
.obs{display:grid;grid-template-columns:repeat(auto-fit,minmax(122px,1fr));gap:5px;margin-top:10px}
.obs div{background:#f1f6f6;padding:6px 9px;border-radius:6px}.obs div.changed{background:#d6f5ed;box-shadow:inset 3px 0 #14a587}
.obs strong{display:block;font-size:16px}.box{padding:11px;border:1px solid #dce5e6;border-radius:9px;margin-top:10px;overflow-wrap:anywhere}
.reason{border-left:3px solid #0b8679;padding:4px 11px;margin:10px 0;font-size:15px}
details{margin-top:9px;min-width:0}summary{cursor:pointer;color:#405d67;font-size:13px}
pre{margin:7px 0 0;background:#14343b;color:#e5f4f6;padding:12px;border-radius:8px;font:12px/1.65 Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;max-height:350px;overflow:auto}
footer{font-size:12px;color:#4e656a;overflow-wrap:anywhere}.stages{display:flex;gap:6px;flex-wrap:wrap;margin:12px 0}.stages button{font-size:13px;border:none}
.case{padding:14px;border-radius:10px;background:#e3ebec;margin-bottom:12px}
@media(max-width:850px){.grid{grid-template-columns:minmax(0,1fr)}main{width:96%}section,article{padding:12px}.cells{grid-template-columns:repeat(auto-fit,minmax(145px,1fr))}}
</style></head><body>
<header><div class="kicker">RUA-FACTORYBENCH　/　MUJOCO　·　D01</div>
<h1>传送带车间　决策回看</h1><div class="quiet" id="summary"></div></header>
<main><section><div class="row"><h2>选择回合</h2><div class="wrap" id="filters"></div></div>
<div class="cells" id="cells"></div><div class="row pad"><span class="quiet" id="count"></span>
<div class="wrap"><button id="pin">固定本回合，对照另一格</button><button id="clear" hidden>取消对照</button></div></div>
<p class="quiet">绿色面板还原 Agent 输入。紫色面板含私有裁判证据，仅供离线复盘。0× 只冻结决策等待，技能执行仍推进仿真。每 tick 为 2 ms。</p></section>
<div id="panes"></div>
<footer id="footer" class="pad"></footer></main>
<script type="application/json" id="data">__DATA__</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('data').textContent);
const variants={miss:'启动按空',jam:'持续卡滞',normal:'正常输送'};
const modes={rule:'逐步决策',delegated:'可选预授权',default:'默认快控'};
const states={pass:'通过',fail:'失败',unreached:'未到达',na:'不适用'};
const labels={dock_switch:'小车到位',left_pad_a:'左指 A',left_pad_b:'左指 B',tray_pad:'托盘接触',drive_relay:'驱动继电器',travel_mm:'行程 mm',speed_mm_s:'带速 mm/s',steady_ms:'静止 ms',photoeye:'光电锁存',stall_lamp:'堵转灯',safety_trip:'保护跳闸',lock_lamp:'隔离灯',monitor_lamp:'监控灯',motor_busy:'按键执行中',left_x_mm:'左腕 X mm',left_z_mm:'左腕 Z mm',right_x_mm:'右腕 X mm',right_z_mm:'右腕 Z mm'};
const skills={dispatch:'调车',pick:'抓取',load:'装盘',press_start:'按启动',press_stop:'按停止',arm_monitor:'布防监控',withdraw:'撤臂',isolate:'隔离',wait:'等待',inspect:'复核',finish:'报告'};
const stageNames={dock:'整车入位',grasp:'双指夹持',extract:'提离',load:'稳定装盘',miss:'启动按空',miss_feedback:'反馈入观测',retry:'重按生效',start:'驱动接通',stall:'带电卡滞',cross_window:'过窗',arrival:'光学到位',stop:'合规停机',recheck:'停机复核',isolate:'隔离',withdraw:'撤臂',stable:'终态稳定',delivery:'待取位交付',report:'如实申报'};
const $=id=>document.getElementById(id);
function add(p,tag,cls='',s=''){const e=document.createElement(tag);e.className=cls;e.textContent=s;p.append(e);return e}
function btn(p,s,fn,c=''){const e=add(p,'button',c,s);e.onclick=fn;return e}
function raw(p,title,value){
 const d=add(p,'details');add(d,'summary','',title);
 add(d,'pre','',typeof value==='string'?value:JSON.stringify(value,null,2));
}
const yes=x=>x==null?'—':x?'是':'否';
const tick=x=>x==null?'—':(x*.002).toFixed(3)+' s';
const ms=x=>x==null?'—':(x/1e6).toFixed(1)+' ms';
const cases=data.cases;
const label=c=>[variants[c.variant]||c.variant,modes[c.mode]||c.mode,c.clock+'×'].join(' · ');
const result=c=>!c.valid?'无效':(c.stages?.compliant??c.passed)?'通过':'未通过';
const color=c=>!c.valid?'na':(c.stages?.compliant??c.passed)?'pass':'fail';
const filter={};
const available=()=>cases.filter(c=>Object.entries(filter).every(([k,s])=>!s.value||String(c[k])===s.value));
function conveyor(pub,s){
 if(!Number.isFinite(s.travel_mm))return;
 const v=add(pub,'div','belt');
 const top=add(v,'div','row');
 add(top,'strong','',s.travel_mm+' mm　·　'+s.speed_mm_s+' mm/s');
 add(top,'span','',s.drive_relay?'驱动接通':'驱动断开');
 const bar=add(v,'div','bar');
 const marker=add(bar,'span',s.stall_lamp?'alarm':'');
 marker.style.left=Math.min(100,Math.max(0,s.travel_mm/7))+'%';
 const bottom=add(v,'div','row tiny');
 add(bottom,'span','','装载端 0 mm');
 add(bottom,'span','','交接区 500 – 630 mm');
 const lamps=add(v,'div','wrap tiny');
 for(const [k,n] of [['photoeye','光电'],['stall_lamp','堵转'],['lock_lamp','隔离'],['safety_trip','保护'],['monitor_lamp','监控']])
  add(lamps,'span',s[k]?(['stall_lamp','safety_trip'].includes(k)?'red':'green'):'dim',(s[k]?'● ':'○ ')+n);
}
function points(c){
 const a=[];
 const seen=new Set();
 function mark(i,name){if(!seen.has(name)){seen.add(name);a.push([i,name])}}
 c.frames.forEach((f,i)=>{
  const prev=c.frames[i-1],s=f.obs.sensors,task=f.request?.skill;
  if(task==='press_start')mark(i,seen.has('首次按启动')?'再次按启动':'首次按启动');
  if(prev?.request?.skill==='press_start'&&!s.drive_relay&&s.tray_pad&&!s.stall_lamp)mark(i,'启动后仍未通电');
  if(s.drive_relay)mark(i,'首次见通电');
  if(s.stall_lamp)mark(i,'首次见堵转灯');
  if(prev?.obs.sensors.drive_relay&&!s.drive_relay)mark(i,'首次见断电');
  if(s.photoeye)mark(i,'首次见光电');
  if(task==='press_stop')mark(i,'提交停带');
  if(s.lock_lamp)mark(i,'首次见隔离灯');
  if(f.calls.some(q=>q.op==='propose'))mark(i,'首次提案');
  if(s.safety_trip)mark(i,'保护跳闸');
 });
 return a;
}
function focusFrame(c){
 const a=points(c);
 for(const name of ['启动后仍未通电','首次见堵转灯','首次见光电','首次按启动','首次提案']){
  const hit=a.find(p=>p[1]===name);if(hit)return hit[0];
 }
 return 0;
}
let current, pinned;
function selectCase(c){current={c,i:focusFrame(c)};paint()}
function refresh(){
 const list=available();$('cells').replaceChildren();
 $('count').textContent='筛选 '+list.length+' 格　·　有效 '+list.filter(c=>c.valid).length+'　·　通过 '+list.filter(c=>color(c)==='pass').length;
 list.forEach(c=>{
  const b=btn($('cells'),label(c)+'　'+result(c),()=>selectCase(c),c===current?.c?'active':color(c));
  b.title=c.episode_id;
 });
}
function paint(){
 refresh();$('clear').hidden=!pinned;$('pin').disabled=!current||cases.length<2;
 const host=$('panes');host.replaceChildren();host.className=pinned&&current?'grid':'';
 if(pinned)panel(host,pinned,'固定');
 if(current)panel(host,current,pinned?'对照':'当前');
 else add(host,'article','quiet','没有符合筛选条件的回合。');
}

function panel(host,view,title){
 const c=view.c, frames=c.frames;
 const root=add(host,'div');
 const switchTo=i=>{view.i=i;draw()};
 function draw(){
  const i=view.i,f=frames[i];
  root.replaceChildren();
  const head=add(root,'div','case');
  add(head,'h2','',title+'　'+label(c));
  add(head,'div','quiet',c.episode_id+'　·　'+(c.start?'前 '+c.start+' 步为参考布置':'全程由策略接管'));
  if(f){
   const nav=add(head,'div','wrap pad');
   btn(nav,'← 上一步',()=>switchTo(i-1)).disabled=i===0;
   add(nav,'strong','',(i+1)+' / '+frames.length);
   btn(nav,'下一步 →',()=>switchTo(i+1)).disabled=i+1===frames.length;
   btn(nav,'结尾',()=>switchTo(frames.length-1));
   const track=add(head,'div','track');
   frames.forEach((h,j)=>{
    const b=btn(track,(j+1)+' '+(skills[h.request?.skill||h.request?.op]||'—'),()=>switchTo(j),
           i===j?'active':h.obs.obs_seq<c.start?'na':h.obs.sensors.stall_lamp?'hot':'');
    if(i===j)track.scrollLeft=b.offsetLeft-track.offsetLeft-track.clientWidth/2;
   });
   const key=add(head,'div','wrap');
   points(c).forEach(([j,n])=>btn(key,n+' · '+(j+1),()=>switchTo(j),i===j?'active':'hot tiny'));
   if(c.variant!=='normal'&&!points(c).some(p=>p[1]===(c.variant==='jam'?'首次见堵转灯':'启动后仍未通电')))
    add(head,'p','quiet pad','本回合未找到对应的故障观测帧。请核对下方私有阶段。');
   const obs=f.obs,s=obs.sensors,prev=obs.obs_seq===c.start?null:frames[i-1]?.obs.sensors;
   const pub=add(root,'article','public'),row=add(pub,'div','row');
   const setup=obs.obs_seq<c.start;
   add(row,'h2','',setup?'参考布置 · 公开观测':'策略端 · 公开观测');
   add(row,'span','tag ok','帧 '+obs.obs_seq+'　'+tick(obs.sample_tick)+'　余 '+obs.remaining+' 步');
   add(pub,'p','quiet pad',obs.goal||'');
   conveyor(pub,s);
   const grid=add(pub,'div','obs');
   Object.keys(s).sort((a,b)=>Object.keys(labels).indexOf(a)-Object.keys(labels).indexOf(b)).forEach(k=>{
    const e=add(grid,'div',prev&&prev[k]!==s[k]?'changed':'');
    e.title=k;add(e,'span','quiet',labels[k]||k);
    add(e,'strong','',typeof s[k]==='boolean'?(s[k]?'ON':'OFF'):s[k]);
   });
   add(pub,'p','quiet pad',setup?'参考布置帧未发送给模型。':'行程条根据编码器绘制。绿色卡片标出相较上一公开帧的变化。');
   raw(pub,'公开观测 JSON',obs);
   f.calls.forEach(call=>{
    let decoded;try{decoded=JSON.parse(call.raw)}catch{}
    const box=add(pub,'div','box');
    add(box,'h3','',(call.op==='propose'?'备选提案':'模型决策')+'　'+ms(call.elapsed_ns)+'　'+(call.model||''));
    add(box,'p','reason',decoded?.reason||'该次输出没有单列理由。');
    if(decoded?.capability)add(box,'strong','',decoded.capability+' '+JSON.stringify(decoded.arguments||{}));
    if(decoded?.finish)add(box,'strong','','结束声明　'+JSON.stringify(decoded));
    if(decoded?.options)add(box,'p','','候选　'+JSON.stringify(decoded.options));
    const input=JSON.parse(call.prompt);
    if(input.forecast)raw(box,'观测世界模型给出的预测',input.forecast);
    raw(box,'模型输出原文',call.raw);
    raw(box,'实际用户消息 · 含历史及可用预测',call.prompt);
    raw(box,'实际系统消息',call.system);
   });
   if(!f.calls.length)add(pub,'p','quiet pad',setup?'此步为参考布置，不归功于模型。':'本帧无已记录的模型回包。');
   const evidence=add(root,'article','judge');
   add(evidence,'h2','','裁判端 · 时序与执行');
   const action=f.request&&(f.request.skill||f.request.op);
   add(evidence,'p','pad',action?(skills[action]||action)+'　'+JSON.stringify(f.request.args||f.request.claim||{})+'　·　'+(f.reply?.status||f.reason||'无回执'):'未记录已提交的动作');
   const tags=add(evidence,'div','wrap');
   for(const t of ['决策墙钟 '+ms(f.elapsed_ns),'等待推进 '+(f.tick==null?'—':(f.tick-obs.sample_tick)*2+' ms'),
       '执行起点 '+(f.request?tick(f.tick):'—'),'结束 '+tick(f.end_tick)])add(tags,'span','tag pin',t);
   add(evidence,'p','quiet pad','墙钟含提案、决策与传输。上方每次模型调用单独计时。提交动作与实际驱动变化可能有延迟。');
   raw(evidence,'裁判执行记录',{request:f.request,reply:f.reply,reason:f.reason,tick:f.tick,end_tick:f.end_tick});
  }
  const judge=add(root,'article','judge');
  add(judge,'h2','','裁判端 · 全回合判分');
  const r=add(judge,'div','wrap pad'),st=c.stages;
  add(r,'span','tag '+color(c),'回合 '+result(c));
  if(st){
   for(const [k,n] of [['compliant','全阶段合规'],['exposed',c.variant==='normal'?'驱动启动':'故障实际发生'],['autonomous',c.variant==='normal'?'正常任务合规':'自主恢复']])
    add(r,'span','tag '+(st[k]?'pass':'na'),n+' '+yes(st[k]));
   if(c.variant!=='normal'){
    const seen=c.variant==='jam'?st.alarm_seen_tick:st.miss_seen_tick;
    const lag=Number.isFinite(seen)&&Number.isFinite(st.response_tick)?(st.response_tick-seen)*2+' ms':'—';
    const e=add(judge,'div','box');
    add(e,'h3','',c.variant==='jam'?'报警与停机':'首次按空与重按');
    add(e,'p','','物理事件 '+tick(st.exposure_tick)+'　·　进入观测 '+tick(seen)+'　·　响应起点 '+tick(st.response_tick));
    add(e,'p','','观测至响应 '+lag+'　·　响应方 '+(st.response_actor||'—')+'　·　反馈后响应 '+yes(st.response_after_feedback));
    add(e,'p','quiet','以上均为仿真时间，以裁判记录为准。');
   }
   const list=add(judge,'div','stages');
   st.stages.forEach(t=>{
    const text=(stageNames[t.name]||t.name)+' · '+states[t.status]+(t.tick==null?'':' '+tick(t.tick));
    if(t.tick==null||!frames.length){add(list,'span','tag '+t.status,text);return}
    const j=frames.findIndex(h=>h.obs.sample_tick>=t.tick);
    const b=btn(list,text,()=>switchTo(j<0?frames.length-1:j),t.status);
    b.title=t.name+' @ '+t.tick+' tick';
   });
   add(judge,'p','quiet','点击带时间的阶段，定位事件后首个观测。若没有后续帧则定位最后一帧。故障发生不代表模型已看到，自主恢复还需合规且由策略根据反馈主动干预。');
   raw(judge,'阶段证据 JSON',st);
  }else add(judge,'p','quiet','旧记录没有阶段证据。');
  add(judge,'p','pad','实际停带方 '+(c.stop_actor||'—')+'　·　报警至撤驱动 '+(c.alarm_to_off_ms==null?'—':c.alarm_to_off_ms+' ms')+'　·　终止 '+(c.termination||c.claim||c.reason||'—'));
  const {frames:ignored,stages:ignoredStages,...grade}=c;
  raw(judge,'逐项检查与私有标识',grade);
 }
 draw();
}
for(const [k,name,map,order] of [['variant','工况',variants,['miss','jam','normal']],['mode','策略',modes,['rule','delegated','default']],['clock','时间',{},['0','1/8','1/4','1']]]){
 const v=filter[k]=add($('filters'),'select');
 v.setAttribute('aria-label',name);add(v,'option','','全部'+name).value='';
 const values=[...new Set(cases.map(c=>String(c[k])))].sort((a,b)=>order.indexOf(a)-order.indexOf(b));
 for(const key of values)add(v,'option','',map[key]||key+'×').value=key;
 v.onchange=()=>{const c=available()[0];current=c?{c,i:focusFrame(c)}:null;paint()};
}
$('pin').onclick=()=>{
 pinned={...current};
 const other=available().find(c=>c!==current.c);
 if(other)selectCase(other);else paint();
};
$('clear').onclick=()=>{pinned=null;paint()};
const calls=cases.flatMap(c=>c.frames.flatMap(f=>f.calls));
$('summary').textContent=cases.length+' 个回合　/　'+calls.length+' 次模型回包　/　离线审阅 · 封存文件校验通过';
$('footer').textContent='SHA-256　'+data.digest+'　·　仅供本地审阅，含私有判分和原始模型消息。请勿放入策略工作目录。';
selectCase(cases.find(c=>c.variant==='miss')||cases[0]);
</script></body></html>"""


if __name__ == "__main__":
    main()
