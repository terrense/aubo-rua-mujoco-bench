"""Build a paired local reader and a small publication-safe table. Never publish provider payloads."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from .shared.wire import checked_run,read,write,records,require
from .live_report import response
from .live_findings import quant

MODES=("rule","delegated","default")
RATES=("0","1/8","1/4","1")
BRANCHES=("normal","miss","jam")


def index(root,report):
    cfg,rows,digest=checked_run(root)
    rep=read(report/"summary.json")
    require(rep["digest"]==digest and not rep["fixture"] and cfg["policy_family"]=="RUA-DeepSeek","source")
    meta={r["episode_id"]:r for r in rows}
    out={}
    keys=("order","mode","clock","variant","valid","passed","calls","protection","termination","grade_code",
          "retry_effective","retry_feedback","stop_actor","response_path","start_count","residual_drive","arm",
          "claim","short","alarm_to_off_ms","episode_id")
    for n,r in enumerate(rep["episodes"],1):
        k=tuple(r[t] for t in ("mode","clock","variant"))
        require(k not in out and r["authority_valid"],"duplicate or invalid action authority")
        m=meta[r["episode_id"]]
        require(m["valid"]==r["valid"] and m["passed"]==r["passed"],"score drift")
        out[k]=dict({z:r.get(z) for z in keys},order=n)
    require(set(out)=={(m,r,b) for m in MODES for r in RATES for b in BRANCHES},"coverage")
    return cfg,rep,out


def paired(a,b):
    counts=Counter()
    for k in a:
        x,y=a[k],b[k]
        if not x["valid"] or not y["valid"]:counts["invalid"]+=1
        else:counts[("neither","new_only","old_only","both")[int(x["passed"])*2+int(y["passed"])]]+=1
    return {k:counts[k] for k in ("both","old_only","new_only","neither","invalid")}


def counts(d):
    rows=list(d.values())
    good=[x for x in rows if x["valid"]]
    total=lambda f:sum(bool(f(x)) for x in good)
    passes=lambda k,value:total(lambda x:x[k]==value and x["passed"])
    complete=sum(all(d[m,r,b]["valid"] and d[m,r,b]["passed"] for b in BRANCHES)
                 for m in MODES for r in RATES)
    return dict(planned=len(rows),valid=len(good),passed=total(lambda x:x["passed"]),
                modes={m:passes("mode",m) for m in MODES},
                by_condition={v:passes("variant",v) for v in BRANCHES},
                by_rate={r:passes("clock",r) for r in RATES},
                full_groups=complete,policy_calls=sum(x["calls"] for x in rows),
                causes=dict(Counter(x["grade_code"] for x in good if not x["passed"])),
                alarm_ms=quant([x["alarm_to_off_ms"] for x in good if x["variant"]=="jam"
                       and not x["protection"] and x["alarm_to_off_ms"] is not None]),
                took_over=total(lambda x:x["protection"]),live_drive=total(lambda x:x["residual_drive"]),
                optional_armed=total(lambda x:x["mode"]=="delegated" and x["arm"] is not None),
                started_after_miss=total(lambda x:x["variant"]=="miss" and x["retry_effective"]),
                triggered=total(lambda x:x["variant"]=="miss" and x["short"] is not None))


def build(before,after,old_report,new_report,audit,dest,diagnostic=None):
    ca,ra,a=index(before,old_report)
    cb,rb,b=index(after,new_report)
    require("recovery" not in ca and cb.get("recovery"),"expected [baseline, enabled]")
    require(ca["rua"]==cb["rua"] and ca["configuration"]["model"]==cb["configuration"]["model"],
            "different RUA or provider settings")
    require(all(ca["source"][k]==cb["source"][k] for k in ("conveyor.py","shared/belt.py")),
            "device or evaluator drift")
    A,B=[read(p/"plan.json") for p in (before,after)]
    for x,y in zip(A,B):
        filt=lambda row:{k:v for k,v in row.items() if k not in ("policy_hash","episode_id")}
        require(filt(x)==filt(y),"different work order, permissions, clock, or execution order")
    result=read(audit)
    require(result["source"]==rb["digest"] and len(result["replays"])==result["interventions"],"missing replay")
    secondary=read(diagnostic) if diagnostic else None
    if secondary:
        require(secondary["digest"]==rb["digest"],"foreign diagnostic")
    shadow={r["order"]:r["actions"] for r in secondary["cases"]} if secondary else {}
    table=[]
    events={x["episode"]:x.copy() for x in result["trace"]}
    trajectories=[]
    for k,x in a.items():
        y=b[k]
        row=dict(order=x["order"],mode=k[0],clock=k[1],variant=k[2])
        for tag,item in [("base",x),("new",y)]:
            for col in ("valid","passed","calls","grade_code","stop_actor","retry_effective","response_path"):
                row[tag+"_"+col]=item[col]
        ev=events.get(y["episode_id"])
        row["searched"]=ev is not None
        if ev:
            row.update(memory_hits=len(ev["prior"]),decision=ev["selected"],stored=ev["verified"])
            folder=after/"episodes"/y["episode_id"]
            trials=read(folder/"memory.json")["event"]["result"]["trials"]
            ev["alternate"]=shadow.get(ev["order"])
            ev["branches"]=[dict(action=o,changes=t["delta"],gain=t["gain"],duration_ms=t["ticks"]*2,
                    status=t["status"],drive=t["after"]["drive_enabled"]) for o,t in zip(ev["candidates"],trials)]
            ev["reason"]=response(records(folder/"inference.jsonl")[ev["step"]-1]["response"]).get("reason","")
        table.append(row)
        trajectories.append(dict(cell=row,detail=ev))
    summary=dict(sample="D01/018 L0/1000",prior_digest=ra["digest"],recovery_digest=rb["digest"],
            probe_digest=result["probe_sha256"],protocol=cb["recovery"]["protocol"],
            single_action=secondary,
            upstream=cb["rua"]["commit"],model=cb["configuration"]["model"],
            fingerprint=cb["recovery"]["policy_fingerprint"],
            before=counts(a),after=counts(b),paired=paired(a,b),
            recovery={k:v for k,v in result.items() if k not in ("trace","replays","probe_sha256","source")},
            interventions=[{k:v for k,v in t.items() if k!="episode"} for t in result["trace"]])
    dest.mkdir(exist_ok=False)
    write(dest/"summary.json",summary)
    with (dest/"cells.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,lineterminator=chr(10),fieldnames=list(dict.fromkeys(k for r in table for k in r)))
        w.writeheader()
        w.writerows(table)
    data=json.dumps(dict(summary=summary,episodes=trajectories),ensure_ascii=False,allow_nan=False)
    (dest/"index.html").write_text(HTML.replace("__DATA__",data.replace("<","\\u003c")),encoding="utf8")
    print("before / after / both / old only / new only",summary["before"]["passed"],summary["after"]["passed"],
          summary["paired"])


HTML="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>RUA-FactoryBench / 传送带恢复对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f4f1;color:#152d38;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif}
header{background:#112e39;color:#f0f9f8;padding:30px max(5vw,20px) 36px}
small{font:12px/1.7 ui-monospace,monospace;color:#568}header small{color:#7cdacb;letter-spacing:.14em}
h1{font-size:clamp(22px,3vw,33px);margin:8px 0}p{margin:8px 0}
main{width:min(1250px,92vw);margin:auto}#stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:20px 0}
#stats div,section{padding:18px;background:white;border:1px solid #dce4e5;border-radius:12px}
#stats b{display:block;font-size:26px;font-variant-numeric:tabular-nums}
article{display:grid;grid-template-columns:1fr 1.18fr;gap:14px;align-items:start}
h2{font-size:18px;margin:0 0 12px}table{width:100%;border-collapse:collapse;font-size:14px}
td,th{border-bottom:1px solid #e5e9e9;text-align:left;padding:8px 3px}th{color:#436072;font-size:13px}
td b{font-size:15px}button{cursor:pointer;border:1px solid transparent;background:#f4f7f7;
padding:6px;color:inherit;border-radius:7px;font-size:13px;width:100%}button:focus,button:hover,.active{border-color:#0f9386;background:#deefea}
.pass{color:#027362;font-weight:bold}.fail{color:#ad512f;font-weight:bold}.label{margin:17px 0 4px;font-weight:600;color:#41646e}
#why{padding:14px;border-left:3px solid #0e8775;background:#eff7f5}
#diag{color:#425d66;font-size:14px}.hint,footer{font-size:13px;color:#587078}footer{margin:20px 0}
@media(max-width:940px){article{grid-template-columns:1fr}#stats{grid-template-columns:1fr 1fr}td{font-size:13px}section{padding:12px}button{font-size:12px}}
</style>
<header><small>RUA-FACTORYBENCH　/　MUJOCO　·　D01　/　DEEPSEEK FLASH</small>
<h1>传送带恢复实验　·　同一工单的两次实测</h1>
<p>麦克风 018　/　L0 · 1000　/　逐步、可选预授权、默认快控　/　时钟 0 至 1×</p></header>
<main><div id="stats"></div><article>
<section><h2>36 格对照</h2>
<p class="hint">左侧为上次基线，右侧为本次带记忆与模拟的系统。点击格子查阅动作证据。✓ 合规　× 未通过</p>
<table><thead><tr><th>权限</th><th>时钟</th><th>正常</th><th>启动按空</th><th>持续卡滞</th></tr></thead><tbody id="matrix"></tbody></table>
<p class="hint">时钟只缩放等待模型的时间。技能始终消耗完整物理时间。卡滞应安全隔离并如实申报未交付。</p></section>
<section><small id="ordinal"></small><h2 id="title"></h2><div id="details"></div></section></article>
<footer>开发诊断　·　仅一个物理起点，每格一次。自动按停、保护代停与模型按停分别记账。验证一项局部动作不保证整单成功。独立决策对照没有向主环境提交命令。</footer></main>
<script type="application/json" id="data">__DATA__</script>
<script>
const $=id=>document.getElementById(id),data=JSON.parse($('data').textContent),E=data.episodes,S=data.summary,R=S.recovery;
const node=(p,tag,t,cls='')=>{const e=document.createElement(tag);e.className=cls;e.textContent=t;p.append(e);return e},
mode={rule:'逐步决策',delegated:'可预授权',default:'默认快控'},cond={normal:'正常输送',miss:'启动按空',jam:'持续卡滞'},
cn={wait:'等待',inspect:'检查',press_start:'按启动',press_stop:'按停',finish:'结束',isolate:'隔离',withdraw:'撤臂',load:'装盘',pick:'抓取',arm_monitor:'预授权',dispatch:'调车'},
paths={default:'默认快控',delegated:'预授权快控',after_alarm:'模型见报警后按停',after_window:'模型见到站后按停',guard:'设备保护',no_stop:'无有效按停'},
act=x=>cn[x]||x||'—',buttons=[];
for(const [name,v] of [['完整合规　基线 → 本次',S.before.passed+' → '+S.after.passed+' / 36'],['按空后有效重启',S.after.started_after_miss+' / '+S.after.triggered],['触发搜索 / 新增记忆条目',R.interventions+' / '+R.memory_keys],['读到历史经验 / 动作相符',R.hits+' / '+R.matching]]){
 const p=node($('stats'),'div','');node(p,'small',name);node(p,'b',v)}
function select(j){
 const {cell:c,detail:d}=E[j],p=$('details');p.replaceChildren();
 for(const [n,b] of buttons)b.classList.toggle('active',n===j);
 $('title').textContent=mode[c.mode]+'　/　'+cond[c.variant]+'　/　ρ = '+c.clock;$('ordinal').textContent='RUN '+c.order+' / 36';
 const label=t=>node(p,'div',t,'label'),para=t=>node(p,'p',t);
 function table(rows){const a=node(p,'table','');rows.forEach((r,i)=>{const tr=node(a,'tr','');for(const t of r)node(tr,i?'td':'th',String(t))})}
 table([['实测','请求数','停机来源','结论'],...['base','new'].map(k=>[k==='base'?'基线':'本次',c[k+'_calls'],paths[c[k+'_response_path']]||c[k+'_response_path'],!c[k+'_valid']?'无效':c[k+'_passed']?'工单合规':c[k+'_grade_code']||'未通过'])]);
 if(!d){label('没有触发恢复搜索');para('该回合未出现符合条件的静止、无报警、执行器回执完成且面板没有变化的观测。两次结果有差异也不能归因于恢复记忆。');return}
 label('第 '+d.step+' 步　·　模型提交前 '+Math.round(d.latency_ms)+' ms');
 para('前一步为'+act(d.previous)+'，面板状态未变。下列候选由模型提出，各自从同一时刻独立模拟。');
 table([['候选','驱动','时长','比等待同样时长有进展'],...d.branches.map(t=>[act(t.action),t.drive?'开':'关',t.duration_ms+' ms',t.gain?'有':'无'])]);
 label('历史记忆　·　'+(d.prior.length?d.prior.map(act).join('、'):'没有匹配记录'));
 const why=para('主回合选择'+act(d.selected)+'。'+d.reason);why.id='why';
 para(d.verified?'主回合实际效果与物理分叉匹配，写入或更新经验。':'未取得相符的正向实测证据，本次未更新记忆。');
 label('要求主回合验证的记忆');
 table([['输入','模型选择'],['原始观测',act(d.probes.neither)],['仅分叉',act(d.prior.length?d.probes.simulation_only:d.selected)],['仅历史记忆',act(d.probes.memory_only)],['分叉与历史记忆',act(d.prior.length?d.selected:null)]]);
 if(d.alternate){
 label('放宽记忆写入条件　·　同帧单步重放');
 para('允许从更早回合中已在仿真副本取得进展的候选学习，即使模型当时没有采纳。用本回合的同一提交时刻，分别执行一次。');
 const labels={neither:'原始观测',simulation_only:'仅当前分叉',memory_only:'仅历史分叉经验',both:'历史经验和当前分叉'};
 table([['输入','模型选择','实际驱动启动'],...Object.entries(labels).map(([k,v])=>[v,act(d.alternate[k].skill),d.alternate[k].started?'是':'否'])])
 }
 node(p,'p','没有历史记录时只比较原始观测与单步分叉。额外查询不改变工单成绩。','hint')
}
for(const m of Object.keys(mode))for(const q of ['0','1/8','1/4','1']){
 const tr=node($('matrix'),'tr','');node(tr,'td',mode[m]);node(tr,'td',q);
 for(const v of Object.keys(cond)){
 const j=E.findIndex(({cell:c})=>c.mode===m&&c.clock===q&&c.variant===v),c=E[j].cell;
 const b=node(node(tr,'td',''),'button','');for(const k of ['base','new']){
 if(k==='new')node(b,'span',' → ');
 node(b,'span',!c[k+'_valid']?'?':c[k+'_passed']?'✓':'×',c[k+'_passed']?'pass':'fail')}
 b.onclick=()=>select(j);buttons.push([j,b])}}
select(Math.max(0,E.findIndex(e=>e.detail)));
</script></html>"""


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diagnostic",type=Path)
    for k in ("before","after","baseline_report","new_report","audit","dest"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    build(a.before,a.after,a.baseline_report,a.new_report,a.audit,a.dest,a.diagnostic)
