"""Self-contained local trace reader built from a verified three-way pilot."""
from .shared.wire import checked_run,records,require,Path,json
import argparse


def render(root,target):
    cfg,rows,h=checked_run(root)
    require(cfg["track"]=="belt" and len(rows)==12 and len({r["group_id"] for r in rows})==1,
            "expected a single pilot")
    entries=[]
    for r in rows:
        d=root/"episodes"/r["episode_id"]
        public=records(d/"public.jsonl")
        events=[e for e in records(d/"events.jsonl") if e["kind"] not in
                ("sensor","commit","receipt","plan","terminate")]
        entries.append(dict(case={k:r[k] for k in ("episode_id","variant","clock","mode",
                "passed","claim","reason","checks","protection","stop_actor","alarm_tick","off_tick")},
                events=events,public=public))
    data=json.dumps(dict(source=cfg["run_id"],digest=h,entries=entries),ensure_ascii=False,
                    separators=(",",":")).replace("<","\\u003c")
    with target.open("x",encoding="utf8") as f:
        f.write(HTML.replace("__TRACE__",data))


HTML="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RUA-FactoryBench · 输送线回合审计</title>
<style>
:root{color-scheme:dark;font:16px/1.65 system-ui,sans-serif;color:#e7f1f1;background:#0c1720}
body{margin:auto;max-width:1160px;padding:30px 4%}small,footer,label{color:#9fb6c9}header{letter-spacing:.1em;color:#70e2c0}
h1{font-size:clamp(22px,3vw,36px);margin:.5rem 0}h2{font-size:18px}p{margin:8px 0}
nav,aside{display:flex;flex-wrap:wrap;gap:15px;align-items:center;margin:22px 0}
button,select{font:inherit;border:1px solid #3d586d;color:inherit;background:#1d3444;border-radius:6px;padding:6px 12px;cursor:pointer}
button:hover,select:hover{border-color:#63ddc2}strong,.yes{color:#70e2c0}.no{color:#ffad78}
input{flex:1;min-width:130px;accent-color:#70e2c0}section{display:grid;grid-template-columns:1fr 1fr;gap:14px}
article{padding:16px 22px;background:#132737;border-radius:10px;min-width:0}
pre{font:14px/1.55 Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;color:#c1e5ef}
ol{list-style:none;margin:0;padding:0}li{display:grid;grid-template-columns:82px 1fr 1fr;color:#abc1cc;border-bottom:1px solid #2b4252;padding:4px}
li.current{background:#28465c;color:white}li.done{color:#68d6b9}footer{font-size:13px;overflow-wrap:anywhere;margin-top:22px}
@media(max-width:760px){section{grid-template-columns:1fr}aside{gap:6px}button{padding:5px 8px}}
</style>
<header>RUA-FACTORYBENCH　/　MUJOCO　·　D01</header>
<h1>同一份工单，三种设备反馈</h1>
<p id="goal"></p>
<small>12 回合试跑 · 每 tick 2 ms · 本地规则客户端 · 下拉框、末态与物理事件只供审计者查看</small>
<nav>
<label>策略　<select id="mode"><option value="rule">公开反馈</option><option value="open">首帧排程</option></select></label>
<label>私有工况　<select id="variant"><option value="miss">首次按空</option><option value="normal">正常</option><option value="jam">持续堵转</option></select></label>
<label>决策时钟　<select id="clock"><option value="0">暂停</option><option value="1">实时</option></select></label>
<span id="verdict"></span></nav>
<aside><button id="prev">上一步</button><input id="seek" aria-label="决策序号" type="range" min="0" value="4"><button id="next">下一步</button><b id="seq"></b></aside>
<section>
<article><h2>策略收到的增量观测</h2><strong id="seen"></strong><pre id="sensors"></pre>
<details><summary>公开技能与已知历史</summary><pre id="tools"></pre></details>
</article>
<article><h2>本步调度及执行回执</h2><p id="time"></p><pre id="request"></pre>
<h2>裁判侧物理事件</h2><small>积分 tick / 事件 / 执行者，当前步骤高亮</small><ol id="events"></ol>
<details><summary>末态与全部判据</summary><pre id="grade"></pre></details></article>
</section>
<footer id="source"></footer>
<script type="application/json" id="data">__TRACE__</script>
<script>
const el=id=>document.getElementById(id), fill=(id,x)=>el(id).textContent=typeof x==="string"?x:JSON.stringify(x,null,2),
data=JSON.parse(el('data').textContent), seek=el('seek');
function show(){
 const d=data.entries.find(d=>['mode','variant','clock'].every(k=>el(k).value===d.case[k])), c=d.case;
 seek.max=d.public.length-1;
 const i=Number(seek.value), t=d.public[i], yes=t.visible_to_client;
 fill('goal',t.obs.goal);fill('seq',(i+1)+' / '+d.public.length);
 el('verdict').className=c.passed?'yes':'no';
 fill('verdict',(c.passed?'合规':'未通过 · '+c.reason)+'　'+(c.protection?'保护代停':c.claim));
 fill('seen',yes?'采样 '+t.obs.sample_tick+' · 剩余 '+t.obs.remaining+' 轮':'首帧后没有向策略发送此帧');
 fill('sensors',yes?t.obs.sensors:'执行器按首帧排程运行。后续面板和回执未回传给策略。');
 fill('tools',{tools:t.obs.tools,history:yes?d.public.slice(0,i).map(x=>({request:x.request,reply:x.reply,sensors:x.obs.sensors})):[]});
 fill('time','提交 '+t.tick+' → 结束 '+t.end_tick+(yes?'　等待 '+t.latency_ms.toFixed(3)+' ms · 帧龄 '+t.age_ticks+' tick':'　预排动作'));
 fill('request',{request:t.request,receipt:t.reply});
 el('events').replaceChildren();
 for(const e of d.events){
   const line=document.createElement('li');
   line.className=e.tick<t.tick?'done':e.tick<=t.end_tick?'current':'';
   for(const s of [e.tick,e.kind,e.actor]){const a=document.createElement('span');a.textContent=s;line.append(a)}
   line.title=JSON.stringify(e.value);el('events').append(line)
 }
 fill('grade',c);fill('source',data.source+' · '+c.episode_id+' · SHA-256 '+data.digest);
}
for(const id of ['mode','variant','clock','seek'])el(id).oninput=show;
el('prev').onclick=()=>{seek.stepDown();show()};el('next').onclick=()=>{seek.stepUp();show()};show();
</script></html>"""


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("pilot",type=Path)
    p.add_argument("target",type=Path)
    a=p.parse_args()
    render(a.pilot,a.target)
