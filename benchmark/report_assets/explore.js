"use strict";
const $ = id => document.getElementById(id);
const {cases,rows,names,summary} = JSON.parse($("dataset").textContent);
const terms = {
  bench:"双臂工作台",conveyor:"隔墙输送",nest:"定位夹具",portal:"隔板工位",slow_line:"低净空输送",
  direct:"空中交接",relay:"桌面中转",clean:"正常",miss:"接取抓空",occluded:"相机遮挡",
  uncertain:"执行回执未知",compound:"复合故障",parking:"停车越界",start_miss:"启动按空",
  stop_miss:"停带按空",camera:"到位通知丢失",jam:"输送卡滞",read_gap:"复合故障与缺样",
  entry_pair:"停车越界与启动按空",blind_pair:"通知丢失与停带按空",stall_pair:"启动按空与卡滞",
  moving_blind:"运动中光学漏检",permanent_blind:"持续光学漏检",scan_dropout:"主动扫描漏检",
  parked:"停车入框",lift_cart:"提离料筐",loaded:"装载完成",started:"启动输送",through:"通过窗口",
  arrived:"经过检测点",stopped:"区内停带",lift_tray:"提离输送盒",placed:"稳定交付",
  giver:"递出臂提起",both:"双臂共持",on_A:"中转放稳",receiver:"接收臂持物",
  train:"训练集",dev:"开发集",test:"测试集",example:"示例",
  reference:"规则专家",rua_replay:"DeepSeek 归档复放",verified_memory:"规则加已验证记忆",deliver:"交付",safe_stop:"安全停带",abstain:"保守中止",
  air:"悬空",cart:"料筐",tray:"输送盒",table_A:"桌面 A",table_B:"桌面 B",floor:"地面",
  budget_turns:"用完动作预算",unknown_outcome:"执行结果未知",interrupted:"中断",
  physical_violation:"物理违规",delivered:"交付通过",incomplete:"检查点未完成",
  no:"未交付",yes:"已交付",completed:"调用完成",rejected:"指令被拒",unknown:"执行未决",failed:"执行失败",
  dock:"驶入停车区",check_dock:"检查停车",repark:"纠正停车位置",observe:"定位物体",pick:"闭合夹爪",
  verify_grasp:"检查夹持",load:"装入输送盒",check_load:"检查装载",press_start:"按左侧按钮",
  press_stop:"按右侧按钮",press:"按下按钮",check_run:"查看运行状态",check_stop:"核验停带",panel:"读取面板",
  watch:"等待到位信号",query_camera:"主动查询相机",verify_delivery:"核验交付",retreat:"张爪撤离",
  switch_view:"切换视角",release:"松手撤离",present:"移至交接位",stage:"中转放置",finish:"结束",
  i10h:"i10H",i5h:"i5H",station:"工位",agv:"小车"
};
const route = {direct:"手递手",relay:"桌面中转",conveyor:"过窗传送"};
const T = k => terms[k] || names[k] || String(k ?? "—");
const unit = (v,n=2,s="") => Number.isFinite(v)? v.toFixed(n)+s:"—";
const pad = n=>String(n).padStart(2,"0");
const pct = n=>Number.isFinite(n)?(n*100).toFixed(1)+"%":"—";
const pretty = v=> JSON.stringify(v,null,2);
const unique = a=>Array.from(new Set(a));
const item = e=>names[e.item] || e.item;
const label = (key,value)=>key==="route"?route[value]||value:key==="item"?value+" / "+item({item:value}):T(value);
const el = (name,text,cls)=>{
  const e = document.createElement(name);
  if(text!==undefined)e.textContent=text;
  if(cls)e.className=cls;
  return e;
};
const row=(...children)=>{const e=el("div",undefined,"row");e.append(...children);return e};
const tag=(text,style="")=>el("span",text,"tag "+style);
const option=(select,text,value)=>select.add(new Option(text,value));
const btn=(text,fn)=>{const b=el("button",text);b.type="button";b.onclick=fn;return b};
const put=(id,text)=>$(id).textContent=text;
const active=(b,on)=>b.setAttribute("aria-pressed",String(!!on));
const list=a=>a?.length ? a.map(x=>typeof x==="object"?JSON.stringify(x):T(x)).join("、") : "—";
const qty=(a,b)=>a+" / "+b;
const action=s=>{
  const [who,key]=s.capability.split(".");
  const k=s.result.skill || key;
  return T(who)+" · "+(k==="deliver"?"交付至桌面 B":T(k));
};
const outcome=(score)=>{
  if(score.success)return tag("已交付","good");
  if(score.safe_stop===true)return tag("已安全停带 · 未交付","warn");
  if(score.abstained===true || score.abstain===true)return tag("保守中止 · 未交付","warn");
  return tag("未交付","bad");
};
function feedback(r){
  if(r.status==="rejected")return "指令被拒。"+(r.detail||"");
  if(r.status==="unknown")return "执行结果未知。不能据此推断物理动作是否生效。";
  if(r.status==="failed")return r.message || "执行失败";
  if(r.sample_valid===false)return "读取调用完成，样本已过期，尚无结论。";
  if("ready" in r)return (r.ready?"小车已入框停稳":"停车不合格")+"，边距 "+unit(r.margin_m,3," m");
  if("held" in r)return r.held?"夹持核验通过":"未确认持物";
  if("loaded" in r)return r.loaded?"装载核验通过":"未确认装载";
  if("stroke_mm" in r)return "按钮行程 "+unit(r.stroke_mm,2," mm")+"，按压调用完成。";
  if("green" in r)return (r.green?"绿灯":"黄灯")+"，带速 "+unit(r.speed_mps,4," m/s")+("in_zone" in r?(r.in_zone?"，盒子在接取区":"，盒子不在接取区"):"");
  if("signal" in r)return (r.signal?"收到到位信号":"未收到到位信号")+(r.stalled?"，报告停滞":"")+"，带速 "+unit(r.belt_mps,4," m/s");
  if("in_zone" in r)return r.in_zone?"主动扫描确认盒子已到位":"扫描未检测到盒子到位";
  if("success" in r)return r.success?"过程与交付核验通过":"未通过交付核验";
  if(r.visible===false)return "本视角没有检测到目标";
  if("estimated_xyz_m" in r)return "估计坐标 ["+r.estimated_xyz_m.join(", ")+"] m";
  if("command_gap_mm" in r)return "指令夹距 "+unit(r.command_gap_mm,1," mm")+"，持物状态仍需核验。";
  if(r.visible===true)return "检测到目标";
  return (r.skill?T(r.skill)+" · ":"")+T(r.status);
}
function publicNote(view){
  const sensors=view.sensors||{},prev=view.history?.at(-1);
  let a=[];
  if(sensors.lamp_pair)a.push("双灯"+(sensors.lamp_pair==="yellow"?"亮黄":"亮绿"));
  if(sensors.camera)a.push("相机 "+({overhead:"俯视",oblique:"斜视"}[sensors.camera]||sensors.camera));
  if(prev)a.push("上一步 "+feedback(prev.result));
  else a.push("首次决策，尚无回执。");
  return a.join("。");
}
function factNote(s){
  const t=s.truth,r=s.result;
  if(s.triggered?.includes("camera") && t.events?.camera_seen!=null)
    return "相机在 "+unit(t.events.camera_seen,3," s")+" 检测到盒子，但通知未送达。";
  if(s.triggered?.includes("parking"))return "已注入停车偏差。小车是否整个入框，取决于最小边距。";
  if(s.triggered?.some(x=>x==="start_miss"||x==="stop_miss"))return "按键未触发。驱动指令"+(t.running?"仍为运行。":"仍未开启。");
  if(s.triggered?.includes("jam"))return "发生卡滞。需要同时检查驱动指令与真实带速。";
  if(s.triggered?.length)return "本步记录故障 · "+list(s.triggered);
  if(r.status==="rejected")return "前置条件未满足。裁判继续核对物理状态。";
  if("green" in r && !r.green && r.in_zone===false)return "带已停，盒子不在规定接收区内。停带与到位分开核验。";
  if(s.passed?.length)return "本步新增里程碑 · "+list(s.passed);
  if(t.errors?.length)return "物理异常 · "+list(t.errors);
  if(r.skill==="query_camera" && r.in_zone)return "已取得光学证据。接收区位置与停带条件仍单独核验。";
  return "记录本步末态。没有新增已通过的检查点。";
}
function readings(t){
  const dl=$("readings");dl.replaceChildren();
  function add(name,value,wide=false){
    const d=el("div",undefined,wide?"wide":"");
    d.append(el("dt",name),el("dd",value));dl.append(d);
  }
  if(t.xyz_m)add("物体坐标 / m",t.xyz_m.map(x=>unit(x,4)).join("　"),true);
  if(t.park_margin_m!=null)add("停车边距",unit(t.park_margin_m*1000,1," mm"));
  if(t.tray_x_m!=null)add("输送盒 x",unit(t.tray_x_m*1000,2," mm"));
  if(t.running!=null)add("运行指令",t.running?"开启":"关闭");
  if(t.belt_mps!=null)add("真实带速",unit(t.belt_mps,4," m/s"));
  if(t.presses)add("触发次数 · 左 / 右",t.presses.join(" / "));
  if(t.optical!=null)add("光学证据",t.optical?"已取得":"未取得");
  if(t.surface!=null)add("支撑面",T(t.surface));
  if(t.two_fingers)add("双指接触",["i10H","i5H"].filter((_,i)=>t.two_fingers[i]).join("、")||"无");
  if(t.stable_s!=null)add("交付稳放",unit(t.stable_s,3," s"));
}
let current, index=0, film=$("film"), movieUrl="", booted=false;
function plot(){
  // End-of-skill samples only. Do not interpolate through missing intervals.
  const p=$("plot"),trace=current.steps.map(s=>s.truth.xyz_m);
  if(!trace.every(x=>x?.length===3)){p.textContent="当前案例仅提供逐步记录。";return}
  const xy=trace.map(([x,y,z])=>[x,z]);
  const xs=xy.map(a=>a[0]),zs=xy.map(a=>a[1]);
  const xmin=Math.min(...xs)-.08, xmax=Math.max(...xs)+.08;
  const zmin=Math.min(...zs)-.08,zmax=Math.max(...zs)+.08;
  const X=x=>48+528*(x-xmin)/(xmax-xmin),Z=z=>247-205*(z-zmin)/(zmax-zmin);
  const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
  svg.setAttribute("viewBox","0 0 604 284");
  function mark(type,attrs,text){
    const n=document.createElementNS(svg.namespaceURI,type);
    for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);
    if(text!=null)n.textContent=text;
    svg.append(n);return n;
  }
  for(let k=0;k<=4;k++){
    const x=xmin+(xmax-xmin)*k/4,z=zmin+(zmax-zmin)*k/4;
    mark("line",{x1:48,y1:Z(z),x2:576,y2:Z(z),stroke:"#365364"});
    mark("line",{x1:X(x),y1:42,x2:X(x),y2:247,stroke:"#365364"});
    mark("text",{x:40,y:Z(z)+4,"text-anchor":"end",fill:"#c3d6dd","font-size":12},unit(z,2));
    mark("text",{x:X(x),y:266,"text-anchor":"middle",fill:"#c3d6dd","font-size":12},unit(x,2));
  }
  mark("text",{x:15,y:22,fill:"#c3d6dd","font-size":12},"Z / m");
  mark("text",{x:540,y:22,fill:"#c3d6dd","font-size":12},"X / m");
  xy.forEach(([x,z],i)=>mark("circle",{cx:X(x),cy:Z(z),r:4,fill:i<=index?"#a2ecd3":"#7d99a7"}));
  const [x,z]=xy[index];mark("circle",{cx:X(x),cy:Z(z),r:9,fill:"#f5ab47",stroke:"white","stroke-width":2});
  p.replaceChildren(row(el("b","物体位置 · 侧视投影"),el("span","橙点为当前步末位置")),svg);
}
function moviePosition(s){
  // Imported films are sampled discretely. Zero-duration calls and rejected
  // commands can have no encoded frame of their own.
  const fps=current.video_fps||(current.id==="rua_replay"?10:current.id==="reference"?12:0);
  if(!fps)return {time:s.t0,missed:s.t0===s.t1};
  const first=Math.ceil(s.t0*fps-1e-6),last=Math.ceil(s.t1*fps-1e-6)-1;
  const contact=s.triggered?.includes("camera")?s.truth.events?.camera_seen:undefined;
  const frame=Math.max(first,Math.min(last,Math.ceil((contact??s.t0)*fps)));
  return {time:frame/fps+.0005,missed:last<first};
}
function selectStep(i,seek=true){
  index=i;
  const s=current.steps[i],n=current.steps.length;
  const view=s.observation||{task:current.task,sensors:s.sensors,history:current.steps.slice(0,i).map(({capability,result})=>({capability,result}))};
  put("turn","第 "+pad(i+1)+" / "+n+" 步");
  put("clock",unit(s.t0,3)+" – "+unit(s.t1,3)+" s");
  $("prev").disabled=!i;$("next").disabled=i===n-1;
  [...$("timeline").children].forEach((b,j)=>active(b,i===j));
  for(const b of $("faults").querySelectorAll("button"))active(b,+b.dataset.index===i);
  for(const b of $("gates").querySelectorAll("button"))b.classList.toggle("now",+b.dataset.index===i);
  [...$("events").children].forEach((tr,j)=>tr.classList.toggle("active",i===j));
  put("action",action(s));put("skill",s.capability);
  $("status").replaceChildren(tag(T(s.result.status),s.result.status==="completed"?"good":"bad"));
  put("before",publicNote(view));put("observation",pretty(view));
  put("taskVisible",view.task);put("countPublic",(view.history?.length||0)+" 条历史回执");
  put("publicData",pretty({sensors:view.sensors,receipt:view.receipt,history:view.history}));
  const p=view.receipt;
  put("lastReceipt",p?["上次执行 "+T(p.execution_status),p.call_ok?"调用通过":"调用未通过",
     p.physical_effect_verified===true?"物理效果已核实":p.physical_effect_verified===false?"效果核验未通过":"无物理效果结论",
     p.failure_code,p.detail].filter(Boolean).join("　·　"):"");
  put("feedback",feedback(s.result));put("result",pretty(s.result));
  put("diagnosis",factNote(s));readings(s.truth);
  put("truth",pretty({truth:s.truth,triggered:s.triggered,passed:s.passed}));
  if(!film.hidden){
    const pos=moviePosition(s);
    put("movieNote",pos.missed?"本步无单独视频帧，显示临近画面，请核对回执。":"仿真录像 · 时间轴不含推理等待");
    if(seek){
      film.pause();
      if(film.readyState>=1)film.currentTime=Math.min(pos.time,film.duration);
    }
  }
  if(!$("plot").hidden)plot();
}
function setMedia(src){
  film.pause();movieUrl=src||"";
  const old=film;film=old.cloneNode(false);old.replaceWith(film);
  film.removeAttribute("poster");film.style.backgroundImage="";
  if(current.poster){
    film.poster=current.poster;
    film.style.backgroundImage='url("'+current.poster+'")';
  }
  film.hidden=!movieUrl;$("plot").hidden=!!movieUrl;
  if(!movieUrl){film.removeAttribute("src");put("movieNote","每步末态采样，非连续轨迹");return}
  put("movieNote","仿真录像 · 时间轴不含推理等待");
  const player=film;
  film.onloadedmetadata=()=>{if(player===film)film.currentTime=moviePosition(current.steps[index]).time};
  film.onseeked=()=>{
    if(player!==film||!film.paused||Math.abs(film.currentTime-moviePosition(current.steps[index]).time)<.002)return;
    let i=0;while(i+1<current.steps.length&&current.steps[i+1].t0<=film.currentTime)i++;
    if(i!==index)selectStep(i,false);
  };
  film.ontimeupdate=()=>{
    if(player!==film||film.paused)return;
    let i=0;while(i+1<current.steps.length&&current.steps[i+1].t0<=film.currentTime)i++;
    if(i!==index)selectStep(i,false);
  };
  film.onerror=()=>{
    if(player!==film)return;
    film.hidden=true;$("plot").hidden=false;put("movieNote","录像未加载，改看步末坐标");plot();
  };
  film.src=movieUrl;
}

function choose(c,at=null){
  current=c;
  const {episode:e,steps,score,finish}=c;
  const hide=$("hide").checked;
  $("trace").classList.toggle("reader",hide);$("publicPanel").hidden=!hide;
  put("context",hide?"只展示任务、传感器与公开回执":T(e.scene)+"　/　"+route[e.route]+"　·　种子 "+e.seed+"　·　"+T(e.split));
  put("heading",item(e)+" · "+(hide?route[e.route]:T(e.condition)));
  [...$("case").options].forEach((o,i)=>{
    const a=cases[i],q=a.episode;
    o.textContent=(hide?[pad(i+1),T(a.policy),route[q.route],item(q)]:[T(a.policy),T(q.scene),route[q.route],T(q.condition),item(q),"s"+q.seed]).join(" · ");
  });
  const name=c.policy==="rua_replay"?"RUA · DeepSeek 归档响应离线复放":"RUA · "+T(c.policy);
  const rejected=steps.filter(s=>s.result.status==="rejected").length;
  const stat=(k,v)=>{const b=row(el("small",k),el("b",v));b.className="unit";return b};
  $("verdict").replaceChildren(row(outcome(score),el("b",name)),
    row(stat("进度",pct(score.progress)),stat("拒绝",rejected+" 次"),stat("动作",steps.length+" 步"),stat("仿真时长",unit(steps.at(-1).t1,2," s"))));
  if(hide)$("verdict").replaceChildren(el("b",name));
  for(const b of $("paired").children)active(b,b.dataset.id===c.id);
  put("task",c.task);put("skills",pretty(c.capabilities));
  put("initial",pretty({episode:e,scheduled:c.scheduled,initial:c.initial}));
  put("score",pretty({finish,score,replay:c.replay,fixture:c.fixture}));
  const gates=score.milestones||{};
  const count=Object.values(gates).filter(Boolean).length;
  put("progress",qty(count,Object.keys(gates).length)+" 项通过");
  const ending=finish.termination?T(finish.termination):"回合结束";
  const claim=finish.claimed==null?"未声明":finish.claimed?"声明成功":"声明未完成";
  put("reason","终止 · "+ending+"　/　策略 · "+claim+"　/　裁判 · "+T(score.reason)+"　/　违规记录 "+(score.violations||[]).length+" 条");
  const jump=i=>{selectStep(i);document.querySelector(".deck").scrollIntoView({block:"start"})};
  ["gates","timeline","events","faults"].forEach(id=>$(id).replaceChildren());
  const order=(e.route==="conveyor"?["parked","lift_cart","loaded","started","through","arrived","stopped","lift_tray","placed"]:["giver","both","on_A","receiver","placed"]);
  for(const k of unique([...order,...Object.keys(gates)])){
    if(!(k in gates))continue;
    const i=steps.findIndex(s=>s.passed?.includes(k));
    const b=btn("",()=>jump(i));b.disabled=i===-1;b.dataset.index=i;
    if(gates[k])b.classList.add("met");
    b.append(el("b",T(k)),el("small",gates[k]?(i>=0?"✓ 第 "+(i+1)+" 步":"已通过"):"未通过"));
    $("gates").append(b);
  }
  steps.forEach((s,i)=>{
    const b=btn("",()=>selectStep(i));
    b.title=pad(i+1)+" · "+action(s);b.setAttribute("aria-label",b.title);
    b.className=s.result.status==="rejected"?"rejected":s.triggered?.length?"alert":s.passed?.length?"ok":"";
    $("timeline").append(b);
    for(const k of s.triggered||[]){
      const f=btn("",()=>jump(i));f.dataset.index=i;
      f.append(el("b",pad(i+1)),T(k==="read_gap"?"读数缺失":k));$("faults").append(f);
    }
    const tr=el("tr"),num=el("td");
    num.append(btn(pad(i+1),null));tr.onclick=()=>jump(i);
    tr.append(num,el("td",unit(s.t0,3)+" – "+unit(s.t1,3)),el("td",action(s)),el("td",feedback(s.result)));
    const td=el("td");
    for(const f of s.triggered||[])td.append(tag(f==="read_gap"?"读数缺失":T(f),"warn")," ");
    for(const g of s.passed||[])td.append(tag(T(g),"good")," ");
    if(!td.childElementCount)td.textContent="—";tr.append(td);$("events").append(tr);
  });
  if(!$("faults").childElementCount)$("faults").append(el("small","没有记录到故障触发。"));
  const start=steps.findIndex(s=>s.triggered?.includes("camera"));
  setMedia(c.video);selectStep(at??(hide?0:start>=0?start:Math.max(0,steps.findIndex(s=>s.triggered?.length))));
}
$("hide").onchange=()=>choose(current,index);
function pairStudy(){
  const a=cases.find(c=>c.id==="rua_replay"),b=cases.find(c=>c.id==="reference");
  if(!a||!b||a.episode.route!=="conveyor"||!a.initial?.reset_sha256||
     a.initial.reset_sha256!==b.initial?.reset_sha256||a.episode.id!==b.episode.id)return;
  const pairs=[a,b].map(c=>({c,s:c.steps.find(x=>x.result.skill==="check_stop"&&x.result.stopped===true&&!x.result.green)}));
  if(pairs.some(({s})=>!s||s.truth.tray_x_m<.390||s.truth.tray_x_m>.410))return;
  $("contrast").hidden=false;
  for(const {c,s} of pairs){
    const i=c.steps.indexOf(s),x=s.truth.tray_x_m*1000;
    const button=btn("",()=>{
      $("case").value=cases.indexOf(c);choose(c,i);document.querySelector(".deck").scrollIntoView();
    });
    button.dataset.id=c.id;
    const head=row(el("b",T(c.policy)),el("small","复看第 "+s.turn+" 步 ↗","companion"));head.classList.add("split");
    const measure=row(el("b",unit(x,2," mm"),"unit"),tag(x<405?"盒子在接收区":"未满足 x < 405 mm",x<405?"good":"bad"));
    measure.classList.add("split");const scale=el("div",undefined,"scale"),dot=el("div");
    dot.style.left=pct((x-390)/20);scale.append(el("span","390 mm"),dot);
    button.append(head,measure,scale,el("small","停带确认时刻 "+unit(s.t1,3," s")+"　·　"+T(c.score.reason)));
    $("paired").append(button);
  }
  function panel(c){
    const query=c.steps.findIndex(x=>x.capability==="station.query_camera");
    const press=c.steps.findIndex(x=>x.capability==="i5h.press");
    return query<0||press<0?0:c.steps.slice(query+1,press).filter(x=>x.capability==="station.panel")
      .reduce((total,x)=>total+(x.t1-x.t0),0);
  }
  const diff=panel(a)-panel(b);
  put("explainPair","两组初态哈希一致。"+(diff>0?"首次主动扫描后，模型在首次按停前多用 "+unit(diff,3," s")+" 仿真时间读面板。":"")+"图中放大 390–410 mm 区间。相机检测到盒子仍需通过停带位置核验。");
}
pairStudy();
function changeView(key){
  if(key!=="trace")film.pause();
  for(const tab of document.querySelectorAll("nav button")){
    const chosen=tab.dataset.view===key;
    $(tab.dataset.view).hidden=!chosen;active(tab,chosen);
  }
  if(key==="trace"&&!booted){choose(cases[0]);booted=true}
}
for(const b of document.querySelectorAll("nav button"))b.onclick=()=>changeView(b.dataset.view);
cases.forEach((c,i)=>{
  const e=c.episode;
  option($("case"),[T(c.policy),T(e.scene),route[e.route],T(e.condition),item(e),"s"+e.seed].join(" · "),i);
});
$("case").onchange=()=>choose(cases[+$("case").value]);
$("prev").onclick=()=>selectStep(index-1);$("next").onclick=()=>selectStep(index+1);
document.addEventListener("keydown",ev=>{
  if($("trace").hidden||["SELECT","INPUT","VIDEO","TEXTAREA"].includes(ev.target.tagName)||ev.altKey||ev.shiftKey||ev.ctrlKey)return;
  if(ev.key==="ArrowLeft"&&index>0){ev.preventDefault();selectStep(index-1)}
  if(ev.key==="ArrowRight"&&index<current.steps.length-1){ev.preventDefault();selectStep(index+1)}
});

const dimensions={scene:"工位",route:"任务",condition:"条件",item:"物体",split:"划分",policy:"策略",objective:"目标",delivered:"交付"};
const filters={},pageSize=15;
let selected=[],page=0;
function value(r,k){return k==="delivered"?(r.success?"yes":"no"):String(r[k])}
function count(a,p){return a.reduce((sum,r)=>sum+Number(!!p(r)),0)}
function average(a,key){return a.reduce((s,x)=>s+x[key],0)/a.length}
function total(a){
  const cohort=k=>a.filter(x=>typeof x[k]==="boolean");
  const deliveries=count(a,r=>r.success),rec=cohort("recovered"),safe=cohort("safe_stop");
  return {n:a.length,success:deliveries,delivery:deliveries/a.length,
          rec:count(rec,r=>r.recovered),rn:rec.length,stop:count(safe,r=>r.safe_stop),sn:safe.length,
          violations:count(a,x=>x.violations?.length),prog:average(a,"progress"),turns:average(a,"turns")};
}
function ratio(n,d){return d?pct(n/d)+" · "+qty(n,d):"—"}
function metric(title,score,note){
  const m=el("div",undefined,"card metric");
  m.append(el("small",title),el("b",score),el("small",note));$("metrics").append(m);
}
function showGroups(){
  const key=$("group").value;
  put("groupTitle",dimensions[key]);
  const groups=new Map();
  for(const r of selected){
    const k=value(r,key);
    if(!groups.has(k))groups.set(k,[]);groups.get(k).push(r);
  }
  $("groups").replaceChildren();
  for(const [k,a] of groups){
    const t=total(a),tr=el("tr"),td=el("td",ratio(t.success,t.n));
    const bar=el("div",undefined,"bar"),width=el("div");
    width.style.width=pct(t.delivery);bar.append(width);td.append(bar);
    tr.append(el("td",label(key,k)),el("td",t.n),td,el("td",ratio(t.rec,t.rn)),
              el("td",ratio(t.stop,t.sn)),el("td",t.violations),el("td",pct(t.prog)),el("td",unit(t.turns,1)));
    $("groups").append(tr);
  }
}
function showPage(){
  const pmax=Math.ceil(selected.length/pageSize);
  put("page",qty(selected.length?page+1:0,pmax)+" 页");
  $("back").disabled=page===0;$("forward").disabled=page+1>=pmax;
  $("runs").replaceChildren();
  for(const r of selected.slice(page*pageSize,(page+1)*pageSize)){
    const tr=el("tr",undefined,"entry"),tr2=el("tr"),container=el("td"),name=el("td"),result=el("td");
    const trigger=btn(T(r.scene)+" · "+route[r.route],null);trigger.setAttribute("aria-expanded","false");
    name.append(trigger);result.append(outcome(r));
    tr.append(name,el("td",item(r)),el("td",r.seed),el("td",T(r.condition)),el("td",list(r.triggered)),
              el("td",T(r.objective)),result,el("td",pct(r.progress)),el("td",r.turns),el("td",unit(r.sim_s,2)));
    tr2.hidden=true;container.colSpan=10;container.append(el("pre",pretty(r)));tr2.append(container);
    tr.onclick=()=>{tr2.hidden=!tr2.hidden;trigger.setAttribute("aria-expanded",String(!tr2.hidden))};
    $("runs").append(tr,tr2);
  }
}
function refresh(){
  selected=rows.filter(r=>Object.entries(filters).every(([key,s])=>!s.value||value(r,key)===s.value));
  page=0;
  const t=total(selected);
  $("metrics").replaceChildren();
  metric("筛选回合",qty(t.n,rows.length),unique(selected.map(r=>r.scene)).length+" 个工位 · "+unique(selected.map(r=>r.item)).length+" 种物体");
  metric("交付率",pct(t.delivery),qty(t.success,t.n)+" 交付");
  metric("故障恢复率",pct(t.rec/t.rn),t.rn?qty(t.rec,t.rn)+" 恢复":"无适用回合");
  metric("正确停带率",pct(t.stop/t.sn),t.sn?qty(t.stop,t.sn)+" 确认停带":"无适用回合");
  metric("违规回合",t.violations,"平均进度 "+pct(t.prog));
  const unknown=selected.filter(r=>typeof r.abstained==="boolean"),ok=selected.filter(r=>typeof r.protocol_ok==="boolean");
  const noAction=count(unknown,r=>r.abstained);
  put("extra","目标达成 "+ratio(count(ok,r=>r.protocol_ok),ok.length)+"　/　正确保守中止 "+ratio(noAction,unknown.length)+
       "　/　发生动作拒绝 "+count(selected,r=>r.rejections>0)+" 回合　/　错误成功声明 "+count(selected,r=>r.false_claim)+" 回合");
  showGroups();showPage();
}
if(Array.isArray(summary.memory)&&summary.memory.length){
  $("memory").hidden=false;
  const total=summary.memory.reduce((n,r)=>n+r.pairs,0);
  put("memoryScope",total+" 对同条件测试，使用种子 61、83。缺样和两种扫描漏检覆盖全部物体，正常、未知回执与卡滞仅用水瓶对照。");
  for(const r of summary.memory){
    const line=el("tr"),gain=el("td"),diff=r.memory-r.baseline;
    gain.append(tag((diff>0?"+":"")+diff,diff>0?"good":diff<0?"bad":""));
    const protection=r.condition==="uncertain"?r.abstained:["jam","permanent_blind"].includes(r.condition)?r.stopped:null;
    line.append(el("td",T(r.condition)),el("td",r.pairs),el("td",ratio(r.baseline,r.pairs)),
      el("td",ratio(r.memory,r.pairs)),gain,el("td",r.hits),el("td",protection==null?"—":qty(protection,r.pairs)));
    $("memoryRows").append(line);
  }
}
for(const [k,name] of Object.entries(dimensions)){
  option($("group"),name,k);
  const choices=unique(rows.map(r=>value(r,k)));
  if(!choices.length)continue;
  const select=el("select"),group=el("label",name);
  option(select,"全部","");choices.forEach(v=>option(select,label(k,v),v));
  select.onchange=refresh;group.append(select);$("selects").append(group);filters[k]=select;
}
$("clear").onclick=()=>{Object.values(filters).forEach(s=>s.value="");refresh()};
$("group").onchange=showGroups;
$("back").onclick=()=>{page--;showPage()};
$("forward").onclick=()=>{page++;showPage()};
put("scope","主批次共 "+rows.length+" 回合，策略为 "+list(unique(rows.map(x=>x.policy)))+"。复盘案例单独展示，统计仅读取 results.jsonl。");
put("summary",pretty(summary));
if(!cases.length)document.querySelector('[data-view="trace"]').disabled=true;
if(!rows.length){
  document.querySelector('[data-view="batch"]').hidden=true;
  document.querySelector("header .raw").hidden=true;
  $("summary").closest("details").hidden=true;
}
refresh();changeView(cases.length?"trace":"batch");
