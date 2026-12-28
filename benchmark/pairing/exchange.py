"""Immutable publications. Do not execute code read from the exchange."""
from pathlib import Path
import gzip,sys,os,uuid,shutil,subprocess,time,contextlib
from .shared.wire import *
from .shared import interval_vectors
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
STAGE=ROOT/"benchmark_release"/"stage3"
RUNS=ROOT/"runs"


def exchange():
    home=Path(os.environ.get("RFB_EXCHANGE") or "D:/RUA-FactoryBench-exchange")
    try:
        home.mkdir(exist_ok=True,parents=True)
        probe=home/(".mujoco-"+uuid.uuid4().hex)
        probe.touch(exist_ok=False)
        probe.unlink()
    except OSError:
        home=(ROOT.parent if any("isaac" in p.name.lower() for p in ROOT.parent.iterdir()) else RUNS)/"RUA-FactoryBench-exchange"
        home.mkdir(exist_ok=True,parents=True)
    return home.resolve()


def uid(prefix):
    return prefix+"-"+time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())+"-"+uuid.uuid4().hex[:8]


def rev():
    return subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()


def freeze(stage,dest,contract=False):
    manifest=sums(stage)
    (stage/"SHA256SUMS").write_bytes(manifest)
    digest=verify(stage,contract,False)
    if contract:
        dest=dest/digest
    if dest.exists():
        require(verify(dest,contract)==digest,"immutable destination exists")
        return dest
    stage.rename(dest)
    t=dest/".ready-tmp"
    t.write_text(digest+"\n",encoding="ascii")
    t.rename(dest/"READY")
    return dest


def select(lock=None):
    wanted=lock or os.getenv("RFB_CONTRACT_SHA256")
    options=[]
    for d in (exchange()/"contracts").glob("*"):
        if wanted and d.name!=wanted:continue
        if not (d/"READY").is_file():continue
        try:verify(d,True)
        except (ValueError,OSError):continue
        options.append(d)
    require(len(options)==1,"lock RFB_CONTRACT_SHA256 explicitly: "+str([str(d) for d in options]))
    return options[0]


def seeds():
    for i in range(5):
        for j in range(2):
            yield i,1000+12*i+j


def make_cases(full):
    tasks=["B01","C04","D01","D06","H02"] if full else ["A04","H06","B01","D03"]
    for t in tasks:
        for i,s in seeds():
            r=read_record(t,i,s)
            base=dict(task=t,layout=i,seed=s,asset_ids=r["assets"],placement=r["initial"],
                      layout_spec=r["layout_spec"],mujoco_start_qpos=r["start_qpos"])
            group_id=identity([t,i,s])[:20]
            variants=["base"]
            if t=="D01" and full:variants+=["normal","miss","jam"]
            if t in ("C04","H02") and full:variants+=["low","high"]
            for v in variants:
                changes={}
                if v in ("low","high"):
                    changes["mass_kg"]=([.045,.075][v=="high"] if t=="C04" else
                        ([.078,.151] if v=="low" else [.151,.078]))
                    if t=="H02":changes["mirror_same_asset"]=True
                if t=="D01" and v!="base":
                    changes["jam_m"]=round(.11+.01*(i*2+s%2),3)
                if t=="D06":changes["jam_m"]=.155
                spec=dict(**base,**changes,variant=v)
                yield dict(**spec,group_id=group_id,case_id=identity([group_id,v])[:24],
                           fault_schedule_id=v+"-1",spec_hash=identity(spec))


def read_record(t,l,s):
    return json.loads(gzip.decompress((STAGE/"records"/t/f"L{l}-{s}.json.gz").read_bytes()))


def export(full=False):
    home=exchange()/"contracts"
    home.mkdir(exist_ok=True)
    temp=home/("."+uid("building"))
    for d in ("fixtures","judge","schemas"):(temp/d).mkdir(parents=True,exist_ok=True)
    names=["__init__","intervals","interval_vectors","wire"]
    if full:names+=["belt","weigh","handoff","public"]
    for name in names:
        shutil.copyfile(BASE/"shared"/(name+".py"),temp/"judge"/(name+".py"))
    cases=list(make_cases(full))
    lines(temp/"dev_cases.jsonl",cases)
    tasks=read(STAGE/"tasks.json")
    spec={t:tasks[t] for t in sorted({x["task"] for x in cases})}
    if full:
        from .shared.public import interface
        for x in cases:
            t=x["task"]
            k=t if x["variant"]=="base" else t+"_paired"
            spec.setdefault(k,{})["interface"]=interface(x,"rule")
    write(temp/"tasks.json",spec)
    write(temp/"schemas"/"signals.json",dict(units=UNITS,frame="right handed +Z up, robot mounting coordinates in world, station translation [0,0,0]; TCP at parallel jaw centre per calibration",
        tick_s=.002,span="[start,end)",sample="step k contact from pre-step k, qpos/qvel after integration k+1; first interval index 0. No gap filling.",
        A04_H06="tick:int, contacts:bool[2], travel_m:number[2], H06 target_m:number",
        D03="tick:int, x_m:number, speed_m_s:number, drive_enabled:bool, supported:bool, beam_hit:bool, pause_ticks:int",
        B01="tick:int, signal:[giverGrip,receiverGrip,giverTouch,receiverTouch,support,high,stable,inGoal,collision,dropped]. support 0 air,1 cart,2 A,3 B,4 other",
        rule="A04 >.010 each, skew <=20 and same overlap >=175. H06 abs(err)<.005 for >=170; both residual <.002. B01 50,40,50,250. D03 v2 >=250 consecutive.",
        missing="insufficient_evidence; no null or unknown enum in required fields"))
    write(temp/"schemas"/"exchange.json",dict(private_pair_keys=KEYS,units=UNITS,required_event=FIELDS,
        event_types=["str","nonnegative int","str","str","str","str","json","str","str"],
        request={"op":["observe","act","finish","abort"],"request_id":"opaque string","obs_seq":"int","skill":"enum on act","args":"object on act","claim":"string on finish","reason":"string on abort"},
        response={"sample_tick":"int","delivery_tick":"int","remaining":"int","obs_seq":"int","tools":"list[str]","sensors":"dict","goal":"str"},
        example=dict(request_id="r1",obs_seq=0,op="observe"),
        clock="decision wall elapsed * rho, integer ticks with fractional carry. Skills advance physics at every rho. Finish included.",
        unknown="reject non-finite, missing required or unknown op/tool. Optional absent fields omitted. Nullable failure reason only when no error."))
    vectors=interval_vectors.fixtures()
    expected=interval_vectors.selftest()
    for v in vectors:
        (temp/"fixtures"/(v["id"]+".json.gz")).write_bytes(gzip.compress(encode(v),mtime=0))
    write(temp/"expected.json",expected)
    (temp/"check.py").write_text('from pathlib import Path\nfrom judge.wire import *\nimport sys\np=Path(__file__).resolve().parent\nprint(verify(p,True),len(selftest(p)))\nif len(sys.argv)>1:print(json.dumps(compare(*sys.argv[1:])))\n',encoding="utf8")
    content_sha=sha(sums(temp))
    write(temp/"manifest.json",dict(protocol=PROTOCOL,units=UNITS,source_commit=rev(),patch_sha256=content_sha,
        stage="interactive" if full else "interval-regression",seeds="v1 L0..4:1000+12*L+j, j=0,1",
        clock="2 ms / integer, [start,end), rho=0,1/8,1/4,1",criteria="schemas/signals.json",
        immutable="SHA256SUMS of all content except READY/SHA256SUMS. No absolute paths. Do not edit.",cases=len(cases),vectors=len(expected)))
    selftest(temp)
    out=freeze(temp,home,True)
    subprocess.run([sys.executable,"-B",str(out/"check.py")],check=True)
    print(out)
    return out


@contextlib.contextmanager
def exclusive():
    import msvcrt
    with (exchange()/"timing.lock").open("a+b") as f:
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
