"""RUA online pilot. Private run namespace. No cloud upload, no hardware interface."""
from .runner import *
from . import live_policy as lp
from .conveyor import Env
import argparse
import urllib.request,urllib.error
from concurrent.futures import ThreadPoolExecutor


def token_input():
    key=os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        if os.name!="nt" or not sys.stdin.isatty():raise RuntimeError("DEEPSEEK_API_KEY absent, no console")
        import msvcrt
        print("Hidden key input ready",flush=True)
        buf=[]
        while True:
            c=msvcrt.getwch()
            if c in ("\r","\n"):break
            if c=="\x03":raise KeyboardInterrupt()
            if c=="\x08":buf=buf[:-1]
            elif c.isprintable():buf.append(c)
        key="".join(buf)
    key=key.strip()
    require(key.startswith("sk-") and key.isascii() and 20<len(key)<128,"unusable credential")
    return key


def probe(token):
    opener=urllib.request.build_opener(lp.NoRedirect)
    req=urllib.request.Request("https://api.deepseek.com/v1/models",headers={"Authorization":"Bearer "+token})
    try:
        with opener.open(req,timeout=15) as f:
            ids=sorted(r["id"] for r in json.load(f)["data"])
    except urllib.error.HTTPError as e:
        raise SystemExit("model list HTTP "+str(e.code)) from None
    except Exception as e:
        raise SystemExit("API preflight: "+type(e).__name__) from None
    print("API preflight: authenticated; Flash listed",lp.MODEL in ids,flush=True)
    require(lp.MODEL in ids,"requested model unavailable")


class Peer:
    def __init__(self,folder,c,token,session=None):
        self.session=session
        self.pool=ThreadPoolExecutor(1)
        self.failure=None
        safe={k:v for k,v in os.environ.items() if k.upper() in
              ("SYSTEMROOT","WINDIR","SYSTEMDRIVE","PATH","TMP","TEMP")}
        self.stderr=(folder/"client.stderr").open("wb")
        self.p=subprocess.Popen([sys.executable,"-I","-B","-u",str(BASE/"live_policy.py")],
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.stderr,env=safe,cwd=folder)
        conf=dict(mode=c["mode"],tools=public.interface(c,c["mode"])["tools"],token=token)
        try:require(self.pool.submit(self.send,conf).result(12)==dict(ready=True),"client startup")
        except BaseException:
            self.close(None,None)
            raise

    def prepare(self,msg,env):
        if self.session is not None:self.session.prepare(msg,env)

    def send(self,msg):
        self.p.stdin.write(encode(msg))
        self.p.stdin.flush()
        b=self.p.stdout.readline(65537)
        if not b:raise RuntimeError("RUA client lost")
        obj=json.loads(b)
        if "preview" in obj:
            require(self.session is not None and set(obj)=={"preview"},"unexpected preview")
            self.p.stdin.write(encode(self.session.preview(obj["preview"])))
            self.p.stdin.flush()
            obj=json.loads(self.p.stdout.readline(65537))
        if obj.get("provider_error"):
            self.failure=obj["provider_error"]
            raise RuntimeError("provider:"+self.failure)
        return obj

    def close(self,score,out):
        if self.p.poll() is None:
            try:
                if out is not None:
                    receipt=(out["history"][-1]["reply"] if out["history"] and not out.get("terminal_attempt") else None)
                    self.p.stdin.write(encode(dict(end=True,passed=score["passed"],receipt=receipt,partial=bool((out.get("terminal_attempt") or {}).get("request")))))
                    self.p.stdin.flush()
                    self.p.wait(timeout=32 if out.get("terminal_attempt") else 5)
                else:self.p.kill()
            except (BrokenPipeError,OSError,subprocess.TimeoutExpired):
                if self.p.poll() is None:self.p.kill()
        self.p.wait(timeout=5)
        self.pool.shutdown()
        self.stderr.close()
        self.p.stdin.close()
        self.p.stdout.close()


def one(root,c,token,bank=None):
    t=time.monotonic()
    eid=c["episode_id"]
    d=root/"episodes"/eid
    d.mkdir(parents=True)
    write(d/"case.json",c)
    info={k:c[k] for k in (*KEYS,"mode","controller_hash","units","episode_id","asset_id",
                            "physical_variant_id","prompt_hash","policy_family","system_hash")}
    peer=out=score=None
    try:
        env=Env(c)
        phys=physical(env)
        info.update(physics_hash=identity(phys),implementation_hash=identity([c["controller_hash"],phys]))
        write(d/"initial.json",phys)
        session=None
        if bank is not None:
            from .recovery_memory import Session
            session=Session(bank,d)
        peer=Peer(d,c,token,session)
        try:
            out=clean(interact(env,c,peer))
            lines(d/"public.jsonl",out.pop("public_log"))
            write(d/"outcome.json",out)
            raw=env.evidence()
            try:b=encode(raw)
            except TypeError:b=encode(clean(raw))
            (d/"signals.json.gz").write_bytes(gzip.compress(b,compresslevel=1,mtime=0))
            lines(d/"events.jsonl",event_log(c,out,raw))
            score=grade(c,json.loads(b),out)
            write(d/"score.json",score)
        finally:
            peer.close(score,out if score else None)
        calls=records(d/"inference.jsonl")
        receipt=read(d/"rua.json")
        require(peer.p.returncode==0 and receipt["policy_calls"]==len(calls),"RUA audit")
        require(all(x["model_returned"]==("fixture" if token is None else lp.MODEL) or
                    (token and "4.1" in x["model_returned"].lower() and "flash" in x["model_returned"].lower())
                    for x in calls),"unexpected model")
        if session:
            session.finish(out,score["valid"])
            info["memory_size"]=len(bank)
            info["extra_proposals"]=int((d/"proposals.json").exists())
        info.update(score)
        info.update(api_calls=len(calls),api_seconds=sum(x["wait_s"] for x in calls),
                    rua_turns=receipt["turns"],rua_failure=receipt["failure"])
    except Exception as exc:
        info.update(valid=False,passed=False,reason=peer.failure if peer and peer.failure else
                    "infrastructure:"+type(exc).__name__,checks={})
        (d/"error.txt").write_text(traceback.format_exc(),encoding="utf8")
    info["wall_s"]=round(time.monotonic()-t,4)
    return info


def source():
    original=ROOT/"llm"/"upstream"
    index=read(original/"sources.json")
    import hashlib
    for path,blob in index["files"].items():
        b=(original/path).read_bytes()
        require(hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()==blob,
                "RUA snapshot drift "+path)
    return index


def experiment(contract,live,probe_only=False,recovery=False,shadow=False):
    bank=None
    if recovery:
        from .recovery_memory import check_source,PROTOCOL as extension
        check_source()
        bank=[]
    upstream=source()
    modes=["rule","delegated","default"]
    clocks=["0","1/8","1/4","1"] if live else ["0"]
    family="RUA-DeepSeek" if live else "offline-transport-test"
    runid=uid("live-flash" if live else "fixture-rua")
    if recovery:runid=uid("recovery-flash" if live else "fixture-recovery")
    plan=list(matrix(contract,"belt",1,clocks,modes,48))
    hashes={p.relative_to(BASE).as_posix():sha(p.read_bytes()) for p in BASE.rglob("*.py")}
    fingerprint=identity({k:v for k,v in hashes.items() if k.startswith("recovery_") or
                           k in ("client.py","live_policy.py","live.py")}) if recovery else hashes["live_policy.py"]
    for c in plan:
        c["policy_family"]=family
        c["system_hash"]=sha(lp.system(c["mode"]).encode())
        c["policy_hash"]=identity([family,lp.SETTINGS,c["system_hash"],fingerprint,
                              upstream["commit"],c["mode"],c["prompt_hash"]])
    random.Random(60619).shuffle(plan)
    index(plan)
    tmp=RUNS/("."+runid)
    tmp.mkdir()
    dest=RUNS/runid
    linespec=dict(run_id=runid,protocol=PROTOCOL,contract_sha256=contract.name,engine="mujoco",
              version=mj.__version__,numpy=np.__version__,python=sys.version.split()[0],cpu=platform.processor(),
              os=platform.platform(),units=UNITS,source_commit=rev(),track="belt",plan_hash=identity(plan),
              policy_family=family,rua=upstream,source=hashes,infra_ms=250,command=sys.argv,
              configuration=dict(n=1,clocks=clocks,modes=modes,budget=48,jobs=1,order_seed=60619,
                   provider=lp.URL if live else None,model=lp.SETTINGS if live else "fixture",
                   label={"rule":"step-by-step hosted policy","delegated":"optional authorization","default":"preinstalled controller"},
                   max_calls=len(plan)*48,retries=0,poll_ms=1,max_wait_s=30,limit_ticks=30000))
    if recovery:
        linespec["recovery"]=dict(protocol=extension,policy_fingerprint=fingerprint,
            candidates="same provider without memory",max_proposals_per_episode=1,
            memory="empty to start; append only after verification",max_extra_calls=len(plan),
            decision_diagnostic=bool(shadow))
    write(tmp/"run.json",linespec)
    write(tmp/"plan.json",plan)
    print("RUN",tmp,len(plan),flush=True)
    token=token_input() if live else None
    if live:probe(token)
    if probe_only:return
    rows=[]
    with exclusive():
        for c in plan:
            r=one(tmp,c,token,bank)
            rows.append(r)
            with (tmp/"episodes.jsonl").open("ab") as f:f.write(encode(r))
            print(len(rows),r["clock"],r["mode"],r["variant"],r["valid"],r["passed"],
                 r["reason"],r.get("api_calls"),r.get("stop_actor"),r["wall_s"],flush=True)
            if not r["valid"] and r["reason"]!="clock_overrun" and (not (tmp/"episodes"/c["episode_id"]/"score.json").exists() or not (tmp/"episodes"/c["episode_id"]/"outcome.json").exists()):
                print("stopped: inspect",r["episode_id"],flush=True)
                break
    write(tmp/"summary.json",dict(planned=len(plan),ran=len(rows),not_run=len(plan)-len(rows),
                               total=summarize(rows),cells=summary_table(rows)))
    require(len(rows)==len(plan),"incomplete batch retained locally")
    if recovery:write(tmp/"bank.json",bank)
    print(freeze(tmp,dest),flush=True)
    checked_run(dest)
    if shadow:
        from .recovery_shadow import run
        run(dest,token)
    return dest


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--contract",required=True)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live",action="store_true")
    mode.add_argument("--fixture",action="store_true")
    parser.add_argument("--recovery",action="store_true")
    parser.add_argument("--shadow",action="store_true",help="Paid same-state decision ablations after a recovery batch")
    a=parser.parse_args()
    if a.shadow and not (a.live and a.recovery):parser.error("--shadow needs --live --recovery")
    experiment(select(a.contract),a.live,recovery=a.recovery,shadow=a.shadow)
