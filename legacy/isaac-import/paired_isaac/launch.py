"""Exclusive local simulation guard and external telemetry. Never accepts a licence."""
from pathlib import Path
from contextlib import contextmanager
import argparse, json, os, subprocess, time, sys, re
from . import ROOT
from .host import gpu_sample,platform_info,executable_path

def exchange_root():
    if os.getenv("RFB_EXCHANGE"): return Path(os.environ["RFB_EXCHANGE"]).resolve()
    if os.name == 'nt' and Path("D:/").exists(): return Path("D:/")/"RUA-FactoryBench-exchange"
    if (ROOT.parent/"RUA-FactoryBench-exchange").exists():
        return ROOT.parent/"RUA-FactoryBench-exchange"
    return ROOT/"runs"/"RUA-FactoryBench-exchange"

@contextmanager
def exclusive(root):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"timing.lock").open("a+b") as file:
        file.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(file.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try: yield
        finally:
            file.seek(0)
            if os.name=="nt": msvcrt.locking(file.fileno(),msvcrt.LK_UNLCK,1)
            else: fcntl.flock(file,fcntl.LOCK_UN)

def sample():
    return gpu_sample()


def linux_kit_busy(proc=Path("/proc")):
    if not (proc/"self"/"comm").is_file():
        raise RuntimeError("process inventory unavailable")
    for name in proc.glob("[0-9]*/comm"):
        try:
            command=name.read_text(errors="replace").strip()
            if re.match(r"^kit(?:$|[.-])",command):return True
            if not command.startswith("python") or name.parent.name==str(os.getpid()):continue
            parts=(name.parent/"cmdline").read_bytes().split(b"\0")
            # Only inspect the invoked script/module, not arbitrary shell command strings.
            args=iter(parts[1:])
            for part in args:
                if part in (b"-c",b"-"):break
                if part in (b"-X",b"-W",b"--check-hash-based-pycs"):
                    next(args,None)
                    continue
                if part.startswith(b"-"):continue
                if re.search(rb"(?:^|/)(?:paired_isaac\.gpu|isaacsim|isaaclab|factorybench\.(campaign|reset|drift|film))(?:$|[./])",part):
                    return True
                break
        except (FileNotFoundError,ProcessLookupError):
            continue
    return False

def no_kit():
    if sys.platform.startswith("linux") and linux_kit_busy():
        raise RuntimeError("Kit busy")
    if os.name!='nt': return
    expr="""$p=Get-CimInstance Win32_Process -ErrorAction Stop | Where-Object {($_.Name -match '^kit(\\.|-|$)') -or ($_.Name -in 'python.exe','pythonw.exe' -and $_.CommandLine -match '(isaaclab|isaacsim|factorybench\\.(campaign|reset|drift|film)|paired_isaac\\.gpu)' -and $_.CommandLine -notmatch 'paired_isaac\\.launch')}; if ($p) { $p.ProcessId;exit 2 }"""
    r=subprocess.run(["powershell.exe","-NoProfile","-NonInteractive","-Command",expr],capture_output=True)
    if r.returncode:raise RuntimeError("Kit busy or process inventory unavailable "+r.stdout.decode(errors="ignore")[:100])

def diagnostic_errors(text):
    return bool(re.search(r"Traceback |buffer saturated|buffer full|cross-station contact|"
                          r"PhysX error|will miss interactions|GPU (?:buffer|heap).*overflow|"
                          r"\[Error\].*(?:physx|cuda)|CUDA error|out of memory",text,re.I))

def run(gpu,log,args,strict=False,before_start=None,nsys=None):
    if os.environ.get("OMNI_KIT_ACCEPT_EULA")!="YES": raise RuntimeError("existing user licence confirmation required")
    log=Path(log).resolve()
    if log.exists() or log.with_suffix(".telemetry.json").exists():raise FileExistsError(log)
    log.parent.mkdir(exist_ok=True,parents=True)
    cmd=[str(executable_path(gpu)),"-B","-u",*args]
    if nsys:
        if not strict or "--probe" not in args or "--trace" not in args or args[:2]!=["-m","paired_isaac.gpu"]:
            raise ValueError("Nsight requires a strict diagnostic probe")
        cmd=[str(nsys),"profile","--trace=cuda,nvtx","--sample=none","--cpuctxsw=none",
             "--capture-range=cudaProfilerApi","--capture-range-end=stop","--export=sqlite",
             "--output="+str(log.with_suffix(""))+"-ns",*cmd]
    with exclusive(exchange_root()):
        no_kit()
        first=sample()
        host=platform_info()
        if strict and first["util_pct"]>25:raise RuntimeError("GPU busy")
        if before_start:before_start()
        stamp=time.monotonic()
        trace=[dict(wall_s=0.,**first)]
        with log.open('xb') as output:
            with subprocess.Popen(cmd,stdout=output,stderr=subprocess.STDOUT,cwd=ROOT) as child:
                while child.poll() is None:
                    try: child.wait(timeout=5.)
                    except subprocess.TimeoutExpired:
                        try:trace.append(dict(wall_s=time.monotonic()-stamp,**sample()))
                        except (subprocess.SubprocessError,ValueError):trace.append(dict(wall_s=time.monotonic()-stamp,missing=True))
        duration=time.monotonic()-stamp
        text=log.read_text('utf8',errors='replace')
        checks=dict(process_code=child.returncode,terminal_errors=diagnostic_errors(text))
        data=dict(start_unix_s=time.time()-duration,wall_s=duration,argv=args,host=host,
                  peak_MiB=max(t.get('used_MiB',0) for t in trace),samples=trace,**checks)
        log.with_suffix(".telemetry.json").write_text(json.dumps(data,indent=1),encoding="utf8")
        print(log.name,duration,data["peak_MiB"],checks,flush=True)
        if child.returncode or checks["terminal_errors"]:raise RuntimeError("simulation process interrupted, inspect "+str(log))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu",type=Path,required=True)
    p.add_argument("--log",type=Path,required=True)
    p.add_argument("--strict",action="store_true")
    p.add_argument("--nsys",type=Path)
    p.add_argument("args",nargs=argparse.REMAINDER)
    a=p.parse_args()
    run(a.gpu,a.log,a.args[1:] if a.args[:1]==['--'] else a.args,a.strict,nsys=a.nsys)

