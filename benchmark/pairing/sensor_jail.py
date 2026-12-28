"""D01 agent boundary. Existing WSL2 Ubuntu 24.04, x86_64. No shared drive inside the jail.

Only a constant launcher runs before the UID drop. The agent bundle is read after
the drop and syscall filter. No Docker service, downloads, host bind of the repo,
writable shared directories or credential passing. Any missing primitive is fatal.
"""
import hashlib
import json
import subprocess
import queue
import threading
from pathlib import Path

BASE=Path(__file__).resolve().parent
SNAP=BASE.parents[1]/"llm"/"upstream"
DISTRO="Ubuntu"
# This mounts over /tmp only in a new private mount namespace. No host directory
# is created, populated or cleaned. All per-episode files die with the namespace.
LAUNCH=r"""
set -eu
mount --make-rprivate /
mount -t tmpfs -o size=24m,nosuid,nodev,mode=0755 tmpfs /tmp
mkdir -p /tmp/usr/bin /tmp/usr/lib/python3.12 /tmp/usr/lib/x86_64-linux-gnu /tmp/lib64 /tmp/tmp /tmp/app
ln -s usr/lib /tmp/lib
cp -L /lib64/ld-linux-x86-64.so.2 /tmp/lib64/ld-linux-x86-64.so.2
cp /usr/bin/python3.12 /tmp/usr/bin/python3.12
for d in /usr/lib/python3.12 /usr/lib/x86_64-linux-gnu; do
  mount --bind "$d" "/tmp$d"
  mount -o remount,bind,ro,nosuid,nodev "/tmp$d"
done
chown 65534:65534 /tmp/tmp /tmp/app
chmod 700 /tmp/tmp /tmp/app
hostname episode
exec setpriv --no-new-privs --bounding-set=-all,+setuid,+setgid,+sys_chroot --inh-caps=-all --ambient-caps=-all chroot --userspec=65534:65534 --groups=65534 /tmp /usr/bin/python3.12 -I -B -S -u -c "$1"
"""

BOOT=r"""
import os, sys, ctypes as c, resource, json, pathlib, errno, socket
os.closerange(3,1048576)
if os.getuid()!=65534 or os.geteuid()!=65534 or os.getgid()!=65534 or os.getgroups()!=[65534]:
    raise RuntimeError("unsafe user")
if set(os.listdir("/"))!={"tmp","app","lib","lib64","usr"}:
    raise RuntimeError("unexpected mount")
os.chdir("/app")
os.umask(0o077)
for k,n in ((resource.RLIMIT_CORE,0),(resource.RLIMIT_NOFILE,48),
            (resource.RLIMIT_AS,384*1024*1024),(resource.RLIMIT_FSIZE,4*1024*1024),
            (resource.RLIMIT_CPU,50),(resource.RLIMIT_NPROC,12)):
    resource.setrlimit(k,(n,n))
lib=c.CDLL("libseccomp.so.2",use_errno=True)
lib.seccomp_init.restype=c.c_void_p
ctx=c.c_void_p(lib.seccomp_init(0x00050000|errno.EPERM))
if not ctx:raise RuntimeError("seccomp init")
def rule(name,action=0x7fff0000,*conds):
    nr=lib.seccomp_syscall_resolve_name(name.encode())
    if nr<0 or lib.seccomp_rule_add(ctx,action,nr,len(conds),*conds)!=0:raise RuntimeError(name)
for name in '''read write close fstat newfstatat statx lseek getcwd getdents64
    openat readlink readlinkat access faccessat faccessat2 mkdir mkdirat unlink unlinkat
    fcntl flock pread64 pwrite64 readv writev fdatasync fsync ftruncate fchmod fchown
    mmap munmap mprotect madvise mremap brk futex set_robust_list set_tid_address rseq
    uname getpid getppid gettid getuid geteuid getgid getegid getgroups arch_prctl
    rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack getrandom sched_yield
    clock_gettime clock_nanosleep nanosleep gettimeofday exit exit_group'''.split():
    rule(name)
# libc falls back from clone3 to clone for threads. No non-thread creation.
class Cmp(c.Structure):
    _fields_=[("arg",c.c_uint),("op",c.c_int),("mask",c.c_uint64),("eq",c.c_uint64)]
rule("clone3",0x00050000|errno.ENOSYS)
rule("clone",0x7fff0000,Cmp(0,7,0xffffffffffffffff,0x3d0f00))
if lib.seccomp_load(ctx)!=0:raise RuntimeError("filter refused")
lib.seccomp_release(ctx)
def denied(f):
    try:f()
    except OSError:return True
    return False
if not denied(lambda:socket.socket()) or not denied(lambda:open("/proc/self/status","rb")):
    raise RuntimeError("missing boundary")
bundle=json.loads(sys.stdin.buffer.readline(1048576))
for name,txt in bundle["code"].items():
    p=pathlib.Path(name)
    if p.is_absolute() or ".." in p.parts or p.suffix!=".py":raise ValueError("bad package")
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(txt,encoding="utf8")
sys.path.insert(0,"/app")
print(json.dumps({"ready":"isolated","uid":os.getuid(),"python":sys.version.split()[0]}),flush=True)
__import__(bundle["entry"]).main()
"""

PROBE=r"""
def main():
    import os,sys,json,socket,threading,sqlite3
    from pathlib import Path
    from agent_harness.agent import ClosedLoop
    def denied(f):
        try:f()
        except OSError:return True
        return False
    files=["case.json","initial.json","score.json","../plan.json","/proc/1/environ",
           "/proc/self/fd/3","/mnt/c","/mnt/d","/dev","/sys","/etc","/run","/home","/tmp/prior"]
    out={p:not os.path.exists(p) for p in files}
    out["net"]=denied(lambda:socket.socket())
    out["local_socket"]=denied(lambda:socket.socket(socket.AF_UNIX))
    out["env"]=not any(k in os.environ for k in ("DEEPSEEK_API_KEY","WSL_INTEROP","WSLENV","PYTHONPATH","USERPROFILE"))
    out["host_runtime_ro"]=denied(lambda:os.open("/usr/lib/python3.12/os.py",os.O_WRONLY))
    out["no_process_exec"]=denied(lambda:os.execv("/usr/bin/python3.12",["python","-I","-c","pass"]))
    out["uid"]=os.getuid()==os.getgid()==65534
    out["only_public"]=not any(n in sys.modules for n in ("mujoco","benchmark"))
    Path("/tmp/prior").write_text("disposable")
    con=sqlite3.connect("probe.sqlite",check_same_thread=False)
    t=threading.Thread(target=lambda:out.update(thread=con.execute("select 1").fetchone()==(1,)))
    t.start()
    t.join()
    con.close()
    print(json.dumps(out),flush=True)
"""


def bundle(entry,extra):
    if entry not in ("sensor_agent","probe"):raise ValueError("invalid entry")
    spec=json.loads((SNAP/"sources.json").read_text(encoding="utf8"))
    if spec["commit"]!="1e33bea9cd762adf357afb35c35c5a4986427d38":raise ValueError("RUA version")
    code={}
    for name,h in spec["files"].items():
        if name!="LICENSE" and (not name.startswith("agent_harness/") or not name.endswith(".py")
                or not (SNAP/name).resolve().is_relative_to((SNAP/"agent_harness").resolve())):
            raise ValueError("unsafe package path")
        b=(SNAP/name).read_bytes()
        if hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()!=h:
            raise ValueError("RUA drift")
        if name.endswith(".py"):code[name]=b.decode("utf8")
    if entry=="probe":code["probe.py"]=PROBE
    for name in extra:
        if name not in ("sensor_agent","sensor_wire","sensor_world","sensor_reference"):
            raise ValueError("not public")
        code[name+".py"]=(BASE/(name+".py")).read_text(encoding="utf8")
    return dict(code=code,entry=entry)


def strict_json(line):
    def unique(pairs):
        d=dict(pairs)
        if len(d)!=len(pairs):raise ValueError("duplicate key")
        return d
    def bad(_):raise ValueError("nonfinite")
    if not line.endswith(b"\n") or len(line)>65536:raise ValueError("bad frame")
    return json.loads(line,object_pairs_hook=unique,parse_constant=bad,parse_float=bad)


class Jail:
    def __init__(self,pack,log):
        self.stderr=log.open("wb")
        cmd=["wsl.exe","-d",DISTRO,"-u","root","--cd","/","--exec","/usr/bin/env","-i",
             "LANG=C.UTF-8","PATH=/usr/bin:/bin:/usr/sbin","HOME=/app","TMPDIR=/tmp",
             "/usr/bin/unshare","--mount","--propagation","private","--pid","--ipc","--uts",
             "--net","--fork","--kill-child","/bin/sh","-ec",LAUNCH,"start",BOOT]
        self.p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.stderr,
                                cwd=BASE,close_fds=True)
        self.inbox=queue.Queue(maxsize=8)
        def pump():
            while True:
                line=self.p.stdout.readline(65537)
                self.inbox.put(line)
                if not line or len(line)>65536:return
        self.t=threading.Thread(target=pump,daemon=True)
        self.t.start()
        try:
            self.send(pack)
            ready=self.recv(40)
            if ready.get("ready")!="isolated" or ready.get("uid")!=65534:
                raise RuntimeError("jail attest failed")
            self.ready=ready
        except BaseException:
            self.close()
            raise

    def send(self,msg):
        self.p.stdin.write(json.dumps(msg,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()+b"\n")
        self.p.stdin.flush()

    def recv(self,timeout=10):
        try:line=self.inbox.get(timeout=timeout)
        except queue.Empty:raise RuntimeError("agent did not answer") from None
        return strict_json(line)

    def close(self):
        if self.p.poll() is None:
            try:self.p.stdin.close()
            except BrokenPipeError:pass
            try:self.p.wait(3)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        self.t.join(1)
        self.p.stdout.close()
        self.stderr.close()


def probe(folder):
    results=[]
    for i in (1,2):
        jail=Jail(bundle("probe",[]),folder/("jail-"+str(i)+".err"))
        try:
            tests=jail.recv()
            if not tests or not all(v is True for v in tests.values()) or jail.p.wait(4)!=0:
                raise RuntimeError("sandbox isolation or functionality failure "+str(tests))
            results.append(dict(runtime=jail.ready,checks=tests))
        finally:jail.close()
    return results


if __name__=="__main__":
    import sys
    folder=Path(sys.argv[1])
    folder.mkdir(exist_ok=False)
    print(probe(folder)[0])
