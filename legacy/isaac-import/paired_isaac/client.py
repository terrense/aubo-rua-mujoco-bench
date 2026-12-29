"""Explicit, local-only Python decision plug-in for channel.Channel.decide.

    with LocalClient(file, enabled=True, expected_sha256=pin, timeout_s=2) as fn:
        request = channel.decide(fn, public, advance)

Use one context per episode. The trusted single-file plug-in defines
decide(public_obs) -> request and uses the Python standard library. Its state
persists between requests. The child has no model service or network transport.
Do not accept untrusted code. Process isolation and Python audit hooks are
defence in depth, not OS security boundaries. No GPU runner is changed here.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading

from .channel import StopEpisode
from .public import INSTRUCTION, SKILLS

CAPABILITIES = {
    "stepwise": dict(supported=True, decision="plugin", executor="harness",
                     requests=["observe","act","finish","abort"]),
    "preauthorized": dict(supported=False, reason="requires explicit delegation and trigger records"),
    "local_fast": dict(supported=False, reason="no default local action or recovery in this adapter"),
}
_SERIAL = {"tick", "obs_seq", "sampled_tick", "delivered_tick", "remaining_ticks", "remaining_rounds"}
_BASE = _SERIAL | {"task", "instruction", "skills", "sensors", "receipt"}
_LOGISTICS = {"docked", "gripping", "on_cart", "on_tray", "interlock"}
_LINE = _LOGISTICS | {"arms_clear", "center_in_pick_window", "drive_enabled", "motion_stopped",
                     "optical_latched", "encoder_mm", "speed_mm_s", "rim_visible", "rim_sample_tick"}
_FIELDS = {
    "B01": {"grip_left", "grip_right", "on_B", "pad_force_N"},
    "C04": _LOGISTICS | {"appearance", "scale_g"},
    "D01": _LINE,
    "D06": _LINE | {"alarm"},
    "H02": {"gripping", "appearance", "scale_g"},
}
_REQUEST = {"observe":set(), "act":{"skill","args"}, "finish":{"claim"}, "abort":{"reason"}}
_NONCE = re.compile(r"[0-9a-f]{24}")


def _require(ok,reason="invalid_public_observation"):
    if not ok:
        raise StopEpisode(reason)


def _wire(obj):
    return json.dumps(obj,sort_keys=True,allow_nan=False,ensure_ascii=False,separators=(",",":")).encode()


def _finite(v):
    return type(v) in (float,int) and abs(v)<1e6 and math.isfinite(v)


def _nonce(n):
    return isinstance(n,str) and bool(_NONCE.fullmatch(n))


def observation(obs):
    """Reject unknown keys and wrong public nested types before writing any bytes."""
    _require(isinstance(obs,dict) and set(obs)==_BASE)
    task = obs["task"]
    _require(isinstance(task,str) and task in _FIELDS)
    _require(obs["instruction"]==INSTRUCTION[task] and obs["skills"]==list(SKILLS[task]))
    _require(all(type(obs[k]) is int and 0<=obs[k]<2**31 for k in _SERIAL))
    _require(obs["sampled_tick"]<=obs["delivered_tick"]<=obs["tick"])
    sensors = obs["sensors"]
    _require(isinstance(sensors,dict) and set(sensors) in (_FIELDS[task],_FIELDS[task]-{"scale_g"}))
    for key,v in sensors.items():
        if key=="pad_force_N":
            _require(isinstance(v,list) and len(v)==4 and all(_finite(x) for x in v))
        elif key=="scale_g":
            _require(v is None or (_finite(v) if task=="C04" else
                     isinstance(v,list) and len(v)==2 and all(_finite(x) for x in v)))
        elif key=="appearance":
            if task=="C04":
                from catalog import objects
                _require(isinstance(v,str) and v in {a["id"].partition("_")[2] for a in objects()})
            else:
                _require(isinstance(v,list) and len(v)==2 and all(x in ("box","article") for x in v))
        elif key=="rim_visible":
            _require(v is None or type(v) is bool)
        elif key=="rim_sample_tick":
            _require(v is None or (type(v) is int and 0<=v<=obs["sampled_tick"]))
        elif key=="alarm":
            _require(task=="D06" and v in (None,"jam"))
        elif key in ("encoder_mm","speed_mm_s"):
            _require(type(v) is int and abs(v)<1_000_000)
        else:
            _require(type(v) is bool)
    r = obs["receipt"]
    if r is not None:
        _require(isinstance(r,dict) and set(r)=={"action","status","start_tick","end_tick","error","request_id"})
        _require(_nonce(r["request_id"]) and r["action"] in (*SKILLS[task],"observe"))
        _require((r["status"],r["error"]) in (("completed",None),("rejected","interlock"),("rejected","unknown_action")))
        _require(type(r["start_tick"]) is int and type(r["end_tick"]) is int
                 and 0<=r["start_tick"]<=r["end_tick"]<=obs["tick"])
    return _wire(obs)


def _unique(pairs):
    obj = dict(pairs)
    _require(len(pairs)==len(obj),"invalid_request")
    return obj


def _request(answer,obs,seen):
    _require(isinstance(answer,dict) and _nonce(answer.get("request_id")),"invalid_request_id")
    token = answer["request_id"]
    op = answer.get("op")
    _require(isinstance(op,str) and op in _REQUEST and
             set(answer)=={"request_id","obs_seq","op"}|_REQUEST[op],"invalid_request")
    _require(type(answer["obs_seq"]) is int,"stale_observation")
    if op=="act":
        _require(answer["skill"] in obs["skills"] and answer["args"]=={},"invalid_action")
    if op in ("abort","finish"):
        text = answer["reason" if op=="abort" else "claim"]
        _require(isinstance(text,str) and 0<len(text)<=256,"invalid_request")
    blob = _wire(answer)
    if token in seen:
        _require(seen[token]==blob,"conflicting_request")
        return True  # Channel.Ledger will return the original receipt.
    _require(answer["obs_seq"]==obs["obs_seq"],"stale_observation")
    seen[token] = blob
    return False


_BOOT = r"""
import sys,json
def offline(event,args):
    if event.startswith(("socket.","subprocess.","ctypes.","os.spawn","os.exec","os.fork")) or event in (
        "os.system","os.startfile","os.putenv","os.remove","os.rename","os.rmdir","os.mkdir","os.chdir"):
        raise PermissionError("offline decision plugin")
    if event=="open" and (args[2] & (1|2|64|512|1024)):
        raise PermissionError("read only")
sys.addaudithook(offline)
src=json.loads(sys.stdin.buffer.readline())
ns={"__name__":"local_policy"}
exec(compile(src,"<local_policy>","exec"),ns)
fn=ns["decide"]
if not callable(fn): raise TypeError()
print('{"ready":true}',flush=True)
for line in sys.stdin.buffer:
    request=fn(json.loads(line))
    print(json.dumps(request,allow_nan=False,separators=(",",":")),flush=True)
"""


class LocalClient:
    """Single-episode callable. No fallback, delegation, model, auto-retry or autonomous stop."""
    def __init__(self,path,*,enabled=False,expected_sha256,timeout_s=2.,mode="stepwise"):
        if enabled is not True or mode!="stepwise":
            raise ValueError("explicit stepwise opt-in required")
        if not _finite(timeout_s) or not 0<timeout_s<=120:
            raise ValueError("invalid reply timeout")
        path = Path(path)
        if path.suffix!=".py" or path.is_symlink() or not path.is_file() or path.stat().st_size>1024*1024:
            raise ValueError("expected a local Python file <= 1 MiB")
        src = path.read_bytes()
        self.digest = hashlib.sha256(src).hexdigest()
        if expected_sha256!=self.digest:
            raise ValueError("policy digest mismatch")
        self._source = src.decode("utf-8-sig")
        self.timeout_s = timeout_s
        self._seen = {}
        self._proc = None
        self._started = False
        self._task = None
        self.audit = []

    def __enter__(self):
        if self._started:
            raise RuntimeError("one client per episode")
        self._started = True
        env = {"SystemRoot":os.environ["SystemRoot"]} if os.name=="nt" else {}
        executable = getattr(sys,"_base_executable",None) or sys.executable
        self._proc = subprocess.Popen([executable,"-I","-S","-B","-X","utf8","-u","-c",_BOOT],
            env=env, cwd=env.get("SystemRoot","/"), close_fds=True, shell=False,
            creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
        try:
            _require(self._exchange(_wire(self._source),10.)=={"ready":True},"client_startup")
            return self
        except BaseException:
            self.close()
            raise

    def _exchange(self,payload,timeout):
        p = self._proc
        _require(p is not None and p.poll() is None,"client_disconnected")
        replies = queue.Queue(maxsize=1)
        def transfer():
            try:
                p.stdin.write(payload+b"\n")
                p.stdin.flush()
                replies.put(p.stdout.readline(8193))
            except (ValueError,OSError):
                replies.put(b"")
        t = threading.Thread(target=transfer,daemon=True)
        t.start()
        try:
            raw = replies.get(timeout=timeout)
        except queue.Empty:
            self.close()
            raise StopEpisode("client_timeout") from None
        _require(raw and len(raw)<=8192 and raw.endswith(b"\n"),"client_protocol_error")
        try:
            return json.loads(raw.decode("utf-8"),object_pairs_hook=_unique)
        except (ValueError,RecursionError):
            raise StopEpisode("client_protocol_error") from None

    def __call__(self,obs):
        try:
            payload = observation(obs)
            _require(self._task in (None,obs["task"]),"unexpected_task_change")
            self._task = obs["task"]
            answer = self._exchange(payload,self.timeout_s)
            duplicate = _request(answer,obs,self._seen)
            self.audit.append(dict(obs_seq=obs["obs_seq"],request_id=answer["request_id"],
                                   retransmission=duplicate,decision="plugin",preauthorized=False))
            return answer
        except StopEpisode:
            self.close()
            raise

    def close(self):
        p,self._proc = self._proc,None
        if p is not None:
            if p.poll() is None:
                p.kill()
            p.wait(timeout=3.)
            p.stdin.close()
            p.stdout.close()

    def __exit__(self,*exc):
        self.close()
