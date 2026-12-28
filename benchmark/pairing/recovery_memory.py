"""Bounded same-station episodic memory. No access to task IDs, hidden variants or verdicts."""
import hashlib
import json
from pathlib import Path
from .shared import public
from .shared.wire import identity, read, records, write

PROTOCOL="paired-recovery-1"
UPSTREAM_BLOB="21c0033f6f93700d640f90c5097642d07e284082"


def check_source():
    src=Path(__file__).with_name("recovery_upstream.py").read_bytes().replace(b"\r\n",b"\n")
    if hashlib.sha1(b"blob "+str(len(src)).encode()+b"\0"+src).hexdigest()!=UPSTREAM_BLOB:
        raise ValueError("unexpected upstream verifier version")


def stalled(obs,history):
    """Only observe completed, quiescent actuator calls with no public change."""
    if not history or obs["remaining"]<2:
        return False
    h=history[-1]
    req=h["request"]
    s=obs["sensors"]
    return (req["op"]=="act" and req["skill"] not in ("wait","inspect")
            and h["reply"]["status"]=="completed" and s==h["obs"]["sensors"]
            and s["motion_stopped"] and not any(s[k] for k in
                    ("protection","press_in_progress","drive_enabled","stall_alarm")))


def context(obs,history):
    action=history[-1]["request"]
    return dict(schema=PROTOCOL,goal=obs["goal"],observed=obs["sensors"],
                previous={k:action[k] for k in ("skill","args")})


def valid_options(obs,options):
    if type(options)!=list or not 2<=len(options)<=3:
        return False
    try:
        for o in options:
            if type(o)!=dict or set(o)!={"skill","args"}:return False
            public.validate(dict(op="act",obs_seq=obs["obs_seq"],request_id="preview",**o),obs)
        return len(set(map(identity,options)))==len(options)
    except (TypeError,ValueError,KeyError,AssertionError):
        return False


def public_preview(event):
    return [dict(option=o,status=t["status"],after=t["after"])
            for o,t in zip(event["options"],event["result"]["trials"])]


def lookup(bank,key,tools):
    matches=[v for v in bank if v["context"]==key and v["option"]["skill"] in tools]
    return [dict(option=v["option"],observed_change=v["effect"],verified_episodes=v["count"])
            for v in matches[-2:]]


def learn(bank,event,history,valid):
    i=event["index"]
    if not valid or len(history)<=i+1:return None
    h=history[i]
    nxt=history[i+1]["obs"]["sensors"]
    if h["reply"]["status"]!="completed" or nxt["protection"]:return None
    for action,trial in zip(event["options"],event["result"]["trials"]):
        if not trial["gain"] or trial["status"]!="completed" or not trial["delta"]:continue
        if not all(action[k]==h["request"].get(k) for k in ("skill","args")):continue
        if trial["after"]!=nxt:continue
        changed={k:nxt[k] for k in trial["delta"] if nxt[k]!=event["context"]["observed"][k]}
        if not changed:continue
        fingerprint=identity([event["context"],action,changed])
        found=next((m for m in bank if m["id"]==fingerprint),None)
        if not found:
            found=dict(id=fingerprint,context=event["context"],option=action,effect=changed,count=0)
            bank.append(found)
        found["count"]+=1
        return fingerprint
    return None


class Session:
    """A single intervention per episode. Only public evidence crosses the policy boundary."""
    def __init__(self,bank,folder):
        self.bank=bank
        self.folder=folder
        self.before=identity(bank)
        self.event=None
        self.snapshot=None
        self.used=False

    def prepare(self,msg,env):
        if self.used or not stalled(msg["obs"],msg["history"]):return
        from .recovery_physics import capture
        self.used=True
        self.obs=msg["obs"]
        self.key=context(self.obs,msg["history"])
        self.snapshot=capture(env)
        msg["recovery_offer"]=True

    def preview(self,options):
        from .recovery_physics import evaluate
        if self.event is not None or self.snapshot is None:raise ValueError("unoffered simulation")
        if not valid_options(self.obs,options):
            options=[]
            result=dict(state_hash=self.snapshot.state_hash,trials=[])
        else:
            result=evaluate(self.snapshot,options)
        self.snapshot=None
        self.event=dict(index=self.obs["obs_seq"],context=self.key,options=options,result=result,
                     memory=lookup(self.bank,self.key,self.obs["tools"]))
        return dict(simulations=public_preview(self.event),prior=self.event["memory"])

    def finish(self,out,valid):
        accepted=learn(self.bank,self.event,out["history"],valid) if self.event else None
        write(self.folder/"memory.json",dict(before=self.before,after=identity(self.bank),
            event=self.event,accepted=accepted))
