"""Unprivileged public-only RUA adapter. Runs in a fresh tmpfs without the simulator or keys."""
import json
import sys
import time
import uuid
from pathlib import Path
from agent_harness.agent import ClosedLoop,Budgets,hosted_model
from agent_harness.agent.conditions import LOOP_RECEIPTS_RECOVERY
from agent_harness.agent.policies import HostedModelPolicy
from agent_harness.agent.policy import Finish
from agent_harness.contracts import (CapabilityDescriptor,CapabilityRegistry,
    ExecutionReceipt,ExecutionStatus,TaskOutcome)
from agent_harness.runtime import ExecutionLedger,ToolClient,SnapshotBuilder
from sensor_wire import projected,transition,canonical,interpret,options
from sensor_world import needs_search,predict


def send(x):
    print(canonical(x),flush=True)


def receive():
    msg=json.loads(sys.stdin.buffer.readline())
    if msg=={"end":True}:return None
    return msg


def reference(mode,o):
    from sensor_reference import choose
    h=[]
    while o:
        action=choose(o,h,mode)
        send(action)
        nxt=receive()
        if not nxt:return
        h.append(transition(o,action,nxt))
        o=nxt


class Model(HostedModelPolicy):
    final=None
    def decide(self,view):
        decision=super().decide(view)
        if isinstance(decision,Finish):self.final=decision
        return decision


class Backend:
    def __init__(self,obs):
        self.obs=obs
        self.h=[]
        self.used=False
        self.builder=SnapshotBuilder(sensor_id="cell",calibration_version="bus1",frame_id="map",
                                     clock=time.monotonic)

    def observe(self):
        if self.obs is None:return None
        return self.builder.build(projected(self.obs,self.h),state_version=self.obs["obs_seq"])

    def execute(self,req):
        act=dict(op="act",skill=req.capability.removeprefix("cell."),args=req.arguments)
        send(act)
        nxt=receive()
        if nxt is not None:self.h.append(transition(self.obs,act,nxt))
        else:self.loop.cancel("end")
        self.obs=nxt
        # Only the local send has completed. No physical status or private failure code.
        return ExecutionReceipt(episode_id=req.episode_id,command_id=req.command_id,
            execution_status=ExecutionStatus.COMPLETED,call_ok=True,physical_effect_verified=None,
            result={"sent":True},resource_key=req.resource_key)

    def chat(self,prompt,**kw):
        payload=json.loads(prompt)["view"]["payload"]
        payload.pop("receipt",None)
        if payload!=projected(self.obs,self.h):raise ValueError("private projection")
        msg=dict(op="decision",view=payload)
        if not self.used and needs_search(self.h,self.obs["sensors"]):
            self.used=True
            send(dict(op="propose",view=payload))
            proposal=receive()
            if not proposal:raise EOFError()
            candidates=options(proposal["raw"],self.obs["tools"])
            try:msg["forecast"]=predict(self.h,self.obs["sensors"],candidates)
            except ValueError:msg["forecast"]=[]
        send(msg)
        reply=receive()
        if not reply:raise EOFError()
        act=interpret(reply["raw"],self.obs["tools"])
        if act["op"]=="finish":
            return canonical(dict(finish=True,claimed_success=act["claim"]=="delivered",reason=act["claim"]))
        return canonical(dict(capability="cell."+act["skill"],arguments=act["args"]))

    def verdict(self):
        send(dict(op="finish",claim=self.policy.final.reason))
        if receive() is not None:raise ValueError("post-final message")
        return TaskOutcome(success=None,accepted=True)

    def close(self):pass


def main():
    hello=receive()
    if hello["policy"]=="reference":
        send({"listening":True})
        return reference(hello["mode"],receive())
    backend=Backend(None)
    hosted_model.chat=backend.chat
    caps=["cell."+k for k in hello["tools"]]
    registry=CapabilityRegistry(CapabilityDescriptor(name=k,resource_key="workcell",available_in=frozenset({"l1"}),
                     risk="simulation",mutates_world=True,timeout_s=35.) for k in caps)
    ledger=ExecutionLedger(Path("/tmp/local.sqlite"))
    client=ToolClient(backend,registry,platform="l1",max_workers=1,ledger=ledger)
    backend.policy=Model(caps,provider="deepseek",system_prompt="Use the isolated model broker.",temperature=.1,timeout_sec=27.)
    backend.loop=ClosedLoop(policy=backend.policy,registry=registry,client=client,observe=backend.observe,
         outcome_source=backend.verdict,episode_id=uuid.uuid4().hex,platform="l1",
         condition=LOOP_RECEIPTS_RECOVERY,budgets=Budgets(max_turns=48,max_wall_s=1800),
         now=time.monotonic,wait_poll_s=.001)
    send({"listening":True})
    backend.obs=receive()
    try:backend.loop.run()
    finally:
        client.shutdown()
        ledger.close()
