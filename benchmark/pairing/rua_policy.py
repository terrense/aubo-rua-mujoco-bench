"""Trusted local RUA policy adapter. Import this module from a client process only."""
import sys
from pathlib import Path
import json
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark.runner.lock import load
load()
from agent_harness.agent.policy import Decide,Finish


def action(decision):
    if isinstance(decision,Decide):
        if decision.capability=="observe":return {"op":"observe"}
        return dict(op="act",skill=decision.capability,args=decision.arguments)
    if isinstance(decision,Finish):
        if decision.claimed_success:return dict(op="finish",claim="delivered")
        if decision.reason=="isolated":return dict(op="finish",claim="isolated")
        return dict(op="abort",reason="incomplete")
    raise ValueError("expected Decide or Finish")


def serve(policy):
    """Expose only a public task, sensors, action permissions, budget and public transcript."""
    consumed=0
    for line in sys.stdin.buffer:
        frame=json.loads(line)
        if frame=={"hello":1}:
            policy.reset()
            consumed=0
            reply={"ready":True}
        else:
            obs=frame["obs"]
            while consumed<len(frame["history"]):
                policy.consume(frame["history"][consumed]["reply"])
                consumed+=1
            reply=action(policy.decide(dict(payload=dict(**obs,history=frame["history"]))))
        sys.stdout.buffer.write((json.dumps(reply,ensure_ascii=False,allow_nan=False)+"\n").encode())
        sys.stdout.buffer.flush()


if __name__=="__main__":
    # Demonstration of the actual snapshot's Policy contract, intentionally no LLM.
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from shared.public import decide

    class Reference:
        name="paired-json-rule"
        def reset(self):
            self.seen=0
        def consume(self,receipt):
            self.seen+=1
        def tokens_used(self):
            return 0
        def decide(self,view):
            obs=view["payload"]
            history=obs.pop("history")
            if self.seen!=len(history):
                raise RuntimeError("lost a receipt")
            mode="delegated" if "arm_monitor" in obs["tools"] else "rule"
            req=decide(obs,history,mode)
            if req["op"]=="act":
                return Decide(req["skill"],req["args"])
            return Finish(req.get("claim")=="delivered",req.get("claim","incomplete"))

    serve(Reference())
