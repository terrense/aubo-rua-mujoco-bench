"""An alternate public skill contract for loading and weighing diagnostics.

For loading only, completion means the next public 250 ms poll has been reached.
The already issued controls keep executing. No frozen, fabricated or shifted clocks.
"""
from __future__ import annotations
from unittest.mock import patch
from .plans import matrix,condition
from . import skills
PROFILE="loading-poll-125-v1"
PERIOD=125

def after(tick,anchor):
    if tick<anchor:raise ValueError("before observation epoch")
    return (anchor-tick)%PERIOD

def install(channel):
    base=skills.Logistics.action
    def polled(cell,name):
        result=base(cell,name)
        if cell.code in ("D01","C04") and name in ("inbound","pick","place"):
            anchor=channel.interactions[0]["obs"]["sampled_tick"]
            end=channel.expert.steps
            dt=after(end,anchor)
            channel.emit(end,"controller_motion_end",dict(skill=name,poll_interval_ticks=PERIOD,
                         poll_due_tick=end+dt),actor="executor")
            cell.advance(dt)
            channel.emit(end+dt,"public_poll",dict(skill=name,additional_ticks=dt),actor="executor")
        return result
    return patch.object(skills.Logistics,"action",polled)

def sample(keys=((4,1048),)):
    """All 10 C04 load pairs and both diagnostic D01 policies; pre-register before launching."""
    b=[[],[],[]]
    for i,fault in enumerate(("normal","short","jam")):
        for l,s in keys:
            j=next(k for k,t in enumerate(matrix("recovery")[::12]) if (t["layout"],t["seed"])==(l,s))
            for policy in ("feedback","open_loop"):
                b[i].append(dict(condition("D01",l,s,policy=policy,purpose="recovery",fault=fault,
                        trigger=round(.155+.004*(j%5),3)),replicate=2,profile=PROFILE))
    for condition_row in matrix("weights"):
        if condition_row["code"]=="C04":
            i=int(condition_row["variant"]=="m075")
            b[i].append(dict(condition_row,profile=PROFILE,replicate=1))
    order=[17,18]+[i for i in range(48) if i not in (17,18)]
    if len(b[0])>48:raise ValueError("too many diagnostic groups")
    return [[dict(x,offset=[float((order[i]%5-2)*8),float((order[i]//5-3)*6),0.])
            for i,x in enumerate(batch)] for batch in b]
