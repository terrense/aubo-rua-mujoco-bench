"""Pure JSON policy. No command line argument, path or task ID from a reset is given to the child."""
import json,sys
from . import belt, handoff, weigh
from .wire import require

MODES=("rule","open","masked","delegated","default")
CHANNELS={
    "B01":{"pad_load","table_switch","registered"},
    "C04":{"docked","holding","on_cart","on_scale","scale_kg"},
    "H02":{"holding","scale_N"},
    "D":{"motion_stopped","drive_enabled","rim_visible","center_in_pick_window","optical_latched",
         "cart_docked","holding","loaded","stable","stall_alarm","monitor_armed","press_in_progress",
         "protection","verified_stop","isolated","withdrawn"}
}


def interface(c,mode):
    t=c["task"]
    if t.startswith("D"):
        goal=belt.GOALS["D01_pair" if t=="D01" and c["variant"]!="base" else t]
        tools=[x for x in belt.TOOLS if x!="arm_monitor" or mode=="delegated"]
    elif t=="B01":
        goal,tools=handoff.GOAL,handoff.TOOLS
    else:
        goal,tools=weigh.GOALS[t],weigh.TOOLS[t]
    return dict(goal=goal,tools=tools)


def filter_signals(task,sensors,mode):
    allowed=CHANNELS["D" if task.startswith("D") else task]
    require(set(sensors)==allowed,"sensor allowlist")
    for k,v in sensors.items():
        if k in ("scale_kg","scale_N","pad_load"):
            if v is not None:
                vals=v if isinstance(v,list) else [v]
                require(len(vals)<=2 and all(type(b) in (int,float,bool) for b in vals),"non-numeric")
        else:
            require(type(v) is bool,"non-binary")
    return weigh.mask(sensors) if mode=="masked" else sensors


def validate(r,obs):
    require(type(r) is dict,"bad request")
    op=r.get("op")
    args={"observe":set(),"act":{"skill","args"},"abort":{"reason"},"finish":{"claim"}}
    require(op in args and set(r)==args[op]|{"op","obs_seq","request_id"},"fields")
    require(type(r["request_id"]) is str and 0<len(r["request_id"])<=96,"id")
    require(type(r["obs_seq"]) is int and r["obs_seq"]==obs["obs_seq"],"stale")
    if op=="act":
        skill,a=r["skill"],r["args"]
        require(skill in obs["tools"] and type(a) is dict,"unavailable")
        if skill in ("wait","dwell"):
            require(set(a)=={"ticks"} and type(a["ticks"]) is int and 1<=a["ticks"]<=2500,"ticks")
        elif skill=="arm_monitor":
            require(set(a)=={"on_arrival","on_stall"} and all(type(v) is bool for v in a.values()),"authorization")
        else:require(not a,"unexpected arguments")
    elif op=="finish":
        require(r["claim"] in ("delivered","isolated","incomplete"),"claim")
    elif op=="abort":
        require(isinstance(r["reason"],str) and len(r["reason"])<=120,"reason")
    return r


def decide(obs,history,mode):
    require(mode in MODES,"unknown policy")
    mod=belt if "press_stop" in obs["tools"] else handoff if "present" in obs["tools"] else weigh
    return mod.policy(obs,history,mode)


def respond(msg):
    obs=msg["obs"]
    if msg["mode"]=="open":
        seq=[]
        for i in range(obs["remaining"]):
            item=decide(obs,[{}]*i,"open")
            seq.append(item)
            if item["op"] in ("finish","abort"):break
        return {"schedule":seq}
    return decide(obs,msg["history"],msg["mode"])


def serve():
    for line in sys.stdin.buffer:
        msg=json.loads(line)
        a={"ready":True} if msg=={"hello":1} else respond(msg)
        sys.stdout.buffer.write((json.dumps(a,ensure_ascii=False,allow_nan=False)+"\n").encode())
        sys.stdout.buffer.flush()


if __name__=="__main__":
    serve()
