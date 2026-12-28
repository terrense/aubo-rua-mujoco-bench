"""The complete public protocol shared by the D01 agent and its stateless gateway."""
import json


def canonical(obj):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(",",":"),sort_keys=True)


def projected(obs,h):
    # Nothing from the execution ledger, including errors and command IDs, is a sensor.
    return dict(obs=obs,actions=[dict(skill=x["skill"],args=x["args"]) for x in h],
                prior_frames=[x["before"] for x in h[-2:]])


def parse(raw):
    def unique(pairs):
        v=dict(pairs)
        if len(v)!=len(pairs):raise ValueError("duplicate key")
        return v
    def bad(_):raise ValueError("not integral")
    return json.loads(raw,parse_constant=bad,parse_float=bad,object_pairs_hook=unique)


def valid(skill,args):
    if type(args)!=dict:return False
    if skill=="wait":return set(args)=={"ticks"} and type(args["ticks"])==int and 1<=args["ticks"]<=2500
    if skill=="arm_monitor":
        return set(args)=={"on_arrival","on_stall"} and all(type(v)==bool for v in args.values())
    return not args


def options(raw,tools):
    try:
        data=parse(raw)
        if type(data)!=dict or set(data)!={"options"}:return []
        opts=data["options"]
        if type(opts)!=list or not 2<=len(opts)<=3:return []
        actions=[]
        for x in opts:
            name=x["skill"].removeprefix("cell.")
            if name not in tools or set(x)-{"skill","args"}:return []
            action=dict(skill=name,args=x.get("args",{}))
            if not valid(name,action["args"]) or action in actions:return []
            actions.append(action)
        return actions
    except (KeyError,AttributeError,ValueError,TypeError):return []


def interpret(raw,tools):
    try:
        ans=parse(raw)
        if ans.get("type")=="json_object":ans.pop("type")
        if ans.get("finish") is True:
            if (type(ans.get("claimed_success")) is not bool or
                    set(ans)-{"finish","claimed_success","reason"}):raise ValueError()
            claim=ans["reason"]
            if (claim not in ("delivered","isolated","incomplete")
                    or ans["claimed_success"]!=(claim=="delivered")):raise ValueError()
            return dict(op="finish",claim=claim)
        if set(ans)-{"capability","arguments","reason"}:raise ValueError()
        name=ans["capability"]
        if name not in ["cell."+k for k in tools] or not valid(name[5:],ans.get("arguments",{})):
            raise ValueError()
        return dict(op="act",skill=name[5:],args=ans.get("arguments",{}))
    except (KeyError,TypeError,ValueError,AttributeError):
        return dict(op="finish",claim="incomplete")


def transition(frame,action,nxt):
    return dict(before=frame["sensors"],skill=action["skill"],args=action["args"],
                after=nxt["sensors"])
