"""Model-generated, single-action what-if proposals. Never send the private grade to the model."""
import json, time, urllib.request
from pathlib import Path

QUERY="""你负责为模拟工位提出反事实实验。一次设备操作返回完成，但公开面板没有变化。参考现场信号与历史，自行提出两到三个不同的单步操作来比较哪种有助于推进工单。只可使用已有能力及规定参数。不要预测未来或直接执行。仅输出格式为 {"options":[{"skill":"技能短名","args":{}},{"skill":"另一技能短名","args":{}}]} 的 JSON。"""
GUIDE="simulations 是当前观测时刻各自独立的单步仿真，不会改变现场。prior 是以往相同反馈下经验证的局部经验。自行判断是否采纳，只从可用技能中选一项执行或结束。"


def propose(channel,view,system,fixture):
    if channel.token is None:
        return fixture(view)
    body={**channel.settings,"max_tokens":240,"messages":[
            {"role":"system","content":system+"\n本轮只用于候选设计，覆盖之前的输出格式。"+QUERY},
            {"role":"user","content":json.dumps(view,ensure_ascii=False,separators=(",",":"))}]}
    log=dict(index=channel.index,request=body)
    start=time.perf_counter_ns()
    try:
        req=urllib.request.Request(channel.endpoint,data=json.dumps(body,ensure_ascii=False).encode(),
                headers={"Authorization":"Bearer "+channel.token,"Content-Type":"application/json"})
        with channel.open(req,timeout=12) as f:
            data=json.load(f)
        raw=data["choices"][0]["message"]["content"]
        if data["model"]!=body["model"] or channel.token in raw:raise RuntimeError("unexpected provider")
        log.update(response=raw,usage=data["usage"],id=data["id"],model=data["model"])
        try:
            opts=json.loads(raw)["options"]
            if not isinstance(opts,list) or len(opts)>3:return []
            return [dict(skill=o["skill"].removeprefix("cell."),args=o.get("args",{})) for o in opts]
        except (KeyError,ValueError,TypeError,AttributeError):
            return []
    finally:
        log["seconds"]=(time.perf_counter_ns()-start)/1e9
        Path("proposals.json").write_text(json.dumps(log,ensure_ascii=False),encoding="utf8")
