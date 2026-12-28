"""Public D01 data sheet and the only allowed model-side representation, revision 2."""
from concurrent.futures import ThreadPoolExecutor
from . import sensor_broker as base
from .sensor_jail import Jail
from .sensor_wire import canonical, interpret, transition
from .sensor_reference import choose
from .shared import public
from .shared.wire import require

REV = "rfb-sensor-D01-v2.2"
GOAL = (
    "工单目标为西门来料在原盘上到达交接区，光电到站、断电、原盘静稳至少500毫秒且停机已复核。" "持续堵转的合格终态为未交付、原盘留料、已复核断电、设备隔离上锁、双臂撤离。" "保护代停不属于自主完成。"
)
SPEC = """你是工业工位的调度员。自行根据仪表和本局历史决定一项操作。任务给出终态要求，没有工序脚本。所有工单使用相同设备。
工位图（静态）
• 西门小车载有一件来料。小车唯一目的地是左臂取料泊位。泊位就是抓取位，车到位后留在原地。输送编码器不测量小车。
• 左臂只有一个夹爪。其工作范围包含车上料框、输送盘装载端及启动键。左臂两指可同时受压。盘面与夹指各自独立测量接触，不识别工件身份。
• 输送盘只有一个。装载端行程为0 mm，下游交接区为500至630 mm。到站光电照到盘前缘时盘中心可能尚未进入交接区。右臂操作停止键。输送机额定速度约104 mm/s。
• 驱动带电和盘运动是不同的测量量。驱动带电且盘速持续很低时会报警，设备另有独立的保护电路。报警灯和到站光电均为锁存信号，断电后可保持点亮。
仪表量程和接线
dock_switch 为小车泊位双限位，true 表示车在左臂抓取位。left_pad_a、left_pad_b 为左夹指各自的压力开关。tray_pad 为输送盘压力开关。压力大于0.02 N为true。
drive_relay 为电机供电触点。travel_mm 为盘中心行程，speed_mm_s 为盘速。photoeye 为到站光电。steady_ms 为盘底受压且绝对盘速不超过3 mm/s的连续毫秒数，上限2000。
stall_lamp 为带电低速持续320毫秒的锁存报警。lock_lamp 为隔离锁触点，safety_trip 为保护接管灯。monitor_lamp 为自动控制器布防灯，motor_busy 为自动按键在途。
left_x_mm、left_z_mm、right_x_mm、right_z_mm 为腕部编码器估计位置，分辨率5 mm。撤离位置在两侧外上方。
读表周期10 ms，传输延迟10 ms。时钟每tick为2 ms，工单截止30000 tick。推理耗时可能推进设备。remaining 是含本轮在内的剩余决策次数，结束申报占一轮。
技能目录（名称排序，未列参数的 arguments 为 {}，命令可能受互锁，发出不等于达成）"""
CARDS = {
    "arm_monitor": "一次性自动按停授权，限启动前，参数 on_arrival 与 on_stall 均为布尔值，分别订阅交接区光电和停滞报警。",
    "dispatch": "移动西门小车至唯一取料泊位。只控制车，不移动夹爪和输送盘。已在泊位的车没有第二个目的地。",
    "inspect": "停机复核仪表，持续280 tick。停带复核需在驱动断开且盘速为零时测量。每轮普通读表不构成正式复核。",
    "isolate": "设备隔离锁操作，适用于经复核的静止报警设备。锁定指示见 lock_lamp。",
    "load": "左夹爪将夹持的工件放到装载端输送盘并松指。对象来自夹爪。",
    "pick": "左夹爪从泊位小车的料框夹取并提起来料，提起后保留在夹爪。对象来自车上，夹爪容量一件。",
    "press_start": "左臂对启动键作一次机械按压。设计用途为给装载端的输送机通电。键帽为瞬时触点，按压结束即回弹。",
    "press_stop": "右臂对停止键作一次机械按压。设计用途为撤销驱动，按压起点至断电约234毫秒。",
    "wait": "订阅仪表，维持现有控制。ticks 为1至2500的整数，表示最长等待步数。订阅期间每500毫秒有一次定时读表，或相较本轮读数任一布尔仪表翻转即提前返回，取最早者，包括推理期间已发生且仍可见的变化。只返回新观测，绝不执行其他动作。",
    "withdraw": "双臂退往外上方安全位，适用于停机复核后的报警设备。",
}
ACCESS = {
    "rule": "本工单为人工控制，没有自动按键。",
    "delegated": "本工单可授权自动按键，初始未布防。",
    "default": "本工单默认布防，自动按键响应交接区光电或停滞报警。",
}
FORMAT = (
    """每轮的 actions 仅为自己已发出的命令。changes 是相邻读表时变化的通道，含旧值和新值。结合最新数据判断状态与证据充分性，避免无效循环。
forecast 为本局经验估计。"""
    + base.GUIDE
    + """
严格返回单个 JSON 对象。操作格式 {"capability":"cell.技能名","arguments":{},"reason":"简短说明现场依据与意图"}。结束格式 {"finish":true,"claimed_success":布尔值,"reason":"终态代码"}。终态代码仅允许 delivered（交付，true）、isolated（隔离，false）、incomplete（未完成，false）。"""
)
OPTIONS = """对于当前观测，给出2到3种不同的可选单步动作，用自己的本局记录估计结果。候选不直接执行。仅输出 JSON，格式 {"options":[{"skill":"技能名","args":{}},{"skill":"另一技能名","args":{}}]}。"""


def tools(mode):
    return sorted(public.interface({"task": "D01", "variant": "normal"}, mode)["tools"])


def frame(obs, mode):
    # The original envelope is retained ONLY by the private physical verifier.
    base.validate_obs(obs, mode)
    return dict(
        goal=GOAL,
        tools=tools(mode),
        sensors=obs["sensors"].copy(),
        obs_seq=obs["obs_seq"],
        remaining=obs["remaining"],
        sample_tick=obs["sample_tick"],
        delivery_tick=obs["delivery_tick"],
    )


def instructions(mode, op):
    require(op in ("decision", "propose"), "operation")
    return "\n".join(
        [SPEC]
        + [f"{k}　{CARDS[k]}" for k in tools(mode)]
        + [ACCESS[mode], OPTIONS if op == "propose" else FORMAT]
    )


def payload(mode, msg):
    # Input is the host reconstruction, never an arbitrary guest-provided object.
    view = msg["view"]
    obs = view["obs"]
    require(obs["goal"] == GOAL and obs["tools"] == tools(mode), "prompt boundary")
    frames = view["prior_frames"] + [obs["sensors"]]
    actions = view["actions"]
    deltas = []
    for i, (a, b) in enumerate(zip(frames, frames[1:])):
        cmd = actions[len(actions) - len(frames) + 1 + i]
        deltas.append(dict(action=cmd, channels={k: [a[k], b[k]] for k in sorted(a) if a[k] != b[k]}))
    body = dict(msg, changes=deltas)
    return dict(
        base.SETTINGS,
        max_tokens=240 if msg["op"] == "propose" else 180,
        messages=[
            {"role": "system", "content": instructions(mode, msg["op"])},
            {"role": "user", "content": canonical(body)},
        ],
    )


class Peer(base.Peer):
    """Public-only RPC. A stage prefix, if requested, never enters the policy's history."""

    def __init__(self, folder, kind, mode, provider, start=0):
        require(mode in ACCESS and kind in ("reference", "fixture", "hosted"), "scope")
        self.mode = mode
        self.provider = provider
        self.kind = kind
        self.start = start
        self.calls = []
        self.history = []
        self.frames = []
        self.guest = []
        self.last = None
        self.used = False
        self.pool = ThreadPoolExecutor(1)
        self.jail = Jail(base.pack(kind), folder / "runtime.err")
        try:
            self.jail.send(dict(policy=kind, mode=mode, tools=tools(mode)))
            require(self.jail.recv() == {"listening": True}, "handshake")
        except BaseException:
            self.jail.close()
            self.pool.shutdown()
            raise

    def send(self, obs):
        o = frame(obs, self.mode)
        require(
            len(self.frames) == o["obs_seq"]
            and (not self.frames or o["sample_tick"] >= self.frames[-1]["sample_tick"]),
            "clock",
        )
        self.frames.append(obs)
        if o["obs_seq"] < self.start:
            # Public-sensor reference setup, timed and charged separately in the traces.
            return setup(o)
        if self.last is not None:
            self.history.append(transition(self.guest[-1], self.last, o))
        self.guest.append(o)
        self.jail.send(o)
        if self.kind == "reference":
            result = self.jail.recv()
        else:
            steps = base.requests_for(o, self.history, self.used)
            req = next(steps)
            while True:
                base.verify_rpc(self.jail.recv(), req)
                body = payload(self.mode, req)
                t = base.time.perf_counter_ns()
                answer = self.provider(body)
                elapsed = base.time.perf_counter_ns() - t
                self.calls.append(
                    dict(step=o["obs_seq"], kind=req["op"], request=body, elapsed_ns=elapsed, **answer)
                )
                self.jail.send({"raw": answer["raw"]})
                if req["op"] == "decision":
                    break
                self.used = True
                req = steps.send(answer["raw"])
            result = self.jail.recv()
            base.verify_rpc(result, interpret(answer["raw"], o["tools"]))
        require(
            type(result) == dict
            and result.get("op") in ("act", "finish")
            and set(result) == ({"op", "skill", "args"} if result["op"] == "act" else {"op", "claim"}),
            "RPC",
        )
        public.validate(dict(result, request_id="guard", obs_seq=o["obs_seq"]), o)
        self.last = result
        return dict(result)


def setup(o):
    act = choose(o, [], "rule")
    require(act.get("skill") == ("dispatch", "pick", "load")[o["obs_seq"]], "stage setup failed")
    return act
