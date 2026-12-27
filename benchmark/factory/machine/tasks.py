"""Public work orders, physical servo targets and feedback-only baseline."""
from math import pi

TASKS = {}


def register(code, title, goal, success, failure):
    TASKS[code] = dict(title=title, goal=goal, success=success, failure=failure)


register("M01", "带弹簧护盖的探针测点", "压住翻盖后探测绿色触点，先撤针再合盖。", "翻盖保持开启时持续触点接触，撤针后盖板自行复位。", "探针碰盖、未接触测点或开盖未复位。")
register("M02", "锁销抽屉深度校验", "先提锁销，抽至量规位置测量，收针、复位抽屉再落锁。", "量规持续接触校验块，收回后抽屉和锁销同时归零。", "带锁强拉、量规碰错位置或未归位。")
register("M03", "双耳卡口旋锁", "压入插芯，按工单方向转四分之一圈，轴向回拉验证锁止。", "压入后旋到规定角度，两侧凸耳均受到持续的回拉载荷。", "方向反、旋转高度错误或凸耳未受力。")
register("M04", "浮动毛坯的双侧对中", "在毛坯偏离的一侧推正，用对侧夹爪完成夹紧。", "毛坯归中，两爪持续对压且不超过额定夹紧力。", "夹持顺序错误、过载或只有一侧接触。")
register("M05", "弹簧组试压和回弹", "先轻压预载，再按工单压缩并保压，随后卸载检查回弹。", "接触预载、指定压缩量、卸压完全回弹均持续达标。", "超行程、跳过预载或未回弹。")
register("M06", "偏心凸轮升程检测", "按正向依次检测凸轮上升侧、峰顶和回落侧，再回到基圆。", "从动件与凸轮连续接触，各相位的停留升程达标。", "未到达规定行程、反转或快速通过测点。")
register(
    "M07", "重载台换撑", "用顶升缸举起承载台，伸出两侧托爪，降缸把重量交给托爪。", "先缸托举，再双托爪接管，最终缸头脱离、两侧持续承重。", "托爪撞入负载、少一侧、重物下落或缸未撤离。"
)
register("M08", "恒压刮片扫轨", "从工单指定端压住刮片，连续扫过整条导轨，再抬刀。", "接触力在规定范围，单向通过九个采样带并最终脱刀。", "漏扫、途中失压、超载或退刀不完全。")
register(
    "M09", "双闸互锁传递舱", "车间内闸接收密封舱，双闸闭合隔离后从外闸送出，最后封闭。", "内闸通过、双闸隔离、外闸通过和双闸复位依次达标。", "两闸同时开启、闸板夹料或未完成隔离。"
)
register("M10", "双索张力平吊", "同步预紧两索，试吊离台，随后平稳抬升到目标高度。", "两索均受力且横梁水平，离台试吊后稳定保持目标高度。", "偏吊失衡、绕过试吊或高度错误。")


def programs(code, p):
    # Each function maps a command to target positions, motion duration and settling duration.
    def cmd(label, t=0.31, hold=0.20, **targets):
        return label, targets, t, hold

    if code == "M01":
        return (
            "",
            dict(
                open_cover=cmd("压下护盖短臂", press=-0.107),
                close_cover=cmd("释放护盖短臂", 0.47, 2.85, press=0),
                probe_in=cmd("进针检测", 0.66, probe=-0.331),
                probe_out=cmd("退回探针", 0.66, probe=0),
            ),
        )
    if code == "M02":
        return (
            f"量规离原点 {1000*p['depth']:.2f} mm。",
            dict(
                unbolt=cmd("提锁销", bolt=0.086),
                bolt=cmd("放锁销", bolt=0),
                pull=cmd("抽至量规工位", 0.59, drawer=p["depth"]),
                push=cmd("抽屉复位", 0.59, drawer=0),
                gauge_in=cmd("下降量规", gauge=-0.105),
                gauge_out=cmd("收起量规", gauge=0),
            ),
        )
    if code == "M03":
        return (
            ("从上向下看逆时针。" if p["s"] > 0 else "从上向下看顺时针。"),
            dict(
                compress=cmd("压低插芯", axial=-0.105),
                pull_test=cmd("回拉试锁", axial=-0.078),
                extract=cmd("拔出插芯", axial=0),
                turn_ccw=cmd("逆时针到四分之一圈", 0.55, twist=pi / 2),
                turn_cw=cmd("顺时针到四分之一圈", 0.55, twist=-pi / 2),
            ),
        )
    if code == "M04":
        close = 0.138 - p["half"] + 0.0019
        return (
            f"毛坯宽 {p['half']*2000:.2f} mm。",
            dict(
                left_in=cmd("左爪向中心进给", 0.61, left=close),
                right_in=cmd("右爪向中心进给", 0.61, right=close),
                relax=cmd("两侧退开", left=0, right=0),
                over=cmd("两侧额外进给 7 mm", 0.61, left=close + 0.007, right=close + 0.007),
            ),
        )
    if code == "M05":

        def travel(v):
            return -0.052 - v * (1 + p["k"] / 4500.0)

        return (
            f"目标压缩 {1000*p['gap']:.2f} mm。",
            dict(
                preload=cmd("建立 7 mm 压缩预载", ram=travel(0.007)),
                test_load=cmd("压到工单标称行程", ram=travel(p["gap"])),
                limit_test=cmd("压到 55 mm 极限", ram=travel(0.055)),
                unload=cmd("卸压退回", 0.44, 0.38, ram=0),
            ),
        )
    if code == "M06":
        return (
            f"凸轮偏心距 {p['ecc']*1000:.2f} mm。",
            dict(
                rising=cmd("转至 90°", 0.6, cam=pi / 2),
                peak=cmd("转至 180°", 0.6, cam=pi),
                falling=cmd("转至 270°", 0.6, cam=1.5 * pi),
                home=cmd("转至 360°", 0.6, cam=2 * pi),
            ),
        )
    if code == "M07":
        return (
            f"台面总质量 {p['weight']:.3f} kg。",
            dict(
                lift=cmd("顶升缸进给", 0.64, jack=0.189),
                lower=cmd("顶升缸回撤", 0.72, jack=0),
                west_in=cmd("伸出左托爪", west=0.09),
                east_in=cmd("伸出右托爪", east=0.09),
                retract=cmd("退回托爪", west=0, east=0),
            ),
        )
    if code == "M08":
        return (
            (("由右向左。" if p["s"] > 0 else "由左向右。") + f"目标压力 {p['force']:.2f} N。"),
            dict(
                touch=cmd("下刀至标称压力", down=-0.049 - p["force"] / 4500),
                deep=cmd("下刀至两倍以上标称压力", down=-0.057),
                up=cmd("抬刀", down=0),
                right=cmd("向右横移", 1.45, sweep=0.176),
                left=cmd("向左横移", 1.45, sweep=-0.176),
            ),
        )
    if code == "M09":
        return (
            "",
            dict(
                in_open=cmd("升起内闸", inner=0.119),
                in_close=cmd("放下内闸", inner=0),
                out_open=cmd("升起外闸", outer=0.119),
                out_close=cmd("放下外闸", outer=0),
                admit=cmd("推至隔离舱中心", 0.66, 0.3, shuttle=0.205),
                dispatch=cmd("推至出口", 0.66, 0.3, shuttle=0.41),
            ),
        )
    if code == "M10":

        def target(h):
            return h + 0.007 + p["weight"] * 9.81 * (0.5 / 530 + 0.5 / 4500)

        h = target(p["height"])
        return (
            f"要求离台 {1000*p['height']:.2f} mm。",
            dict(
                tension=cmd("两侧预紧", a=0.009, b=0.009),
                trial=cmd("两侧同步试吊 30 mm", 0.46, 0.39, a=target(0.03), b=target(0.03)),
                hoist=cmd("同步提升至指定高度", 0.75, 0.41, a=h, b=h),
                left_only=cmd("仅提升左侧", 0.75, a=h),
                right_only=cmd("仅提升右侧", 0.75, b=h),
                land=cmd("同步落台", 0.8, a=0, b=0),
            ),
        )
    raise KeyError(code)


def choose(obs):
    """Use only public encoders and work order settings. No event or score lookup."""
    v = obs["encoder"]
    task = obs["station"]
    n = obs["last"]
    if obs["alarm"]:
        return "finish"
    if task == "M01":
        if n == "probe_out":
            return "close_cover"
        if n == "close_cover":
            return "finish"
        if v["angle"] > -0.84:
            return "open_cover"
        return "probe_out" if v["probe"] < -0.2 else "probe_in"
    if task == "M02":
        if n == "push":
            return "bolt"
        if n == "bolt":
            return "finish"
        if v["bolt"] < 0.078:
            return "unbolt"
        if n == "gauge_out":
            return "push"
        if v["drawer"] < 0.15:
            return "pull"
        return "gauge_out" if v["gauge"] < -0.09 else "gauge_in"
    if task == "M03":
        if n == "pull_test":
            return "finish"
        if v["axial"] > -0.099:
            return "compress"
        if abs(v["twist"]) < 1.5:
            return "turn_cw" if obs["clockwise"] else "turn_ccw"
        return "pull_test"
    if task == "M04":
        if v["left"] < 0.08 and v["right"] < 0.08:
            return "left_in" if v["offset"] < 0 else "right_in"
        if v["left"] < 0.08:
            return "left_in"
        return "right_in" if v["right"] < 0.08 else "finish"
    if task == "M05":
        if n == "unload":
            return "finish"
        if v["travel"] > -0.003:
            return "preload"
        return "test_load" if v["travel"] > -0.015 else "unload"
    if task == "M06":
        for x, name in zip([1.54, 3.10, 4.68, 6.25], ["rising", "peak", "falling", "home"]):
            if v["cam"] < x:
                return name
    if task == "M07":
        if n == "lower":
            return "finish"
        if v["platen"] < 0.13:
            return "lift"
        if v["west"] < 0.08:
            return "west_in"
        return "east_in" if v["east"] < 0.08 else "lower"
    if task == "M08":
        if n == "up":
            return "finish"
        if v["down"] > -0.045:
            return "touch"
        if n in ("left", "right"):
            return "up"
        return "left" if v["sweep"] > 0 else "right"
    if task == "M09":
        if v["pod"] < 0.1:
            return "in_open" if v["inner"] < 0.11 else "admit"
        if v["inner"] > 0.01:
            return "in_close"
        if v["pod"] < 0.32:
            return "out_open" if v["outer"] < 0.11 else "dispatch"
        return "out_close" if v["outer"] > 0.01 else "finish"
    if task == "M10":
        if v["a"] < 0.005:
            return "tension"
        if v["hoist"] < 0.018:
            return "trial"
        return "hoist" if v["hoist"] < 0.065 else "finish"
    return "finish"
