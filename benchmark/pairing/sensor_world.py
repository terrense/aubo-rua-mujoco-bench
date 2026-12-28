"""Episode-local empirical transitions for the D01 sensor-only agent.

This file is shipped alone in the policy sandbox. It has no imports, persistence,
clock, environment handles, callback, or access to other episodes. The caller
supplies only the completed prefix of observed transitions from this episode.
These estimates do not verify success or recommend an action.
"""

GUIDE = (
    "仅根据本回合相近面板读数下同一操作和参数的历史记录估计。"
    "samples 是样本数。unknown 表示未见，conflict 表示观测不一致。"
    "observed 的 changes 只列曾观察到的设备通道变化，不包含腕位与计时。"
    "空变化表不代表下次必然无效。模型不查询真实设备，也不判定任务成功。"
)

# Mirror the instrument contract without importing the device implementation.
_SWITCHES = (
    "dock_switch", "left_pad_a", "left_pad_b", "tray_pad", "drive_relay",
    "photoeye", "stall_lamp", "safety_trip", "lock_lamp", "monitor_lamp", "motor_busy",
)
_ENCODERS = (("travel_mm", 2), ("speed_mm_s", 5))
_WRISTS = ("left_x_mm", "left_z_mm", "right_x_mm", "right_z_mm")
_NUMBERS = tuple(k for k, _ in _ENCODERS) + _WRISTS + ("steady_ms",)
_FIELDS = frozenset(_SWITCHES + _NUMBERS)
_NO_ARGS = frozenset(("dispatch", "pick", "load", "inspect", "press_start",
                     "press_stop", "isolate", "withdraw"))
_MAX_TURNS = 48


def _check_sensors(frame):
    if (type(frame) is not dict or frame.keys() != _FIELDS
            or any(type(frame[k]) is not bool for k in _SWITCHES)
            or any(type(frame[k]) is not int or abs(frame[k]) > 100_000 for k in _NUMBERS)):
        raise ValueError("invalid public sensor frame")


def _check_action(skill, args):
    if type(skill) is not str or type(args) is not dict:
        raise ValueError("invalid action")
    if skill in _NO_ARGS and not args:
        return
    if (skill == "wait" and args.keys() == {"ticks"} and type(args["ticks"]) is int
            and 1 <= args["ticks"] <= 2500):
        return
    if (skill == "arm_monitor" and args.keys() == {"on_arrival", "on_stall"}
            and all(type(v) is bool for v in args.values())):
        return
    raise ValueError("unrecognised skill or parameters")


def _check_prefix(history, sensors):
    _check_sensors(sensors)
    if type(history) is not list or len(history) > _MAX_TURNS:
        raise ValueError("invalid history")
    expected = sensors
    for turn in reversed(history):
        if type(turn) is not dict or turn.keys() != {"before", "after", "skill", "args"}:
            raise ValueError("invalid transition")
        _check_sensors(turn["before"])
        _check_sensors(turn["after"])
        _check_action(turn["skill"], turn["args"])
        if turn["after"] != expected:
            raise ValueError("noncontiguous public history")
        expected = turn["before"]


def _changes(a, b):
    # Planning context is the sensed workpiece and machine. Pure robot
    # repositioning and the passage of time are not workpiece progress.
    changed = {k: b[k] for k in _SWITCHES if a[k] != b[k]}
    for name, tolerance in _ENCODERS:
        if abs(a[name] - b[name]) > tolerance:
            changed[name] = b[name]
    return changed


def needs_search(history, sensors):
    """Detect an actuator operation with no observable equipment response."""
    _check_prefix(history, sensors)
    if not history or history[-1]["skill"] in ("wait", "inspect", "arm_monitor"):
        return False
    if (any(sensors[k] for k in ("drive_relay", "motor_busy", "safety_trip", "stall_lamp"))
            or abs(sensors["speed_mm_s"]) > 5):
        return False
    return not _changes(history[-1]["before"], sensors)


def predict(history, sensors, options):
    """Return observations in proposal order, without accessing an environment.

    No extrapolation for unseen actions. An ambiguous transition abstains
    rather than averaging incompatible outcomes into a synthetic observation.
    """
    _check_prefix(history, sensors)
    if type(options) is not list or not 2 <= len(options) <= 3:
        raise ValueError("expected two or three options")
    result = []
    for i, option in enumerate(options):
        if type(option) is not dict or option.keys() != {"skill", "args"}:
            raise ValueError("invalid option")
        skill, args = option["skill"], option["args"]
        _check_action(skill, args)
        if option in options[:i]:
            raise ValueError("duplicate option")
        changes = [_changes(t["before"], t["after"]) for t in history
                   if t["skill"] == skill and t["args"] == args
                   and not _changes(t["before"], sensors)]
        status = "unknown"
        if changes:
            status = "observed" if all(x == changes[0] for x in changes) else "conflict"
        result.append(dict(skill=skill, args=dict(sorted(args.items())), status=status,
                           samples=len(changes), changes=changes[0] if status == "observed" else {}))
    return result
