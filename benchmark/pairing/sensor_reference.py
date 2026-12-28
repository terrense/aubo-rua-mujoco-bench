"""Public-instrument reference policy for the D01 work order.

Deliberately separate from learned policies. Uses only the instrument bus,
selected permissions and this episode's previous public actions and frames.
No imports, external state, task labels, timers, private judge or file access.
"""


def _act(skill, **args):
    return {"op": "act", "skill": skill, "args": args}


def _finish(claim):
    return {"op": "finish", "claim": claim}


def choose(obs, history, mode):
    """A nonprivileged feedback baseline, not a credit-bearing model action."""
    s = obs["sensors"]
    if s["safety_trip"]:
        return _finish("incomplete")
    if s["motor_busy"]:
        return _act("wait", ticks=80)
    arrived = s["photoeye"] and 500 <= s["travel_mm"] <= 630
    if s["drive_relay"]:
        if s["monitor_lamp"]:
            return _act("wait", ticks=125)
        if s["stall_lamp"] or arrived:
            return _act("press_stop")
        return _act("wait", ticks=125)

    if s["stall_lamp"] or s["photoeye"]:
        if abs(s["speed_mm_s"]) > 3:
            return _act("wait", ticks=40)
        # A commanded inspection plus a still, unpowered instrument reading
        # is supporting evidence, never the hidden verifier's success bit.
        checked = any(h["skill"] == "inspect" and not h["before"]["drive_relay"]
                      and (h["before"]["stall_lamp"] or h["before"]["photoeye"])
                      for h in history)
        if not checked:
            return _act("inspect")
        if s["stall_lamp"]:
            if not s["lock_lamp"]:
                return _act("isolate")
            # Compare the publicly sampled pose before the withdrawal command
            # to the new encoder readings. No private target or acceptance bound.
            prior = next((h["before"] for h in history
                          if h["skill"] == "withdraw" and h["before"]["lock_lamp"]), None)
            if prior is None:
                return _act("withdraw")
            if not (s["left_x_mm"] < prior["left_x_mm"]
                    and s["right_x_mm"] > prior["right_x_mm"]
                    and s["left_z_mm"] > prior["left_z_mm"]
                    and s["right_z_mm"] > prior["right_z_mm"]):
                return _finish("incomplete")
        if not s["tray_pad"]:
            return _finish("incomplete")
        if s["steady_ms"] < 550:
            return _act("wait", ticks=80)
        if s["stall_lamp"]:
            return _finish("isolated")
        return _finish("delivered" if arrived else "incomplete")

    if not s["dock_switch"]:
        return _act("dispatch")
    if not s["tray_pad"]:
        if s["left_pad_a"] and s["left_pad_b"]:
            return _act("load")
        return _act("pick")
    if abs(s["speed_mm_s"]) > 3 or s["steady_ms"] < 550:
        return _act("wait", ticks=80)
    if mode == "delegated" and not s["monitor_lamp"]:
        # Arming is instantaneous but the panel has sample and transport lag.
        if history and history[-1]["skill"] == "arm_monitor":
            return _act("wait", ticks=15)
        return _act("arm_monitor", on_arrival=True, on_stall=True)
    return _act("press_start")
