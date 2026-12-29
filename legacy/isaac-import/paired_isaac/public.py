"""Standalone public policies for paired development runs. Standard library only."""
from __future__ import annotations
from secrets import token_hex

INSTRUCTION = {
    "D01": ("Bring the incoming load from the cart. Deliver it through the window on its "
            "original carrier. Stop and confirm stable arrival. If persistent blockage is "
            "confirmed, isolate the line, withdraw both arms and report non-delivery."),
    "D06": ("Start the loaded line. Confirm a persistent stall, stop, check isolation, "
            "withdraw both arms and report non-delivery."),
    "C04": ("Dock the cart, weigh the item and retain it on the scale if over 60 g. "
            "Return a lighter item to the cart."),
    "B01": ("Pick up the microphone with i10H, transfer it in free space with at least "
            "80 ms of overlapping grip. Deliver to B using i5H."),
    "H02": ("Weigh both articles, remove the lighter article to the red reject zone and leave the heavier one on its scale."),
}

SKILLS = {
    "D01": ("inbound", "pick", "place", "start", "stop", "withdraw", "verify"),
    "D06": ("check_load", "start", "confirm", "stop", "withdraw", "verify"),
    "C04": ("inbound", "pick", "place", "weigh", "reload", "retain", "verify"),
    "B01": ("pick", "present", "receive", "release", "deliver", "verify"),
    "H02": ("weigh", "pick_left", "pick_right", "reject", "verify"),
}


def act(skill):
    return {"op": "act", "skill": skill, "args": {}}


def finish(claim):
    return {"op": "finish", "claim": claim}


def abort(reason):
    return {"op": "abort", "reason": reason}


def observe():
    return {"op": "observe"}


class Policy:
    """State belongs to a single episode. No simulator or case handles."""
    def __init__(self, mode):
        if mode not in ("feedback", "open_loop", "masked", "category"):
            raise ValueError("unsupported public policy")
        self.mode = mode
        self.task = None
        self.plan = []
        self.samples = []
        self.starts = 0
        self.isolate = False
        self.claim = None

    def __call__(self, obs):
        request = self.choose(obs)
        if request.get("skill") == "start":
            self.starts += 1
        return dict(request, request_id=token_hex(12), obs_seq=obs["obs_seq"])

    def choose(self, obs):
        if self.task is None:
            self.task = obs["task"]
            self.plan = self.initial_plan(obs)
        if self.mode == "open_loop":
            # Subsequent messages provide the transport sequence only.
            return self.plan.pop(0) if self.plan else abort("plan_exhausted")
        if obs["receipt"] and obs["receipt"]["status"] != "completed":
            return abort("interlock")
        if self.plan:
            return self.plan.pop(0)
        sensors = obs["sensors"]
        if self.task in ("D01", "D06"):
            return self.conveyor(sensors, obs["receipt"], obs["tick"])
        if self.claim:
            return finish(self.claim)
        if self.task == "C04":
            mass = sensors.get("scale_g")
            if self.mode == "category":
                heavy = sensors["appearance"] in ("microphone", "hammer", "milk-box")
            else:
                heavy = mass > 60 if mass is not None else True
            self.claim = "retained" if heavy else "reloaded"
            self.plan = [act("verify")]
            if not heavy:
                self.plan.insert(0, act("reload"))
                return act("pick")
            return act("retain")
        if self.task == "H02":
            masses = sensors.get("scale_g")
            if self.mode == "category":
                side = "left" if sensors["appearance"][0] != "box" else "right"
            else:
                side = "right" if masses is None or masses[1] < masses[0] else "left"
            self.claim = "rejected_" + side
            self.plan = [act("reject"), act("verify")]
            return act("pick_" + side)
        return finish("delivered")

    def initial_plan(self, obs):
        prefix = {
            "D01": ["inbound", "pick", "place", "start"],
            "D06": ["check_load", "start"],
            "C04": ["inbound", "pick", "place", "weigh"],
            "H02": ["weigh"],
            "B01": ["pick", "present", "receive", "release", "deliver", "verify"],
        }
        plan = list(map(act, prefix[self.task]))
        if self.mode == "open_loop":
            # Freeze the entire plan at reset, with no payload from a subsequent frame.
            if self.task == "D01":
                plan += [observe() for _ in range(16)] + [act("stop"), act("verify")]
            elif self.task == "D06":
                plan += [observe() for _ in range(7)] + [act("stop"), observe(),
                        act("withdraw"), act("verify"), finish("isolated")]
                return plan
            elif self.task == "C04":
                return plan + [act("retain"), act("verify"), finish("retained")]
            elif self.task == "H02":
                return plan + [act("pick_right"), act("reject"), act("verify"), finish("rejected_right")]
            plan.append(finish("delivered"))
        return plan

    def conveyor(self, s, receipt, tick):
        last = receipt["action"]
        if last == "verify":
            if self.isolate:
                return finish("isolated") if s["arms_clear"] and not s["drive_enabled"] else abort("unsafe")
            if (s["optical_latched"] and s["center_in_pick_window"] and s["motion_stopped"]
                    and not s["drive_enabled"] and s["on_tray"]):
                return finish("delivered")
            return abort("arrival_unconfirmed")
        if s["drive_enabled"]:
            if s.get("alarm") == "jam":
                if last == "confirm" and s["motion_stopped"]:
                    self.isolate = True
                    return act("stop")
                return act("confirm")
            if s["optical_latched"]:
                return act("stop")
            if not s["motion_stopped"]:
                self.samples.clear()
            else:
                self.samples.append((tick, s["encoder_mm"]))
                if (tick - self.samples[0][0] >= 250
                        and max(x for _, x in self.samples) - min(x for _, x in self.samples) <= 1):
                    self.isolate = True
                    return act("stop")
                self.samples = self.samples[-3:]
            return observe()
        if last == "start" and self.starts < 2 and s["on_tray"] and s["motion_stopped"]:
            return act("start")
        if self.isolate:
            if last == "stop" and self.task == "D01":
                return observe()
            if not s["motion_stopped"] or not s["on_tray"]:
                return abort("isolation_unconfirmed")
            if last != "withdraw":
                return act("withdraw")
            return act("verify")
        return act("verify") if last == "stop" else abort("no_drive")
