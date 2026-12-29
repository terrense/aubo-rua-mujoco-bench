"""Common physical score, independent of the controller, action syntax and actor names."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Witness:
    """A trusted physics adapter supplies one sample after each fixed-duration integration tick."""

    contact: dict  # actor_id -> (any touch, confirmed opposing contacts)
    support: str  # source / air / intermediate / destination / other
    lifted: bool  # clear of support and above the transfer minimum
    settled_intermediate: bool
    settled_destination: bool
    errors: tuple = ()


class ProcessJudge:
    """Task-space state machine. A score never consumes policy observations or claimed success."""

    required_s = {"giver": 0.10, "both": 0.08, "on_A": 0.24, "receiver": 0.10, "placed": 0.50}

    def __init__(self, binding, route, dt, start_time=0.0):
        if route not in ("direct", "relay") or not isfinite(dt) or not 0 < dt <= 0.02:
            raise ValueError("unsupported task or sampling period")
        if not isfinite(start_time) or start_time < 0:
            raise ValueError("invalid simulation time")
        self.binding = binding
        self.route = route
        self.order = ("giver", "both" if route == "direct" else "on_A", "receiver", "placed")
        self.dt = float(dt)
        self.start = float(start_time)
        self.ticks = 0
        self.counts = {k: 0 for k in self.order}
        self.events = {}
        self.errors = []
        self.final = False

    def _violate(self, label):
        if label not in self.errors:
            self.errors.append(label)

    def observe(self, w):
        arms = self.binding.read(w.contact)
        if w.support not in {"air", "source", "intermediate", "destination", "other"}:
            raise ValueError("unknown support label")
        if not all(type(v) is bool for v in (w.lifted, w.settled_intermediate, w.settled_destination)):
            raise ValueError("contact and pose gates must be boolean")
        a, ga = arms["giver"]
        b, gb = arms["receiver"]
        self.ticks += 1
        for message in w.errors:
            self._violate(str(message))
        high = w.support == "air" and w.lifted
        stage = len(self.events)
        if self.route == "direct":
            if stage and (w.support != "air" and not (stage >= 3 and w.support == "destination")):
                self._violate("intermediate support")
            if 0 < stage < 3 and not (a or b):
                self._violate("loss during transfer")
        else:
            if ga and gb:
                self._violate("unexpected common hold")
            if stage == 1 and w.support not in ("air", "intermediate"):
                self._violate("wrong first support")
            if stage == 2 and w.support not in ("intermediate", "air"):
                self._violate("transfer bypass")
        if stage >= 3 and w.support not in ("air", "destination"):
            self._violate("wrong final support")
        ok = {
            "giver": high and ga and not b,
            "both": high and ga and gb,
            "on_A": w.support == "intermediate" and not a and not b and w.settled_intermediate,
            "receiver": high and gb and not a,
            "placed": w.support == "destination" and not a and not b and w.settled_destination,
        }
        for phase in self.order:
            self.counts[phase] = self.counts[phase] + 1 if ok[phase] else 0
        if stage < len(self.order):
            k = self.order[stage]
            if self.counts[k] * self.dt + 1e-12 >= self.required_s[k]:
                self.events[k] = round(self.start + self.ticks * self.dt, 6)
        self.final = bool(
            ok["placed"] and self.counts["placed"] * self.dt + 1e-12 >= self.required_s["placed"]
        )

    def grade(self, *, fixture_ok):
        gates = {k: k in self.events for k in self.order}
        gates["placed"] = gates["placed"] and self.final
        return dict(
            route=self.route,
            success=bool(all(gates.values()) and fixture_ok and not self.errors),
            events=dict(self.events),
            milestones=gates,
            fixture_ok=bool(fixture_ok),
            elapsed_s=round(self.dt * self.ticks, 6),
            violations=list(self.errors),
        )
