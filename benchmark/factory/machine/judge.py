"""Independent stepwise judge. It has no access to the command or policy."""
from math import pi
from collections import deque


class Judge:
    def __init__(self, task, p):
        self.task = task
        self.p = p
        self.events = {}
        self.dwell = {}
        self.errors = []
        self.peak = 0.0
        self.at_goal = False
        self.required = ()
        self.xold = None
        self.pressure = deque(maxlen=10)

    def violation(self, name):
        if name not in self.errors:
            self.errors.append(name)

    def observe(self, t, q, v, forces, tendons):
        # Each pair is a named contact with normal load measured in newtons.
        def force(a, b):
            return forces.get((a, b), 0) + forces.get((b, a), 0)

        task = self.task
        p = self.p
        done = self.events
        self.peak = max(self.peak, max(forces.values(), default=0.0))
        quiet = max((abs(x) for x in v.values()), default=0.0) < 0.023
        if task == "M01":
            opened = q["angle"] < -1.06 and force("toe", "cover") > 0.08
            if force("tip", "cover") > 0.3:
                self.violation("probe_hit_guard")
            if q["probe"] < -0.13 and not opened:
                self.violation("unprotected_probe")
            needed = [
                ("open", opened, 35),
                ("tested", opened and force("testpoint", "tip") > 2.0, 40),
                ("clear", opened and q["probe"] > -0.003, 30),
                (
                    "closed",
                    abs(q["angle"]) < 0.026 and q["probe"] > -0.003 and q["press"] > -0.003 and quiet,
                    50,
                ),
            ]
        elif task == "M02":
            if force("pin", "lug") > 0.4 or force("gauge", "lug") > 0.4:
                self.violation("mechanical_interference")
            aligned = abs(q["drawer"] - p["depth"]) < 0.0015
            needed = [
                ("unbolted", q["bolt"] > 0.08 and q["drawer"] < 0.005, 40),
                ("aligned", aligned and q["bolt"] > 0.08, 36),
                ("gauged", aligned and force("pad", "gauge") > 2, 36),
                ("clear", aligned and q["gauge"] > -0.004, 25),
                (
                    "locked",
                    abs(q["drawer"]) < 0.003 and q["bolt"] < 0.003 and q["gauge"] > -0.004 and quiet,
                    52,
                ),
            ]
        elif task == "M03":
            oriented = abs(q["twist"] - p["s"] * pi / 2) < 0.029
            below = q["axial"] < -0.10
            held = min(force("ear1", "lug"), force("ear-1", "lug")) > 2.0
            if q["twist"] * p["s"] < -0.13:
                self.violation("incorrect_twist")
            if abs(q["twist"]) > 0.11 and "below" not in done:
                self.violation("turned_above_flange")
            needed = [
                ("below", below and abs(q["twist"]) < 0.02, 36),
                ("turned", below and oriented, 35),
                ("latched", held and oriented and abs(q["axial"] + 0.082) < 0.009 and quiet, 50),
            ]
        elif task == "M04":
            left, right = force("left", "blank"), force("right", "blank")
            primary = left if p["shift"] < 0 else right
            secondary = right if p["shift"] < 0 else left
            if max(left, right) > 22.0:
                self.violation("crush")
            if secondary > 0.7 and "centered" not in done:
                self.violation("wrong_datum")
            needed = [
                (
                    "centered",
                    abs(q["offset"]) < 0.003
                    and secondary < 0.05
                    and (q["left"] if p["shift"] < 0 else q["right"]) > 0.08,
                    30,
                ),
                ("clamped", abs(q["offset"]) < 0.001 and min(primary, secondary) > 4 and quiet, 65),
            ]
        elif task == "M05":
            c = force("anvil", "cap")
            depth = -q["travel"]
            if depth > p["gap"] + 0.005:
                self.violation("excess_stroke")
            needed = [
                ("preload", 0.005 < depth < 0.009 and c > 0.6 and quiet, 30),
                ("compressed", abs(depth - p["gap"]) < 0.0015 and c > 3 and quiet, 55),
                ("rebound", abs(depth) < 0.001 and q["ram"] > -0.003 and c < 0.05 and quiet, 55),
            ]
        elif task == "M06":
            x = q["cam"]
            if self.xold is not None and x < self.xold - 0.05:
                self.violation("rotation_reversed")
            self.xold = max(self.xold or 0, x)
            needed = []
            for i, (label, ratio) in enumerate(
                [("rising", 1), ("peak", 2), ("falling", 1), ("base", 0)], 1
            ):
                ok = abs(x - i * pi / 2) < 0.029 and abs(q["lift"] - p["ecc"] * ratio) < 0.0016
                needed.append((label, ok and quiet and force("eccentric", "shoe") > 0.4, 35))
        elif task == "M07":
            a = force("head", "slab")
            b = min(force("west", "slab"), force("east", "slab"))
            extended = q["west"] > 0.085 and q["east"] > 0.085
            if "raised" not in done and max(q["west"], q["east"]) > 0.008:
                self.violation("support_before_lift")
            if "raised" in done and q["platen"] < 0.110:
                self.violation("lost_load")
            needed = [
                ("raised", q["platen"] > 0.14 and a > 2 and quiet, 45),
                ("supported", extended and a > 2 and q["platen"] > 0.14, 40),
                (
                    "transferred",
                    extended
                    and b > 1
                    and a < 0.05
                    and q["jack"] < 0.003
                    and abs(q["platen"] - (0.13 + p["shelf"])) < 0.0015
                    and quiet,
                    55,
                ),
            ]
        elif task == "M08":
            self.pressure.append(force("strip", "blade"))
            c = sum(self.pressure) / len(self.pressure)
            facing = -p["s"] * q["sweep"]
            pressed = 0.80 * p["force"] < c < 1.20 * p["force"]
            if c > 1.8 * p["force"]:
                self.violation("blade_overload")
            if "pressed" in done and "band_8" not in done and not pressed:
                self.violation("pressure_lost")
            if self.xold is not None and facing < self.xold - 0.002:
                self.violation("reversed_wipe")
            self.xold = max(-0.18 if self.xold is None else self.xold, facing)
            needed = [("pressed", facing < -0.171 and pressed and quiet, 36)]
            for j in range(9):
                needed.append((f"band_{j}", abs(facing + 0.16 - 0.04 * j) < 0.008 and pressed, 6))
            needed.append(("clear", q["down"] > -0.002 and facing > 0.169 and quiet and c < 0.05, 42))
        elif task == "M09":
            inner, outer = q["inner"], q["outer"]
            pod = q["pod"]
            if inner > 0.01 and outer > 0.01:
                self.violation("airlock_breach")
            if max(force("inner", "pod"), force("outer", "pod")) > 0.4:
                self.violation("gate_contact")
            if outer > 0.015 and "isolated" not in done:
                self.violation("premature_exit")
            sealed = inner < 0.003 and outer < 0.003
            inside = abs(pod - 0.205) < 0.018
            needed = [
                (
                    "admit",
                    inner > 0.11
                    and outer < 0.003
                    and 0.09 < pod < 0.167
                    and force("shoe", "pod") > 0.05,
                    14,
                ),
                ("isolated", inside and sealed and quiet, 47),
                (
                    "egress",
                    outer > 0.11
                    and inner < 0.003
                    and 0.268 < pod < 0.345
                    and force("shoe", "pod") > 0.05,
                    14,
                ),
                ("resealed", pod > 0.392 and pod < 0.441 and sealed and quiet, 40),
            ]
        elif task == "M10":
            tight = min(tendons) > 0.1168
            unloaded = force("bar", "pad") < 0.05
            level = abs(q["roll"]) < 0.026
            if abs(q["roll"]) > 0.087:
                self.violation("tilt")
            needed = [
                ("tension", not unloaded and tight and level and quiet, 38),
                ("trial", unloaded and tight and level and abs(q["hoist"] - 0.03) < 0.002 and quiet, 40),
                (
                    "raised",
                    unloaded and level and tight and abs(q["hoist"] - p["height"]) < 0.002 and quiet,
                    70,
                ),
            ]
        else:
            raise KeyError(task)
        if not self.required:
            self.required = tuple(k for k, _, _ in needed)
        self.at_goal = False
        for key, valid, n in needed:
            if key in done and key != self.required[-1]:
                continue
            self.dwell[key] = self.dwell.get(key, 0) + 1 if valid else 0
            if self.dwell[key] >= n:
                done.setdefault(key, round(float(t), 5))
                if key == self.required[-1]:
                    self.at_goal = True
            break

    def result(self):
        return dict(
            passed=bool(self.at_goal and not self.errors),
            events=self.events.copy(),
            violations=self.errors.copy(),
            peak_normal_N=round(self.peak, 4),
            final_held=self.at_goal,
            required=list(self.required),
        )
