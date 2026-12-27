"""Physical drawbar, rotary index and passive anti-sway tasks."""
from math import pi, sqrt
from .core import Cell, BLUE, GOLD, MINT, WHITE, RED, STEEL, GREY, node, DT


class Hitch(Cell):
    def build(self):
        self.skills = {
            "approach": "伸臂让挂爪越过挂车",
            "lower": "降下挂爪",
            "tow": "向左牵引到工位",
            "release": "升起挂爪",
            "withdraw": "牵引机空载退出",
        }
        self.x0 = 0.125 + self.shift * 0.017
        self.track((0, 0), (0.51, 0.118))
        for y in [-0.096, 0.096]:
            self.mark((-0.176, y, 0.049), (0.074, 0.006, 0.003), MINT)
        tow = self.body("tug", (-0.308, 0, 0.109), (0.058, 0.061, 0.051), BLUE)
        self.joint(tow, "tractor", "x")
        self.box(tow, None, (0.123, 0, 0.119), (0.136, 0.018, 0.014), STEEL, False)
        self.box(tow, None, (0, 0, 0.079), (0.032, 0.026, 0.039), STEEL, False)
        hook = node(tow, "body", name="hook", pos=".250 0 .147", gravcomp=1)
        self.joint(hook, "hook_z", "z")
        self.box(hook, "pawl", (0, 0, 0), (0.011, 0.032, 0.042), RED, mass=0.21)
        c = self.body("trailer", (self.x0, 0, 0.103), (0.048, 0.064, 0.046), GOLD, mass=0.72)
        self.label(c, 0.046, 0.023)
        self.joint(c, "passive", "x", False, damp=3.0, frictionloss=0.62)

    def perform(self, k, a):
        if k in ("lower", "release"):
            self.move(a, 0.44, pause=0.21, hook_z=-0.142 if k == "lower" else 0.0)
        else:
            target = {"approach": self.x0 + 0.077 - 0.250, "tow": -0.367, "withdraw": -0.432}[k]
            self.move(a, 0.94, pause=0.27, tractor=target + 0.308)

    def observe(self):
        return dict(
            drawbar_x_mm=round(1000 * (-0.058 + self.q("tractor"))),
            trailer_x_mm=round(1000 * (self.x0 + self.q("passive"))),
            lowered=self.q("hook_z") < -0.09,
            tractor_mm=round(1000 * (-0.308 + self.q("tractor"))),
        )

    def expert(self, o):
        if o["trailer_x_mm"] < -0.1:
            if o["lowered"]:
                return "release"
            return "finish" if o["tractor_mm"] < -400 else "withdraw"
        if o["drawbar_x_mm"] < o["trailer_x_mm"] + 52:
            return "approach"
        return "tow" if o["lowered"] else "lower"

    def sample(self):
        x = self.x0 + self.q("passive")
        error = -0.058 + self.q("tractor") - x
        h = self.q("hook_z")
        if h < -0.097 and error < 0.03:
            self.fail("hook_on_wrong_side")
        if self.touching("trailer", "tug"):
            self.fail("truck_crash")
        if h < -0.115 and 0.062 < error < 0.09 and x > 0.08:
            self.event("engaged")
        self.dwell(
            "towing",
            self.touching("pawl", "trailer") and self.v("passive") < -0.08 and "engaged" in self.events,
            0.18,
        )
        parked = self.parked()
        self.dwell("dropped", parked and "towing" in self.events and h < -0.12)
        if "dropped" in self.events and abs(h) < 0.008 and self.stable("hook_z"):
            self.event("unhooked")
        self.dwell("tractor_clear", self.clear() and "unhooked" in self.events)

    def parked(self):
        return abs(self.x0 + self.q("passive") + 0.176) < 0.015 and self.stable("passive")

    def clear(self):
        return (
            self.parked()
            and abs(self.q("hook_z")) < 0.008
            and self.q("tractor") < -0.114
            and self.stable("tractor")
        )

    def success(self):
        return "tractor_clear" in self.events and self.clear()


class Indexer(Cell):
    def build(self):
        self.skills = {
            "index_a": "转盘分度至 A 压头",
            "index_b": "转盘分度至 B 压头",
            "press_a": "蓝色 A 压头下压并回弹",
            "press_b": "金色 B 压头下压并回弹",
            "home": "转回零号装卸位",
        }
        self.order = ["a", "b"] if self.sign > 0 else ["b", "a"]
        self.rad = 0.241 + self.shift * 0.024
        self.height = 0.13
        b = node(self.world, "body", name="rotor", pos="0 0 .064")
        self.joint(b, "phi", "z", rot=True, damp=0.06, kp=95, kv=4.2)
        node(b, "geom", type="cylinder", name="platter", size=".338 .021", rgba=GREY, mass=0.86)
        self.box(b, "clamp", (0, -self.rad, 0.043), (0.046, 0.05, 0.023), MINT, mass=0.23)
        self.box(b, None, (0, -0.099, 0.023), (0.006, 0.096, 0.0015), WHITE, False)
        self.completed = []
        self.peak = 0.0
        for s, k in [(1, "a"), (-1, "b")]:
            color = BLUE if s > 0 else GOLD
            x = self.rad * s
            ram = self.body("ram" + k, (x, 0, 0.225), (0.03, 0.031, 0.054), color, mass=0.42, grav=True)
            self.joint(ram, k, "z", kp=2400, kv=70)
            self.mark((x, 0.085, 0.287), (0.043, 0.128, 0.019), STEEL)
            self.mark((x, 0.199, 0.2), (0.028, 0.026, 0.087), GREY)
            self.mark((x, 0.174, 0.315), (0.021, 0.026, 0.01), color)

    def perform(self, k, a):
        if k.startswith("press"):
            key = k[-1]
            self.move(a, 0.23, 0.13, **{key: -0.045})
            self.move(a, 0.24, 0.20, **{key: 0.0})
        else:
            self.move(a, 1.07, 0.32, phi={"index_a": pi / 2, "index_b": -pi / 2, "home": 0.0}[k])

    def observe(self):
        return dict(
            job_order=list(self.order),
            angle_deg=round(self.q("phi") * 180 / pi),
            completed=list(self.completed),
            stroke_mm=[round(-1000 * self.q(i)) for i in ("a", "b")],
        )

    def expert(self, o):
        if len(o["completed"]) == 2:
            return "finish" if abs(o["angle_deg"]) < 2 else "home"
        key = o["job_order"][len(o["completed"])]
        target = 90 if key == "a" else -90
        return ("press_" if abs(target - o["angle_deg"]) < 2 else "index_") + key

    def sample(self):
        w = self.v("phi")
        for k in ["a", "b"]:
            hit = self.touching("clamp", "ram" + k)
            if hit and abs(w) > 0.08:
                self.fail("press_while_indexing")
            if self.q(k) < -0.043:
                self.fail("unbacked_stroke")
            self.dwell("formed_" + k, hit and -0.042 < self.q(k) < -0.038 and abs(w) < 0.05, 0.085)
            if "formed_" + k in self.events and k not in self.completed:
                if k != self.order[len(self.completed)]:
                    self.fail("reverse_process")
                self.completed.append(k)
            self.peak = max(self.peak, -self.q(k))
        self.dwell("home", self.at_home())

    def at_home(self):
        return (
            self.completed == self.order
            and abs(self.q("phi")) < 0.01
            and self.stable("phi", "a", "b")
            and min(self.q(k) for k in ("a", "b")) > -0.001
        )

    def success(self):
        return "home" in self.events and self.at_home()


class Crane(Cell):
    def build(self):
        self.skills = {
            "sprint": "0.65 秒快速横移",
            "shaped": "采用双脉冲整形横移",
            "retract": "空中返回起点",
            "wait": "等待 0.5 秒确认摆角稳定",
        }
        self.x0 = -0.298 + self.shift * 0.045
        self.target = 0.295
        self.length = 0.262 + self.sign * 0.031
        self.track((0, 0), (0.471, 0.103))
        self.mark((self.target, 0, 0.048), (0.044, 0.082, 0.002), MINT)
        self.mark((0, 0, 0.507), (0.473, 0.029, 0.021), GREY)
        for x in [-0.466, 0.466]:
            self.mark((x, 0, 0.239), (0.022, 0.025, 0.247), STEEL)
        car = self.body("trolley", (self.x0, 0, 0.449), (0.051, 0.048, 0.033), BLUE, 0.89)
        self.joint(car, "slide", "x", kp=3250, kv=121)
        rope = node(car, "body", name="rope", pos="0 0 -.036")
        self.joint(rope, "sway", "y", False, True, damp=0.024)
        size = self.length
        self.box(rope, None, (0, 0, -size * 0.5), (0.004, 0.004, size * 0.5), WHITE, False, mass=0.019)
        self.box(rope, "load", (0, 0, -size), (0.043, 0.049, 0.044), GOLD, mass=0.42)
        self.peak = 0.0

    def perform(self, k, a):
        if k == "wait":
            self.hold(a, 0.50)
            return
        if k != "shaped":
            self.move(a, 0.65, slide=self.target - self.x0 if k == "sprint" else 0.0)
            return
        # Two half-amplitude smooth ramps separated by the half period of the pendulum.
        delay = pi * sqrt(self.length / 9.81)
        span = 1.72
        j = self._u["slide"]
        start = self.d.ctrl[j]

        def phase(x):
            t = max(0.0, min(1.0, x / span))
            return t * t * (3 - 2 * t)

        for i in range(round((span + delay) / DT) + 1):
            t = i * DT
            self.d.ctrl[j] = start + (self.target - self.x0 - start) * 0.5 * (
                phase(t) + phase(t - delay)
            )
            a()
        self.hold(a, 0.26)

    def observe(self):
        return dict(
            x_mm=round(1000 * (self.x0 + self.q("slide"))),
            angle_deg=round(self.q("sway") * 180 / pi, 2),
            peak_deg=round(self.peak * 180 / pi, 2),
            rod_mm=round(self.length * 1000),
            docked=bool(self.at_goal()),
        )

    def expert(self, o):
        if o["x_mm"] < 200:
            return "shaped"
        return "finish" if o["docked"] else "wait"

    def sample(self):
        angle = abs(self.q("sway"))
        self.peak = max(self.peak, angle)
        if angle > 0.18:
            self.fail("excess_sway")
        if abs(self.pos("load")[0]) < 0.02:
            self.event("over_span")
        self.dwell("steady", "over_span" in self.events and self.at_goal(), 0.11)

    def at_goal(self):
        return (
            abs(self.pos("load")[0] - self.target) < 0.011
            and abs(self.q("sway")) < 0.027
            and abs(self.v("sway")) < 0.115
            and self.stable("slide")
        )

    def success(self):
        return "steady" in self.events and self.at_goal()

    def grade(self):
        return {**super().grade(), "peak_sway_rad": round(self.peak, 7)}
