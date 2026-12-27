"""Discharge, buffers and mobile hardware."""
from math import pi
from .core import Cell, BLUE, GOLD, MINT, WHITE, RED, STEEL, GREY


class Tipper(Cell):
    def build(self):
        self.skills = {"send": "送满载翻斗到右侧卸货台", "tip": "向右倾倒", "level": "翻斗回平", "return": "空车回原位"}
        self.x0 = -0.288 + self.shift * 0.034
        self.track((-0.147, 0), (0.338, 0.11))
        b = self.body("bucket", (self.x0, 0, 0.242), (0.116, 0.103, 0.014), BLUE)
        self.joint(b, "trolley", "x")
        self.joint(b, "tilt", "y", rot=True, kp=77, kv=2.9, damp=0.065)
        self.box(b, "back", (-0.111, 0, 0.049), (0.005, 0.094, 0.04), WHITE)
        self.box(b, None, (0, 0, -0.018), (0.016, 0.115, 0.014), GOLD, False)
        b = self.body(
            "load",
            (self.x0, 0, 0.295),
            (0.038, 0.055, 0.038),
            GOLD,
            mass=0.14,
            friction=".48 .002 .0001",
        )
        self.joint(b, "x", "x", False, damp=0.02)
        self.joint(b, "z", "z", False, damp=0.02)
        self.joint(b, "spin", "y", False, True, damp=0.002)
        self.label(b, 0.038)
        self.static("catch", (0.329, 0, 0.049), (0.186, 0.136, 0.018), MINT)
        for x in [0.132, 0.525]:
            self.static(
                "wall" + str(x),
                (x, 0, 0.068 if x < 0.2 else 0.125),
                (0.009, 0.13, 0.028 if x < 0.2 else 0.078),
                GREY,
            )
        self.static("under", (-0.172, 0, -0.003), (0.31, 0.136, 0.02), RED)

    def perform(self, k, a):
        if k in ("send", "return"):
            self.move(a, 1.09, trolley=0.045 - self.x0 if k == "send" else 0.0)
        else:
            self.move(a, 0.68, pause=0.73, tilt=1.18 if k == "tip" else 0.0)

    def observe(self):
        return dict(
            at_home=abs(self.q("trolley")) < 0.012,
            tip_deg=round(self.q("tilt") * 180 / pi),
            in_bucket=self.touching("bucket", "load") or self.q("x") < 0.02,
            in_bin=self.touching("load", "catch"),
        )

    def expert(self, o):
        if o["in_bin"]:
            return "level" if o["tip_deg"] > 10 else "finish" if o["at_home"] else "return"
        return "send" if o["at_home"] else "tip"

    def sample(self):
        x = self.x0 + self.q("trolley")
        if abs(x - 0.045) < 0.01 and self.touching("load", "bucket") and abs(self.q("tilt")) < 0.05:
            self.event("loaded_arrival")
        if abs(self.q("tilt")) > 0.18:
            if "loaded_arrival" not in self.events or abs(x - 0.045) > 0.02:
                self.fail("tilt_outside_station")
            self.event("inclined")
        if self.touching("under", "load") or self.touching("bucket", "wall0.132"):
            self.fail("spillage_or_collision")
        self.dwell("settled", self.in_bin())
        if self.v("trolley") < -0.06 and ("settled" not in self.events or abs(self.q("tilt")) > 0.06):
            self.fail("return_before_empty")
        self.dwell("home", "settled" in self.events and self.at_home())

    def in_bin(self):
        return self.touching("load", "catch") and self.stable("x", "z", "spin", eps=0.05)

    def at_home(self):
        return (
            abs(self.q("trolley")) < 0.008
            and abs(self.q("tilt")) < 0.025
            and self.stable("trolley", "tilt")
        )

    def success(self):
        return (
            all(e in self.events for e in ("loaded_arrival", "inclined", "settled", "home"))
            and self.in_bin()
            and self.at_home()
        )


class Meter(Cell):
    def build(self):
        self.skills = {
            "out_open": "升起下游闸",
            "out_close": "降下下游闸",
            "in_open": "升起上游闸",
            "in_close": "降下上游闸",
            "wait": "等待积放小车靠闸",
        }
        self.track((0, 0), (0.458, 0.11))
        for name, x, color in [("front", 0.042, GOLD), ("rear", -0.224 + self.shift * 0.041, BLUE)]:
            b = self.body(name, (x, 0, 0.097), (0.043, 0.065, 0.044), color, mass=0.25)
            self.label(b, 0.044)
            self.joint(b, name, "x", False, damp=4.1, stiffness=2.6, springref=1.0)
        for name, x in [("out", 0.12), ("in", -0.081)]:
            b = self.body(name, (x, 0, 0.105), (0.012, 0.082, 0.051), STEEL, mass=0.52, grav=True)
            self.joint(b, name, "z")
            self.box(b, None, (0, 0, 0.052), (0.009, 0.056, 0.001), RED, False)
        self.static("end", (0.406, 0, 0.105), (0.015, 0.079, 0.055), MINT)

    def perform(self, k, a):
        if k == "wait":
            self.hold(a, 0.48)
        else:
            key, state = k.split("_")
            self.move(
                a,
                0.25,
                pause=0.86 if state == "open" else 0.16,
                **{key: 0.121 if state == "open" else 0.0}
            )

    def observe(self):
        return dict(
            delivered=self.touching("front", "end"),
            queued=self.touching("rear", "out"),
            outlet_open=self.q("out") > 0.096,
            inlet_open=self.q("in") > 0.096,
            primed=self.touching("front", "out") and self.touching("rear", "in"),
        )

    def expert(self, o):
        if not o["delivered"]:
            return "out_open" if o["primed"] else "wait"
        if o["outlet_open"]:
            return "out_close"
        if o["queued"]:
            return "in_close" if o["inlet_open"] else "finish"
        return "in_open"

    def sample(self):
        if min(self.q("out"), self.q("in")) > 0.04:
            self.fail("double_release")
        if self.touching("rear", "front") or self.pos("rear")[0] > 0.09:
            self.fail("queue_overrun")
        self.dwell("both_held", self.touching("front", "out") and self.touching("rear", "in"))
        self.dwell(
            "one_released",
            "both_held" in self.events
            and self.touching("front", "end")
            and self.touching("rear", "in"),
        )
        self.dwell("replenished", "one_released" in self.events and self.ready())

    def ready(self):
        return (
            self.touching("front", "end")
            and self.touching("rear", "out")
            and max(abs(self.q(i)) for i in ("in", "out")) < 0.005
            and self.stable("front", "rear")
        )

    def success(self):
        return "replenished" in self.events and self.ready()


class Parking(Cell):
    def build(self):
        self.skills = {
            "north": "借北侧通道绕行",
            "south": "借南侧通道绕行",
            "cross": "横穿到东侧",
            "align": "纵移至停车带中线",
            "rotate": "车身转到纵向",
        }
        self.goal = 0.326 + self.shift * 0.027
        self.track((-0.044, 0), (0.485, 0.421))
        b = self.body("agv", (-0.355, 0, 0.105), (0.101, 0.059, 0.05), BLUE, mass=1.4)
        self.joint(b, "x", "x")
        self.joint(b, "y", "y")
        self.joint(b, "yaw", "z", rot=True, damp=0.06, kp=86, kv=3.5)
        self.box(b, None, (0.08, 0, 0.051), (0.015, 0.056, 0.003), WHITE, False)
        self.label(b, 0.05)
        self.static("rack", (-0.03, 0, 0.155), (0.123, 0.164, 0.136), GOLD)
        self.static("closed", (-0.03, -self.sign * 0.29, 0.092), (0.116, 0.124, 0.068), RED)
        for s in [-1, 1]:
            self.mark((self.goal + s * 0.079, 0, 0.051), (0.003, 0.13, 0.002), MINT)
            self.mark((self.goal, s * 0.128, 0.051), (0.079, 0.003, 0.002), MINT)
        self.track((self.goal, 0), (0.073, 0.12), "y", z=0.049)

    def perform(self, k, a):
        if k == "cross":
            self.move(a, 1.1, x=self.goal + 0.355)
        elif k == "rotate":
            self.move(a, 0.65, 0.42, yaw=pi / 2)
        else:
            self.move(a, 0.65, y={"north": 0.303, "south": -0.303, "align": 0}[k])

    def observe(self):
        return dict(
            open_lane="north" if self.sign > 0 else "south",
            x_mm=round((-0.355 + self.q("x")) * 1000),
            y_mm=round(self.q("y") * 1000),
            heading_deg=round(self.q("yaw") * 180 / pi),
        )

    def expert(self, o):
        if o["x_mm"] < 0:
            return "cross" if abs(o["y_mm"]) > 200 else o["open_lane"]
        if abs(o["y_mm"]) > 100:
            return "align"
        return "finish" if o["heading_deg"] > 84 else "rotate"

    def sample(self):
        if self.touching("agv", "rack") or self.touching("agv", "closed"):
            self.fail("vehicle_impact")
        if abs(self.q("x") - 0.325) < 0.055 and self.q("y") * self.sign > 0.235:
            self.event("bypass")
        self.dwell("all_corners_inside", "bypass" in self.events and self.parked())

    def parked(self):
        from math import sin, cos

        angle = self.q("yaw")
        x, y = abs(-0.355 + self.q("x") - self.goal), abs(self.q("y"))
        c, s = abs(cos(angle)), abs(sin(angle))
        return (
            x + 0.101 * c + 0.059 * s < 0.076
            and y + 0.101 * s + 0.059 * c < 0.125
            and self.stable("x", "y", "yaw")
        )

    def success(self):
        return "all_corners_inside" in self.events and self.parked()
