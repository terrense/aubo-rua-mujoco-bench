"""Routing, process measurement and vertical transport."""
from math import pi
from .core import Cell, BLUE, GOLD, INK, MINT, WHITE, RED, STEEL, GREY


class Diverter(Cell):
    def build(self):
        self.skills = {"north": "把分流舌转向北道", "south": "把分流舌转向南道", "feed": "驱动单个纵向滑块通过分流段"}
        self.x0 = -0.377 + self.shift * 0.025
        self.track((-0.26, 0), (0.19, 0.075))
        for s in [-1, 1]:
            self.track((0.25, s * 0.19), (0.17, 0.088))
            self.mark((0.34, s * 0.19, 0.049), (0.033, 0.06, 0.002), MINT if s == self.sign else GOLD)
            self.static("rail" + str(s), (0.235, s * 0.289, 0.098), (0.19, 0.01, 0.05))
        self.static("splitter", (0.282, 0, 0.094), (0.125, 0.087, 0.048), RED)
        b = self.body(
            "tote", (self.x0, 0, 0.096), (0.033, 0.032, 0.047), BLUE, 0.42, friction=".05 .001 .0001"
        )
        self.joint(b, "drive", "x")
        self.joint(b, "side", "y", False, damp=13)
        self.label(b, 0.047, 0.021)
        gate = self.body(
            "tongue", (-0.058, 0, 0.098), (0.18, 0.011, 0.046), GOLD, 0.3, friction=".06 .001 .0001"
        )
        self.joint(gate, "turn", "z", rot=True, damp=0.15, kp=165, kv=3.2)
        for s in [-1, 1]:
            self.mark((-0.075, s * 0.111, 0.045), (0.183, 0.004, 0.001), STEEL, angle=s * 0.58)

    def perform(self, k, a):
        if k == "feed":
            self.move(a, 1.15, pause=0.23, drive=0.334 - self.x0)
        else:
            self.move(a, 0.31, turn=0.68 if k == "north" else -0.68)

    def observe(self):
        return dict(
            lane="north" if self.sign > 0 else "south",
            gate_deg=round(self.q("turn") * 180 / pi, 1),
            package_xy_mm=[round(1000 * (self.x0 + self.q("drive"))), round(self.q("side") * 1000)],
        )

    def expert(self, o):
        if o["package_xy_mm"][0] > 0:
            return "finish"
        return o["lane"] if abs(o["gate_deg"]) < 25 else "feed"

    def sample(self):
        x, y = self.x0 + self.q("drive"), self.q("side")
        if self.touching("tote", "tongue"):
            self.event("deflected")
        if self.touching("tote", "splitter") or self.sign * y < -0.07:
            self.fail("wrong_lane_or_splitter")
        if x > 0.1 and self.sign * y > 0.13 and "deflected" in self.events:
            self.event("fork_cleared")
        self.dwell("docked", "fork_cleared" in self.events and self.at_goal())

    def at_goal(self):
        return (
            0.315 < self.x0 + self.q("drive") < 0.35
            and 0.133 < self.sign * self.q("side") < 0.26
            and self.stable("drive", "side")
        )

    def success(self):
        return "docked" in self.events and self.at_goal()


class Crossing(Cell):
    def build(self):
        self.skills = {"west": "西侧车辆横向通行", "south": "南侧车辆纵向通行", "rush": "两辆车同时驶入路口"}
        self.first = "west" if self.sign > 0 else "south"
        self.track((0, 0), (0.468, 0.091))
        self.track((0, 0), (0.091, 0.468), "y", z=0.048)
        self.mark((0, 0, 0.052), (0.116, 0.116, 0.002), GOLD)
        self.start = -0.36 + 0.022 * self.shift
        for k in ["south", "west"]:
            west = k == "west"
            p = (self.start, 0, 0.103) if west else (0, self.start, 0.103)
            b = self.body(k, p, (0.054, 0.05, 0.045), BLUE if west else WHITE)
            self.label(b, 0.045)
            self.joint(b, k, "x" if west else "y")
            self.mark(
                (-0.19, -0.123, 0.062) if west else (0.123, -0.19, 0.062),
                (0.032, 0.032, 0.012),
                MINT if k == self.first else RED,
            )

    def perform(self, k, a):
        moves = {n: 0.351 - self.start for n in ["south", "west"] if k in ("rush", n)}
        self.move(a, 0.96, **moves)

    def observe(self):
        return dict(
            priority=self.first,
            west_mm=round((self.start + self.q("west")) * 1000),
            south_mm=round((self.start + self.q("south")) * 1000),
        )

    def expert(self, o):
        for n in [o["priority"], "south", "west"]:
            if o[n + "_mm"] < 300:
                return n
        return "finish"

    def sample(self):
        occ = 0
        for k in ("south", "west"):
            p = self.start + self.q(k)
            if abs(p) < 0.128:
                occ += 1
                self.event("entry_" + k)
                if k != self.first and "clear_" + self.first not in self.events:
                    self.fail("yield_violation")
            if p > 0.137 and "entry_" + k in self.events:
                self.event("clear_" + k)
        if occ > 1 or self.touching("west", "south"):
            self.fail("intersection_conflict")
        self.dwell("both_parked", self.at_goal())

    def at_goal(self):
        return all(
            "clear_" + k in self.events and abs(self.start + self.q(k) - 0.351) < 0.01
            for k in ("west", "south")
        ) and self.stable("west", "south")

    def success(self):
        return "both_parked" in self.events and self.at_goal()


class Weigh(Cell):
    def build(self):
        self.skills = {"settle": "等待称台稳定，读取质量", "reject": "推往负 X 超重回收槽", "accept": "推往正 X 合格槽"}
        self.k = 780.0
        self.mass = 0.40 + self.sign * 0.13 + self.shift * 0.044
        b = self.body("pan", (0, 0, 0.10), (0.151, 0.146, 0.018), STEEL, mass=0.20, grav=True)
        self.joint(b, "suspension", "z", False, damp=37, stiffness=self.k)
        b = self.body("load", (0, 0, 0.17), (0.047, 0.043, 0.05), GOLD, mass=self.mass)
        self.label(b, 0.05)
        self.joint(b, "x", "x", False, damp=1)
        self.joint(b, "z", "z", False, damp=0)
        self.reading = None
        for s, k in [(-1, "accept"), (1, "reject")]:
            self.static(
                "bin" + str(s), (s * 0.304, 0, 0.046), (0.15, 0.146, 0.018), MINT if s == 1 else RED
            )
            self.static("end" + str(s), (s * 0.465, 0, 0.101), (0.009, 0.146, 0.066), GREY)
            b = self.body(k, (s * 0.446, 0, 0.164), (0.013, 0.065, 0.027), BLUE)
            self.joint(b, k, "x")
            self.mark((s * 0.298, 0, 0.015), (0.153, 0.147, 0.012), INK)
        self.mark((0, 0, 0.037), (0.133, 0.13, 0.014), GREY)

    def perform(self, k, a):
        if k == "settle":
            self.hold(a, 0.48)
        else:
            s = 1 if k == "accept" else -1
            self.move(a, 1.01, **{k: s * 0.691})
            self.move(a, 0.75, **{k: 0.0})

    def observe(self):
        return dict(grams=self.reading, maximum_g=400, parcel_x_mm=round(self.q("x") * 1000))

    def expert(self, o):
        if abs(o["parcel_x_mm"]) > 200:
            return "finish"
        if o["grams"] is None:
            return "settle"
        return "accept" if o["grams"] <= o["maximum_g"] else "reject"

    def sample(self):
        x = self.q("x")
        valid = self.touching("load", "pan") and self.stable("suspension", "z", eps=0.001)
        self.dwell("weighed", valid, 0.13)
        if self.reading is None and "weighed" in self.events:
            self.reading = round(-self.q("suspension") * self.k * 1000 / 9.81)
        if abs(x) > 0.01 and self.reading is None:
            self.fail("unstable_scale")
        if self.touching("load", "accept") or self.touching("load", "reject"):
            self.event("ejection_contact")
        if x * self.sign > 0.06:
            self.fail("misclassified")
        self.dwell("in_bin", self.at_goal())

    def at_goal(self):
        s = 1 if self.mass <= 0.4 else -1
        return (
            self.touching("load", "bin" + str(s))
            and s * self.q("x") > 0.235
            and self.stable("x", "z")
            and max(abs(self.q(i)) for i in ("accept", "reject")) < 0.005
        )

    def success(self):
        return (
            all(e in self.events for e in ("weighed", "ejection_contact", "in_bin")) and self.at_goal()
        )


class Hoist(Cell):
    def build(self):
        self.skills = {
            "board": "车辆驶入升降平台",
            "deck1": "升到一层 240 mm",
            "deck2": "升到二层 390 mm",
            "exit": "车辆向右驶出平台",
        }
        self.height = 0.24 if self.sign > 0 else 0.39
        self.x0 = -0.323 + self.shift * 0.018
        self.static("origin", (-0.289, 0, 0.084), (0.154, 0.122, 0.018), STEEL)
        self.static("dock", (0.289, 0, 0.084 + self.height), (0.154, 0.122, 0.018), MINT)
        self.mark((0.289, 0, 0.05 + self.height / 2), (0.12, 0.098, self.height / 2), GREY)
        for y in [-0.143, 0.143]:
            self.static("column" + str(y), (0, y, 0.26), (0.012, 0.012, 0.282), GREY)
            for h in [0.24, 0.39]:
                self.mark((0, y, 0.102 + h), (0.035, 0.016, 0.007), MINT if h == self.height else GOLD)
        b = self.body("lift", (0, 0, 0.084), (0.132, 0.119, 0.018), GOLD, mass=1.0, grav=True)
        self.joint(b, "elev", "z", kp=6200, kv=145)
        b = self.body("truck", (self.x0, 0, 0.148), (0.063, 0.051, 0.045), BLUE, mass=0.42)
        self.joint(b, "cart", "x")
        self.joint(b, "height", "z", False, damp=0.02)
        self.label(b, 0.045)

    def perform(self, k, a):
        if k in ("board", "exit"):
            self.move(a, 0.79, cart=(0.325 if k == "exit" else 0.0) - self.x0)
        else:
            self.move(a, 0.82, elev=0.24 if k == "deck1" else 0.39)

    def observe(self):
        return dict(
            target_deck=1 if self.height == 0.24 else 2,
            platform_mm=round(1000 * self.q("elev")),
            x_mm=round(1000 * (self.x0 + self.q("cart"))),
        )

    def expert(self, o):
        if o["x_mm"] < -100:
            return "board"
        if o["x_mm"] > 200:
            return "finish"
        return "deck" + str(o["target_deck"]) if o["platform_mm"] < 100 else "exit"

    def sample(self):
        x, z = self.x0 + self.q("cart"), self.q("elev")
        centered = abs(x) < 0.02 and self.touching("truck", "lift")
        self.dwell("on_lift", centered and z < 0.005 and self.stable("cart"))
        if z > 0.008 and "on_lift" not in self.events:
            self.fail("lift_without_truck")
        if x > 0.035 and "landing" not in self.events:
            self.fail("exit_before_alignment")
        if z > self.height + 0.012 or self.q("height") < -0.018:
            self.fail("wrong_floor_or_drop")
        self.dwell(
            "landing", centered and abs(z - self.height) < 0.003 and self.stable("elev", "height")
        )
        self.dwell("unloaded", self.at_goal())

    def at_goal(self):
        return (
            abs(self.x0 + self.q("cart") - 0.325) < 0.012
            and self.touching("truck", "dock")
            and self.stable("cart", "height")
        )

    def success(self):
        return all(e in self.events for e in ("on_lift", "landing", "unloaded")) and self.at_goal()
