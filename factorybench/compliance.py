"""Optional H04 controller. Same reference stroke and feedback for both keys.

Only measured pad-to-key normal forces from the last completed step enter the
admittance. Neither key's travel, spring coefficient nor identity as the hard
switch is an input. The force sum approximates axial load for flat, top-down
presses. No gain here is a calibrated property of the physical robot.
"""
from math import acos, atan2, cos, expm1, hypot, isfinite, pi, sin


class Press:
    stiffness = 4000.   # N/m, virtual Cartesian spring of the control law
    tau = .020          # s
    limit = .015        # m
    slew = .20          # m/s

    def __init__(self, model):
        self.dt = float(model.opt.timestep)
        self.alpha = -expm1(-self.dt / self.tau)
        self.pads = {model.geom(f"i10H_jaw{i}_pad").id for i in range(2)}
        self.keys = {model.geom(f"switch{i}").id for i in range(2)}
        # The same elbow branch and link lengths as oldcell.ik for the i10H.
        self.a = float(model.body("i10H_foreArm_Link").pos[0])
        self.b = float(model.body("i10H_wrist1_Link").pos[0])
        joints = ["i10H_" + j + "_joint" for j in ("upperArm", "foreArm", "wrist1")]
        if (min(self.a, self.b) <= 0. or model.nu != 16 or
                [model.joint(j).id for j in joints] != [1, 2, 3]):
            raise ValueError("unexpected i10H geometry")
        self.bounds = model.jnt_range[1:4].copy()
        self.dz = 0.
        self.samples = []

    def command(self, nominal, contacts):
        """Return an independent position command. Never edit the reference."""
        force = sum(float(f) for (a, b), f in zip(contacts.geom, contacts.normal, strict=True)
                    if (a in self.pads and b in self.keys) or
                       (b in self.pads and a in self.keys))
        if not isfinite(force) or force < 0.:
            raise ValueError("invalid switch contact force")
        target = min(self.limit, force / self.stiffness)
        step = self.slew * self.dt
        self.dz += min(step, max(-step, self.alpha * (target - self.dz)))
        if self.dz < 1e-10:
            self.dz = 0.
        out = nominal.copy()
        u, v, w = map(float, nominal[1:4])
        if self.dz:
            # Translate the wrist centre vertically at fixed radial reach.
            # Keeping u - v + w constant preserves the commanded tool attitude,
            # including the reference controller's velocity lead.
            a, b = self.a, self.b
            reach = a * sin(u) + b * sin(u - v)
            rise = a * cos(u) + b * cos(u - v) + self.dz
            r = hypot(reach, rise)
            if not (abs(a - b) < r < a + b and -pi < v < 0.):
                raise ValueError("unreachable compliant press")
            up = atan2(reach, rise) - acos((a*a + r*r - b*b) / (2*a*r))
            vp = -acos((r*r - a*a - b*b) / (2*a*b))
            out[1:4] = up, vp, w + (u - up) - (v - vp)
            if ((out[1:4] < self.bounds[:, 0]) | (out[1:4] > self.bounds[:, 1])).any():
                raise ValueError("compliant press outside joint limits")
        self.samples.append([len(self.samples), float(force), self.dz, u, v, w])
        return out

    def report(self):
        return dict(method="H04-vertical-admittance-1", stiffness_N_m=self.stiffness,
                    time_constant_s=self.tau, max_offset_m=self.limit,
                    max_correction_speed_m_s=self.slew, feedback_delay_steps=1,
                    columns=["step0", "previous_pad_key_normal_N", "offset_z_m",
                             "nominal_upperArm_rad", "nominal_foreArm_rad",
                             "nominal_wrist1_rad"], samples=self.samples)
