"""Episode recipes configure the physical backend; only the public sensor channel crosses to the policy."""
from bridge import ReadGap
from weakref import WeakMethod

LINE_PACKS = {
    "entry_pair": ("parking", "start_miss"),
    "blind_pair": ("camera", "stop_miss"),
    "stall_pair": ("start_miss", "jam"),
    "compound": ("parking", "start_miss", "camera", "stop_miss"),
}
BASE_PACKS = {"compound": ("occluded", "miss")}


def plan(ep):
    """Scheduled perturbations, independent of what a particular agent will actually encounter."""
    packs = LINE_PACKS if ep.route == "conveyor" else BASE_PACKS
    c = ep.condition
    if c == "clean":
        return ()
    if c in ("read_gap", "moving_blind", "permanent_blind"):
        return packs["compound"] + (("read_gap",) if c == "read_gap" else ("scan_dropout",))
    return packs.get(c, (c,))


class FaultInjector:
    """Expose only task, public(), caps, apply to the runtime. Privileged counters go to Oracle."""

    def __init__(self, env, episode):
        self.scheduled = plan(episode)
        self.condition = episode.condition
        self.env = env
        if episode.route == "conveyor":
            env.conditions = set(self.scheduled) - {"read_gap", "scan_dropout"}
            if "camera" in self.scheduled:
                # Suppress the gate notification at the physical crossing even
                # when a third-party controller polls the panel instead of watch.
                sim = env.sim
                sense = WeakMethod(sim.sense)

                def no_signal():
                    sample = sense()
                    active = sample.__self__
                    saved = active.condition
                    try:
                        active.condition = "camera"
                        sample()
                    finally:
                        active.condition = saved

                sim.sense = no_signal
        else:
            env.sim.condition = "compound" if episode.condition == "read_gap" else episode.condition
        if self.condition == "read_gap":
            self.env = ReadGap(env, episode.route)
        self.triggered = []

    def __getattr__(self, k):
        return getattr(self.env, k)

    def apply(self, name):
        before = len(self.env.faults)
        s = self.env.sim
        if (
            name == "station.query_camera"
            and "scan_dropout" in self.scheduled
            and (self.condition == "permanent_blind" or s.running or abs(s.d.qvel[17]) >= 0.004)
        ):
            s.wait(0.082)
            self.env.faults.append("scan_dropout")
            result = dict(arm="system", skill="query_camera", status="completed", in_zone=False), None
        else:
            result = self.env.apply(name)
        # Record confirmed symptoms once, not every failed retry. The physical event
        # 'camera_seen' without 'signal' is also observable to the private recorder.
        for key in self.env.faults[before:]:
            if key in self.scheduled and key not in self.triggered:
                self.triggered.append(key)
        if (
            "camera" in self.scheduled
            and "camera_seen" in s.events
            and "signal" not in s.events
            and "camera" not in self.triggered
        ):
            self.triggered.append("camera")
        return result
