"""Sensor-interruptible polling. No actuator is triggered by this subscription."""
from .sensor_plant import Plant as FixedPlant
from .sensor_device import SCHEMA
from .pilot_api import REV

EDGE_ONLY = "rfb-sensor-D01-v2.1"
HEARTBEAT = 250  # 500 ms at the fixed station timestep
DIGITAL = tuple(k for k, v in sorted(SCHEMA.items()) if v == "bool")


def heartbeat(ticks):
    """The wait limit is the same for every tool user, irrespective of station state."""
    return min(ticks, HEARTBEAT)


def switches(frame):
    return tuple(frame[k] for k in DIGITAL)


def wait_on_bus(baseline, ticks, read, advance):
    """Wake on an already pending edge or the first published digital change.

    No polling during model computation, no inference cancellation and no free
    physical change. In particular, this function never reads an engine state.
    """
    for n in range(ticks):
        if switches(read()) != baseline:
            return n
        advance(1)
    return ticks


class Plant(FixedPlant):
    baseline = None

    def observe(self):
        frame = super().observe()
        self.baseline = switches(frame)
        return frame

    def act(self, skill, args):
        if skill != "wait" or self.case["protocol"] not in (REV, EDGE_ONLY):
            return super().act(skill, args)
        if (
            self.baseline is None
            or type(args) != dict
            or set(args) != {"ticks"}
            or type(args["ticks"]) != int
            or not 1 <= args["ticks"] <= 2500
        ):
            return dict(status="blocked", error="invalid_request")
        ticks = args["ticks"] if self.case["protocol"] == EDGE_ONLY else heartbeat(args["ticks"])
        wait_on_bus(self.baseline, ticks, self.bus.read, self.advance)
        return dict(status="completed")
