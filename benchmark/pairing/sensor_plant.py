"""Sensor-triggered local stop controller. Never supplies a physics observation to the agent."""
from .conveyor import Env
from .sensor_device import SensorBus
from .shared.belt import ACTORS


class Plant(Env):
    def __init__(self,case):
        super().__init__(case)
        self.bus=SensorBus(self)

    def observe(self):
        return self.bus.read()

    def evidence(self):
        return dict(super().evidence(),sensors=self.bus.samples)

    def _trigger(self):
        if self.monitor and self.sequence is None:
            s=self.bus.read()
            arrival=self.monitor.get("on_arrival") and s["photoeye"] and s["travel_mm"]>=500
            stall=self.monitor.get("on_stall") and s["stall_lamp"]
            if s["drive_relay"] and (arrival or stall):
                self.actor=3 if self.control=="default" else 2
                self.trig=self.tick
                self.sequence=iter(self.auto)
                self.note("trigger",ACTORS[self.actor],"optical" if arrival else "alarm",phase="pre")
                self.monitor={}
        if self.sequence is not None:
            q=next(self.sequence,None)
            if q is not None:
                self.d.ctrl[8:14]=q
            else:
                self.sequence=None
                self.attempts.append(dict(button=1,start=self.trig,end=self.tick,actor=ACTORS[self.actor]))
                self.actor=0
