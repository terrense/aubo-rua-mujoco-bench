"""Minimal trusted policy factory for --policy benchmark.workshop.probe:make.

It dispatches, verifies parking and stops. It should fail the complete task.
Replace choose with an actual model decision. Keep the private state outside this module.
"""
from bridge import Decide, Finish


class Policy:
    name = "parking-probe"

    def __init__(self, available):
        self.available = available

    def reset(self):
        self.cost = 0

    def tokens_used(self):
        return self.cost

    def consume(self, receipt):
        pass

    def decide(self, view):
        history = view["payload"]["history"]
        if not history:
            return Decide("agv.dispatch")
        last = history[-1]
        if last["capability"] == "agv.dispatch":
            return Decide("station.check_dock")
        return Finish(False, "Parking check only")


def make(available):
    return Policy(available)
