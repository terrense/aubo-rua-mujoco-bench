"""Policy implementations only get the public task identity, capability names, snapshots and receipts."""
import sys
import json
from . import ROOT
from .episodes import sha
from compare import Reference

LIB = ROOT / "counterfactual"
sys.path.insert(0, str(LIB))
from study import recall
from search import Trial
from bridge import Decide


def _bank(source):
    data = (LIB / source / "memory.json").read_bytes()
    report = json.loads((LIB / source / "summary.json").read_bytes())
    if report["memory_sha256"] != sha(data):
        raise ValueError("unverified memory")
    return json.loads(data)


class VerifiedMemory:
    """Two frozen read proposals plus a post-stop diagnostic guard, never keyed on fault or seed."""

    name = "reference+frozen-memory"

    def __init__(self, route, item, caps):
        self.allowed = set(caps)
        self.bank = _bank("run")
        self.scan = _bank("scan")
        self.policy = (
            Trial(item, self.scan["probe"], self.scan["suffix"])
            if route == "conveyor"
            else Reference(route, item)
        )

    def tokens_used(self):
        return 0

    def reset(self):
        self.policy.reset()
        self.read_used = False
        self.hits = []

    def consume(self, receipt):
        self.policy.consume(receipt)

    def decide(self, view):
        turn = len(view["payload"]["history"]) + 1
        name = recall(view, self.bank, self.allowed)
        if name and not self.read_used:
            self.read_used = True
            self.hits.append(dict(turn=turn, skill=name, source="read"))
            return Decide(name, {})
        before = getattr(self.policy, "used", False)
        decision = self.policy.decide(view)
        if not before and getattr(self.policy, "used", False):
            self.hits.append(dict(turn=turn, skill=self.scan["probe"], source="scan"))
        return decision
