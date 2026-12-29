"""Restricted local broker decision. Load the canonical Core pin before import."""
from dataclasses import replace
import math
import time

from agent_harness.agent import Budgets, ClosedLoop
from agent_harness.agent.policies import HostedModelPolicy
from agent_harness.agent.policy import Decide, Finish, Interrupted
from agent_harness.contracts import (
    CapabilityDescriptor, CapabilityRegistry, ExecutionReceipt,
    ExecutionStatus as Status, FailureCode, ObservationSnapshot, new_episode_id,
)

SYSTEM = """Choose one action in a simulated pick and place task. Move the orange part
to the green outlined zone, avoiding neighbouring parts. A motion planner
uses the RGB estimates in metres and radians. Its reported joint and speed
checks describe the proposed motion only. Contact and success are unknown.
Return one JSON object. To attempt the planned transfer use
{"capability":"pick_place","arguments":{}}. To decline use
{"finish":true,"claimed_success":false}."""
ACTION = "arm.pick_place"


def _public(estimate):
    def number(value):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("invalid public geometry")
        return value

    checks = estimate.get("motion_checks", {})
    if (set(checks) != {"joint_range", "drive_rate", "steps"} or not all(
            checks[k] is True for k in ("joint_range", "drive_rate")) or checks["steps"] != 2926):
        raise ValueError("missing kinematic preflight")
    result = {"motion_checks": dict(checks)}
    for label in ("part", "zone"):
        row = estimate[label]
        center = [number(x) for x in row["center_m"]]
        size = [number(x) for x in row["size_m"]]
        if len(center) != 3 or len(size) != 2 or min(size) <= 0:
            raise ValueError("invalid silhouette")
        yaw = row["yaw_rad"]
        result[label] = dict(center_m=center, size_m=size,
                             yaw_rad=None if yaw is None else number(yaw))
        if "confidence" in row:
            result[label]["confidence"] = number(row["confidence"])
    return result


class _Once(HostedModelPolicy):
    def reset(self):
        super().reset()
        self.asked = False

    def decide(self, view):
        if self.asked:
            return Finish(False, "expired")
        self.asked = True
        choice = super().decide(view["payload"])
        if isinstance(choice, Decide) and choice.capability == "pick_place" and not choice.arguments:
            return Decide(ACTION, {})
        return Finish(False, "declined")


def run_macro(snap, estimate, transport, execute, after_snapshot):
    """Invoke the local broker once on a paused simulation snapshot.

    execute owns the physical interlocks and evidence. Synchronous submit
    preserves Kit's thread affinity. Only ClosedLoop controls turn selection.
    """
    if not isinstance(snap, ObservationSnapshot) or not callable(transport):
        raise TypeError("snapshot and explicit local transport required")
    current = replace(snap, payload=_public(estimate), units={})
    stats = dict(model_calls=0, dispatch_calls=0, decision=None, request=None,
                 fresh_after=None, error=None)

    def broker(prompt, **kwargs):
        stats["model_calls"] += 1
        if stats["model_calls"] != 1:
            raise Interrupted("inference budget exhausted")
        try:
            answer = transport(prompt, **kwargs)
        except Exception as exc:
            stats["error"] = type(exc).__name__
            raise Interrupted("local model unavailable") from exc
        if type(answer) is dict and type(answer.get("reason", "")) is str:
            clean = {k: v for k, v in answer.items() if k != "reason"}
            if (clean.keys() == {"capability", "arguments"}
                    and clean["capability"] == "pick_place"
                    and type(clean["arguments"]) is dict and not clean["arguments"]):
                stats["decision"] = "pick_place"
                return answer
            if (clean.keys() <= {"finish", "claimed_success"} and clean.get("finish") is True
                    and clean.get("claimed_success", False) is False):
                stats["decision"] = "refused"
                return answer
        stats["decision"] = "invalid"
        return {"finish": True, "claimed_success": False}

    registry = CapabilityRegistry([CapabilityDescriptor(
        name=ACTION, resource_key="i10H", granularity="composite",
        available_in=frozenset({"l1"}), risk="simulation", mutates_world=True)])

    class Sync:
        def submit(self, req):
            descriptor = registry.require(req.capability, "l1")
            if (stats["dispatch_calls"] or req.arguments or req.state_version != snap.state_version
                    or stats["decision"] != "pick_place"):
                raise ValueError("unauthorized request")
            req = replace(req, resource_key=descriptor.resource_key, frame_id=snap.frame_id,
                          requested_at=snap.taken_at)
            stats.update(dispatch_calls=1, request=req.to_dict())
            try:
                receipt = execute(req)
                if (isinstance(receipt, ExecutionReceipt)
                        and receipt.command_id == req.command_id and receipt.episode_id == req.episode_id
                        and receipt.execution_status in {Status.COMPLETED, Status.FAILED,
                                                         Status.REJECTED, Status.UNKNOWN}):
                    return receipt
                stats["error"] = "invalid_receipt"
            except Exception as exc:
                stats["error"] = type(exc).__name__
            return ExecutionReceipt(req.episode_id, req.command_id, Status.UNKNOWN,
                                    failure_code=FailureCode.EXECUTION_UNCERTAIN,
                                    resource_key=req.resource_key)

    def observe():
        nonlocal current
        if stats["dispatch_calls"]:
            try:
                after = after_snapshot()
                stats["fresh_after"] = bool(isinstance(after, ObservationSnapshot)
                    and after.snapshot_id != snap.snapshot_id and after.state_version > snap.state_version
                    and after.taken_at > snap.taken_at and after.frame_id == snap.frame_id)
                if stats["fresh_after"]:
                    current = replace(after, payload={}, units={})
            except Exception as exc:
                stats.update(fresh_after=False, error=type(exc).__name__)
            if not stats["fresh_after"]:
                return None
        return current

    policy = _Once(["pick_place"], provider="broker", transport=broker,
                   system_prompt=SYSTEM, temperature=0., timeout_sec=360.)
    loop = ClosedLoop(policy=policy, client=Sync(), registry=registry, observe=observe,
                      episode_id=new_episode_id(), platform="l1", budgets=Budgets(max_turns=2),
                      now=lambda: current.taken_at, max_observe_wait_s=0.)
    start = time.monotonic()
    result = loop.run()
    stats.update(wall_s=time.monotonic()-start, turns=result.turns, failure=result.failure,
                 finish=result.finish.reason if result.finish else None, receipts=result.receipts,
                 response_chars=policy.tokens_used(), sim_elapsed_s=result.budgets["elapsed_s"])
    return stats
