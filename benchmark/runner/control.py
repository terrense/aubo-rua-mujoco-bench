"""Synchronous single-resource binding. Kit must run on the owning main thread."""
import math
import time
from agent_harness.contracts import (ActionRequest, ExecutionReceipt, ExecutionStatus as Status,
    FailureCode as Code, ObservationSnapshot, new_episode_id, new_command_id, new_snapshot_id)
from agent_harness.manipulation.tracking import joint_feedback
from agent_harness.runtime import ExecutionLedger
from benchmark.pairing.shared.wire import identity

FRAME = "link_arm_base"
RESOURCE = "i10H"
UNITS = {"target_rad": "rad", "steps": "unitless"}


def capture(native, version):
    data = native.observe()
    public = {k: data[k] for k in ("joint_name", "joint_rad", "velocity_rad_s", "collision", "steps")}
    if type(public["collision"]) is not bool or type(public["steps"]) is not int:
        raise ValueError("missing native safety evidence")
    return ObservationSnapshot(new_snapshot_id(), data["sim_time_s"], FRAME, version,
        sensor_id="joint-readback", calibration_version="aubo-47fa5e0",
        units={"joint_rad": "rad", "velocity_rad_s": "rad/s", "steps": "unitless"},
        payload=public)


def request(episode, obs, delta):
    args = dict(target_rad=obs.payload["joint_rad"]+delta, steps=120, snapshot_id=obs.snapshot_id)
    return ActionRequest(episode, new_command_id(), "arm.move_joint", args,
        requested_at=obs.taken_at, frame_id=FRAME, units=UNITS.copy(),
        state_version=obs.state_version, resource_key=RESOURCE, timeout_s=.24)


class Probe:
    """One native batch. New motions require a new reset, never an automatic retry."""

    def __init__(self, native, path):
        self.episode = new_episode_id()
        self.native = native
        self.ledger = ExecutionLedger(path)
        self.blocked = bool(self.ledger.mark_orphans() or self.ledger.unresolved())
        self.snapshot = capture(native, 0)

    def reject_reason(self, req, cancelled):
        args, obs = req.arguments, self.snapshot
        if self.blocked:
            return Code.NOT_RECONCILED
        if cancelled:
            return Code.CANCELLED
        if (req.episode_id != self.episode or req.resource_key != RESOURCE or
                req.capability != "arm.move_joint" or req.frame_id != FRAME or
                req.units != UNITS or set(args) != {"target_rad", "snapshot_id", "steps"}):
            return Code.INVALID_ARGUMENTS
        if (req.state_version != obs.state_version or args["snapshot_id"] != obs.snapshot_id
                or req.requested_at != obs.taken_at):
            return Code.STALE_STATE
        x = args["target_rad"]
        if (type(x) not in (int, float) or not math.isfinite(x) or
                type(args["steps"]) is not int or args["steps"] != 120 or req.timeout_s != .24):
            return Code.INVALID_ARGUMENTS
        lo, hi = self.native.limits
        if (obs.payload["collision"] or abs(obs.payload["velocity_rad_s"]) > .01
                or not lo <= x <= hi or abs(x-obs.payload["joint_rad"]) > .05):
            return Code.UNSAFE_REQUEST

    def submit(self, req, *, cancelled=False):
        fingerprint = identity(req.to_dict())
        old = self.ledger.get(req.command_id)
        if old:
            if old.receipt["result"].get("request_sha256") != fingerprint:
                raise ValueError("conflicting command id")
            return ExecutionReceipt.from_dict(old.receipt)
        reason = self.reject_reason(req, cancelled)
        fields = dict(episode_id=req.episode_id, command_id=req.command_id, resource_key=RESOURCE)
        result = dict(request_sha256=fingerprint, admitted=reason is None, dispatched=False,
                      extent="none", stop_confirmed=None)
        if reason:
            receipt = ExecutionReceipt(**fields, execution_status=Status.REJECTED,
                physical_effect_verified=False, failure_code=reason, result=result)
            self.ledger.record_submitted(req, receipt)
            return receipt
        self.ledger.record_submitted(req, ExecutionReceipt(**fields, execution_status=Status.QUEUED,
                                                           result=result))
        self.ledger.record_event(req.command_id, "request", req.to_dict())
        if not self.ledger.record_started(req.command_id):
            raise RuntimeError("command already consumed")
        before = self.snapshot
        start = time.monotonic()
        self.blocked = True
        target = req.arguments["target_rad"]
        result.update(dispatched=True, extent="unknown")
        fault = []
        try:
            self.native.move(target, req.arguments["steps"])
        except Exception as e:
            fault.append("move: "+repr(e))
        try:
            result["stop_confirmed"] = self.native.stop() is True
        except Exception as e:
            fault.append("stop: "+repr(e))
        changed, status, code = None, Status.UNKNOWN, Code.EXECUTION_UNCERTAIN
        try:
            post = capture(self.native, before.state_version+1)
            self.snapshot = post
            steps = post.payload["steps"] - before.payload["steps"]
            if (post.taken_at <= before.taken_at or steps <= 0 or
                    post.payload["joint_name"] != before.payload["joint_name"]):
                raise ValueError("no fresh readback")
            x = post.payload["joint_rad"]
            feedback = joint_feedback([target], [x], [post.payload["velocity_rad_s"]],
                                      tolerance_rad=.003, stop_rad_s=.01)
            result.update(feedback, steps=steps, extent="partial" if steps < 120 else "full")
            result["stop_confirmed"] = bool(result["stop_confirmed"] and feedback["stopped"])
            changed = abs(x-before.payload["joint_rad"]) > 1e-6
            if not result["stop_confirmed"]:
                code = Code.STOP_TIMEOUT
            elif not fault:
                ok = (steps == 120 and post.taken_at-before.taken_at <= req.timeout_s+1e-6
                      and feedback["reached"] and not post.payload["collision"])
                status = Status.COMPLETED if ok else Status.FAILED
                code = None if ok else Code.ACTION_ABORTED
        except Exception as e:
            fault.append("readback: "+repr(e))
            result["stop_confirmed"] = False
        receipt = ExecutionReceipt(**fields, execution_status=status, call_ok=not fault,
            physical_effect_verified=changed, failure_code=code, result=result,
            snapshot_id=self.snapshot.snapshot_id, state_version=self.snapshot.state_version,
            started_at=start, finished_at=time.monotonic(), detail=" | ".join(fault))
        if not self.ledger.record_finished(receipt):
            raise RuntimeError("lost receipt")
        return ExecutionReceipt.from_dict(self.ledger.get(req.command_id).receipt)


def smoke(native, output):
    from benchmark.verifiers.smoke import grade
    probe = Probe(native, output / "commands.sqlite")
    try:
        before = probe.snapshot
        unsafe = request(probe.episode, before, .5)
        denial = probe.submit(unsafe)
        unchanged = capture(native, 0)
        rejected = (denial.failure_code == Code.UNSAFE_REQUEST and
                    before.taken_at == unchanged.taken_at and before.payload == unchanged.payload)
        req = request(probe.episode, before, .02)
        receipt = probe.submit(req)
        after = probe.snapshot
        verdict, checks = grade(before, after, req.arguments["target_rad"], receipt.result["stop_confirmed"])
        return dict(passed=bool(rejected and verdict["success"] and
                                receipt.execution_status == Status.COMPLETED),
                    rejection=denial.to_dict(), rejection_zero_steps=rejected,
                    episode_id=probe.episode, before=before.to_dict(), request=req.to_dict(),
                    receipt=receipt.to_dict(), after=after.to_dict(), verdict=verdict, checks=checks)
    finally:
        probe.ledger.close()
