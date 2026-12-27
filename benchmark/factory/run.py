"""RUA ClosedLoop on Factory. The default controller is local and never calls a model."""
from __future__ import annotations
import argparse, sys, json, time, uuid, importlib
from pathlib import Path
from .core import make, cases, RATES, DT, SIM_SECONDS, compact, RELEASE, DECISIONS, digest_env
from .clock import Pace, StopTrial, score

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "llm" / "upstream"))
from agent_harness.agent import ClosedLoop, Budgets
from agent_harness.agent.conditions import LOOP_RECEIPTS_RECOVERY
from agent_harness.agent.policy import Interrupted, Decide, Finish
from agent_harness.contracts import (
    CapabilityRegistry,
    CapabilityDescriptor,
    ExecutionReceipt,
    ExecutionStatus as Status,
    FailureCode,
    TaskOutcome,
)
from agent_harness.runtime import SnapshotBuilder, ToolClient, ExecutionLedger


def clone(o):
    return json.loads(compact(o))


class Backend:
    def __init__(self, env, pace):
        self.env = env
        self.pace = pace
        self.history = []
        self.builder = SnapshotBuilder(
            sensor_id="mujoco", calibration_version="factory-v1", frame_id="map"
        )

    def observe(self):
        try:
            self.pace.sync()
        except StopTrial:
            pass
        payload = clone(
            dict(
                instruction=self.env.instruction,
                skills=self.env.skills,
                obs=self.env.observe(),
                history=self.history,
                sim_s=self.pace.ticks * DT,
                budget_s=SIM_SECONDS,
            )
        )
        return self.builder.build(payload, state_version=len(self.history))

    def execute(self, request):
        name = request.capability.removeprefix("cell.")
        start = self.pace.ticks
        try:
            self.pace.sync()
            start = self.pace.ticks
            result = clone(self.env.step(name, self.pace.advance))
        except StopTrial:
            result = {"status": "rejected", "reason": self.pace.end_reason}
        ok = result["status"] == "completed"
        self.history.append(dict(action=name, receipt=result, start=start, end=self.pace.ticks))
        return ExecutionReceipt(
            episode_id=request.episode_id,
            command_id=request.command_id,
            execution_status=Status.COMPLETED if ok else Status.REJECTED,
            call_ok=ok,
            physical_effect_verified=None,
            result=result,
            failure_code=None if ok else FailureCode.PRECONDITION_REJECTED,
            resource_key=request.resource_key,
            state_version=len(self.history),
        )

    def verdict(self):
        try:
            self.pace.sync()
        except StopTrial:
            pass
        return TaskOutcome(success=bool(not self.pace.end_reason and self.env.grade()["passed"]))

    def close(self):
        pass


class Decision:
    name = "factory-structured"

    def __init__(self, fn, pace):
        self.fn = fn
        self.pace = pace
        self.calls = []

    def reset(self):
        self.calls.clear()

    def consume(self, receipt):
        pass

    def tokens_used(self):
        return 0

    def decide(self, view):
        public = clone(view["payload"])
        log = dict(view=public)
        self.calls.append(log)
        try:
            self.pace.sync()
            response, delay = self.pace.request(self.fn, clone(public))
            log.update(delay_s=delay, arrived_tick=self.pace.ticks)
            if isinstance(response, str):
                response = {"action": response}
            if not isinstance(response, dict):
                self.pace.halt("malformed_action")
            action = response.get("action")
            if not isinstance(action, str) or (action != "finish" and action not in public["skills"]):
                self.pace.halt("unregistered_action")
            log.update(action=action, reason=str(response.get("reason", ""))[:240])
            if action == "finish":
                claim = response.get("claimed_success", True)
                if type(claim) != bool:
                    self.pace.halt("malformed_claim")
                return Finish(claimed_success=claim)
            return Decide(capability="cell." + action, arguments={})
        except StopTrial as exc:
            raise Interrupted(str(exc))


def play(case, tier, folder, expected, policy="reference", delay_ms=0):
    env = make(case)
    if digest_env(env) != expected["physics"]:
        raise ValueError("reset mismatch")
    if delay_ms < 0:
        raise ValueError("negative delay")
    if policy == "reference":

        def action(payload):
            if delay_ms:
                time.sleep(delay_ms / 1000)
            return env.expert(payload["obs"])

    else:
        if delay_ms:
            raise ValueError("artificial delay only in reference mode")
        module, name = policy.split(":")
        action = getattr(importlib.import_module(module), name)()
    pace = Pace(env, tier)
    actor = Decision(action, pace)
    backend = Backend(env, pace)
    registry = CapabilityRegistry(
        CapabilityDescriptor(
            name="cell." + k,
            available_in=frozenset({"l1"}),
            resource_key="cell",
            risk="simulation",
            mutates_world=True,
            timeout_s=330.0,
        )
        for k in sorted(env.skills)
    )
    if folder:
        folder.mkdir(parents=True, exist_ok=False)
    ledger = ExecutionLedger(folder / "ledger.sqlite" if folder else ":memory:")
    client = ToolClient(backend, registry, platform="l1", ledger=ledger, max_workers=1)
    loop = ClosedLoop(
        policy=actor,
        registry=registry,
        client=client,
        observe=backend.observe,
        episode_id=uuid.uuid4().hex,
        outcome_source=backend.verdict,
        platform="l1",
        condition=LOOP_RECEIPTS_RECOVERY,
        budgets=Budgets(max_turns=DECISIONS, max_tokens_chars=100000, max_wall_s=4000),
    )
    try:
        verdict = loop.run()
    finally:
        client.shutdown()
        ledger.close()
    trace = pace.evidence.finish()
    ok = bool(
        verdict.finish is not None
        and verdict.outcome.success
        and trace["grade"]["passed"]
        and not pace.end_reason
    )
    origin = 0 if case.task[0] == "L" else pace.evidence.t0
    outcome = score(pace, trace["grade"], expected["milestones"], ok, origin)
    result = clone(
        dict(
            spec=case.spec(),
            tier=tier,
            rho=pace.rho,
            policy=policy,
            delay_ms=delay_ms,
            decisions=actor.calls,
            actions=backend.history,
            claimed_success=verdict.claimed_success,
            stop=pace.end_reason or verdict.failure,
            metrics=outcome,
            **trace
        )
    )
    if folder:
        (folder / "trial.json").write_bytes((compact(result) + "\n").encode())
    return result


def manifest(case):
    for line in (RELEASE / (case.split + ".jsonl")).read_bytes().splitlines():
        row = json.loads(line)
        if row["id"] == case.key:
            return row
    raise KeyError(case.key)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", required=True)
    p.add_argument("--tier", choices=RATES, default="offline")
    p.add_argument("--policy", default="reference", help="reference or module:make_policy")
    p.add_argument("--delay-ms", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    case = next(c for c in cases() if c.key == a.case)
    res = play(case, a.tier, a.out, manifest(case), a.policy, a.delay_ms)
    print(compact(dict(id=case.key, tier=a.tier, stop=res["stop"], metrics=res["metrics"])))


if __name__ == "__main__":
    main()
