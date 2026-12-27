"""Execute through the vendored RUA ClosedLoop. Never pass a world object to a policy."""
import contextlib
from copy import deepcopy
import json
import tempfile
from pathlib import Path
import numpy as np

from . import ROOT
from .scenes import build_scene
from .faults import FaultInjector, plan
from .oracle import Oracle
from .episodes import Episode
from bridge import play, HostedModelPolicy
from compare import Reference
from recheck import Archived


class PublicRecorder:
    """Capture what the controller was actually handed, including receipt status.

    Invalid argument sets are refused by the RUA bridge before env.apply. In that
    case record the unchanged physical state so a bad prediction cannot drop a case.
    """

    def __init__(self, policy, oracle, capture):
        self.policy = policy
        self.oracle = oracle
        self.capture = capture
        self.payloads = []

    def __getattr__(self, k):
        return getattr(self.policy, k)

    def decide(self, view):
        if self.capture:
            self.payloads.append(deepcopy(view["payload"]))
        action = self.policy.decide(deepcopy(view))
        if getattr(action, "arguments", None) and action.capability in self.oracle.caps:
            self.oracle.observations.append(self.oracle.public())
            self.oracle.samples.append(dict(truth=self.oracle.state(), triggered=[]))
        return action


def recorded_policy(folder, env, directory):
    tape = Archived(directory, folder)
    policy = HostedModelPolicy(
        sorted(env.caps),
        provider="deepseek",
        system_prompt=(folder / "system.txt").read_text(encoding="utf8"),
    )
    return tape, policy


def execute(ep, policy="reference", *, capture=None, factory=None):
    world = build_scene(ep.scene, ep.route, ep.item, ep.seed)
    env = Oracle(FaultInjector(world, ep), ep)
    tape = None
    with tempfile.TemporaryDirectory() as d:
        directory = Path(d)
        if factory is not None:
            agent = factory(tuple(sorted(env.caps)))
        elif policy == "reference":
            agent = Reference(ep.route, ep.item)
        elif policy == "verified_memory":
            from .policies import VerifiedMemory

            agent = VerifiedMemory(ep.route, ep.item, env.caps)
        elif policy.startswith("python:"):
            import importlib

            _, module, attribute = policy.split(":")
            factory = getattr(importlib.import_module(module), attribute)
            agent = factory(tuple(sorted(env.caps)))
        elif policy == "rua_replay":
            if ep.split != "example" or ep.seed != 0 or ep.item != "018_microphone":
                raise ValueError("Replay supports only the frozen microphone examples")
            folder = (
                ROOT
                / "llm"
                / ("probe" if ep.condition == "read_gap" else "deepseek")
                / (ep.route + "__" + ep.condition)
            )
            tape, agent = recorded_policy(folder, env, directory)
        else:
            raise ValueError(policy)
        monitored = PublicRecorder(agent, env, bool(capture))
        with (tape.connect() if tape is not None else contextlib.nullcontext()):
            rt, verdict = play(env, monitored, directory)
    if len(env.samples) != len(rt.turns):
        raise RuntimeError("missing physical witness")
    steps = []
    for i, (t, w) in enumerate(zip(rt.turns, env.samples)):
        steps.append(
            dict(
                turn=i + 1,
                t0=t["t0"],
                t1=t["t1"],
                capability=t["capability"],
                sensors=env.observations[i],
                result=t["result"],
                **w,
            )
        )
        if capture:
            steps[-1]["public_payload"] = monitored.payloads[i]
    record = dict(
        episode=ep.record(),
        policy=policy,
        task=env.task,
        capabilities=env.caps,
        initial=env.initial,
        scheduled=list(plan(ep)),
        fixture=env.fixture(),
        steps=steps,
        terminal_sensors=env.public(),
        finish=dict(
            claimed=verdict.claimed_success,
            termination=verdict.failure,
            framework_success=verdict.outcome.success,
        ),
    )
    if policy == "verified_memory":
        record["memory_hits"] = agent.hits
    if capture and len(monitored.payloads) > len(steps):
        record["finish"]["observation"] = monitored.payloads[-1]
    if tape is not None:
        times = np.asarray([frame[1] for frame in env.sim.hist])
        with np.load(folder / "motion.npz") as z:
            matched = np.array_equal(z["qpos"], times)
        if not matched or tape.diffs or len(tape.calls) != len(tape.source):
            raise RuntimeError(f"archive mismatch: {tape.diffs}, states identical: {matched}")
        record["replay"] = dict(
            archive=folder.relative_to(ROOT).as_posix(),
            calls=len(tape.calls),
            public_views_match=True,
            qpos_identical=True,
        )
    if capture:
        times, q, x, y, flags = map(np.asarray, zip(*env.sim.hist))
        ctrl, vel = (y, x) if ep.route == "conveyor" else (x, y)
        np.savez_compressed(capture, time=times, qpos=q, qvel=vel, ctrl=ctrl, flags=flags)
    return record
