"""Offline search for a missing precondition at a safe stop. No keys or robot I/O."""
import argparse
import copy
import os
from pathlib import Path

import numpy as np
from study import (ROOT, SOURCE, Decide, Finish, Reference, ReadGap, cell, public_view,
                   evaluate_run, signature, state, fork, read, save, require, digest)


class Visibility(ReadGap):
    """Suppress optical detections in motion, or permanently. Never synthesize a positive."""
    def apply(self, name):
        if name == "station.query_camera" and (self.env.permanent or
                                               abs(self.sim.d.qvel[17]) >= .004 or self.sim.running):
            self.sim.wait(.082)
            self.env.faults.append("scan_dropout")
            return dict(arm="system", skill="query_camera", status="completed", in_zone=False), None
        return self.env.apply(name)


def scenario(item, seed, permanent):
    env = cell("conveyor", item, seed, "compound")
    env.permanent = permanent
    return Visibility(env, "conveyor")


def stopped_witness(history):
    """Public retrieval predicate. A motor stop alone does not clear the optical requirement."""
    if not history:
        return False
    r = history[-1]["result"]
    scans = [h["result"] for h in history if h["capability"] == "station.query_camera"]
    return bool(r.get("skill") == "check_stop" and r.get("status") == "completed"
                and r.get("in_zone") is True and r.get("green") is False
                and r.get("stopped") is True and abs(r["speed_mps"]) < .004
                and scans and scans[-1].get("status") == "completed" and scans[-1].get("in_zone") is False
                and not any(h["result"].get("signal") for h in history))


def template():
    """Take only skill names and Boolean postconditions from a successful public reference trace."""
    rows = read(ROOT / "llm/rules/conveyor__compound/steps.json")
    i = max(i for i, x in enumerate(rows) if x["result"]["skill"] == "check_stop")
    require(rows[i]["result"]["stopped"] and rows[i]["result"]["in_zone"], "wrong splice point")
    suffix = [dict(name=x["capability"], needs={k:v for k,v in x["result"].items()
                                              if isinstance(v,bool)}) for x in rows[i+1:]]
    require(suffix[-1]["needs"] == {"success":True}, "missing delivery check")
    return suffix


class Trial(Reference):
    """One diagnostic decision, then a reusable guarded suffix. No replay of coordinates."""
    def __init__(self, item, probe, suffix, prior=None, resume=None, immediate=False):
        super().__init__("conveyor", item)
        self.probe, self.suffix = probe, suffix
        self.prior, self.resume, self.immediate = prior or [], resume, immediate

    def reset(self):
        if self.resume is not None:
            self.policy = self.resume.policy
            self.calls = self.resume.calls
        else:
            super().reset()
        self.used = False
        self.index = None

    def decide(self, view):
        full = copy.deepcopy(view)
        h = self.prior + full["payload"]["history"]
        full["payload"]["history"] = h
        last = h[-1]["result"] if h else {}
        if (self.immediate and not self.used and last.get("skill") == "query_camera"
                and last.get("in_zone") is False and last.get("status") == "completed"):
            self.used = True
            return Decide("station.query_camera", {})
        if self.index is None:
            if self.probe is None or not stopped_witness(h):
                return super().decide(full)
            self.used = True
            self.index = 0
            return Decide(self.probe, {})
        if last.get("status") != "completed":
            return Finish(False)
        if self.index == 0:
            # The process specifies a separate optical observation in addition to odometry.
            if last.get("skill") != "query_camera" or last.get("in_zone") is not True:
                return Finish(False)
        elif any(last.get(k) != v for k,v in self.suffix[self.index-1]["needs"].items()):
            return Finish(False)
        if self.index == len(self.suffix):
            return Finish(last.get("success") is True)
        action = self.suffix[self.index]["name"]
        self.index += 1
        return Decide(action, {})


def score(env, ctrl, out, n=0):
    row = evaluate_run(env, ctrl, out, n)
    row["stopped"] = bool(not env.sim.running and abs(env.sim.d.qvel[17]) < .004 and env.sim.presses[1] == 1)
    row["faults"] = env.faults.copy()
    row["end"] = digest(state(env.sim).tobytes())
    return row


def discover(out):
    env = scenario(SOURCE, 0, False)
    ref = Reference("conveyor", SOURCE)
    ref.reset()
    history = []
    for _ in range(30):
        if stopped_witness(history):
            break
        a = ref.decide(public_view(env, history))
        require(isinstance(a, Decide), "reference stopped before the target")
        r,_ = env.apply(a.capability)
        require(r["status"] == "completed", "invalid prefix")
        history.append(dict(capability=a.capability,result=r))
    require(stopped_witness(history), "missing stop")
    start = signature(env, ref, history)
    np.savez_compressed(out / "state.npz", integration=state(env.sim))
    suffix = template()
    # Restrict discovery to non-actuating station inspections available in the public contract.
    probes = sorted(k for k in env.caps if k.startswith("station.") and k != "station.watch")
    require(all(k.split(".")[1] in {"panel","query_camera","check_load","check_dock","verify_delivery"}
                for k in probes), "unknown inspection type")

    def rollout(probe):
        alt, resume, prior = fork(env, ref, history, "conveyor")
        ctrl = Trial(SOURCE, probe, suffix, prior, resume)
        result = score(alt, ctrl, out, len(prior))
        require(start == signature(env,ref,history), "source drift")
        return result

    candidates = {"reference":rollout(None)}
    candidates.update({p:rollout(p) for p in probes})
    require(candidates["reference"]["stopped"] and not candidates["reference"]["success"], "baseline")
    valid = [p for p in probes if candidates[p]["success"] and candidates[p]["stopped"]]
    save(out / "branches.json", dict(start=start, history=history, candidates=candidates))
    require(valid, "no verified repair")
    choice = min(valid, key=lambda p:candidates[p]["turns"])
    again = rollout(choice)
    require(again == candidates[choice], "repair changed on repetition")
    save(out / "repeat.json", again)
    entry = dict(source="llm/rules/conveyor__compound/steps.json", proof="branches.json",
                 guard="stopped_witness", probe=choice, suffix=suffix, max_uses=1)
    save(out / "memory.json", entry)
    print("verified", choice, "after", len(history), "actions", flush=True)


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    discover(out)
    memory = read(out / "memory.json")
    frozen = digest((out / "memory.json").read_bytes())
    rows = []
    for item,seed in [(SOURCE,0),("001_bottle",1),("079_remotecontrol",2),("032_screwdriver",1)]:
        for permanent in (False,True):
            records = {}
            for mode in ("reference","immediate","after_stop"):
                env = scenario(item,seed,permanent)
                initial = digest(state(env.sim).tobytes())
                ctrl = Trial(item, memory["probe"] if mode=="after_stop" else None,
                             memory["suffix"], immediate=mode=="immediate")
                row = score(env, ctrl, out)
                row.update(start=initial, used=ctrl.used)
                records[mode] = row
            a,b,c = records.values()
            require(a["start"] == b["start"] == c["start"], "unmatched initialization")
            require(c["steps"][:len(a["steps"])] == a["steps"] and c["used"], "stop prefix")
            require(a["stopped"] and c["stopped"] and not c["rejected"] and not c["errors"], "safety")
            if permanent:
                require(not c["success"] and all(s["capability"] != "i5h.pick" for s in c["steps"]),
                        "unjustified grasp")
            slug = f"{item}__s{seed}__" + ("permanent" if permanent else "moving")
            save(out / (slug + ".json"), records)
            rows.append(dict(item=item,seed=seed,permanent=permanent,
                             discovery_object=item==SOURCE,
                             success={k:v["success"] for k,v in records.items()},
                             stopped={k:v["stopped"] for k,v in records.items()}))
            print(slug, rows[-1]["success"], flush=True)
    require(digest((out / "memory.json").read_bytes()) == frozen, "memory drift")
    save(out / "summary.json", dict(memory_sha256=frozen,rows=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    dest = parser.parse_args().out.resolve()
    os.chdir(ROOT / "llm")
    run(dest)

