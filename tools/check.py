"""Read-only audit of the reference experiment. No network, rendering or training."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def run(*args):
    task = subprocess.run([sys.executable, "-B", *args], cwd=ROOT, capture_output=True,
                          text=True, encoding="utf8", errors="replace")
    if task.returncode:
        raise RuntimeError(task.stdout + task.stderr)
    return task.stdout


def check_archive():
    run("v1/test_rua.py")
    a = json.loads(run("v1/audit.py", "v1/run"))
    require(a["passed"] and a["verified_recoveries"] == 22, "v1 audit")
    print("V1 verified 22 clean/fault pairs", flush=True)
    run("v2/reproduce.py", "--audit", "run")
    v2 = ROOT / "v2/run"
    episodes = sum((load(v2 / suite / "results.json") for suite in ("base", "line")), [])
    require(len(set(x["id"] for x in episodes)) == len(episodes) == 462, "episode count")
    require(sum(x["success"] for x in episodes) == 429, "V2 verdicts")
    require(sum(x["recovered"] for x in episodes) == 330, "V2 recoveries")
    prompts = [x["messages"][1]["content"] for x in rows(v2 / "rua/sft.jsonl")]
    require(len(prompts) == sum(x["steps"] for x in episodes) == 6864, "V2 labels")
    print(f"V2 verified 462 episodes, {len(prompts)} decisions, {len(set(prompts))} distinct user inputs", flush=True)
    audit = json.loads(run("llm/audit.py", "--check-only"))
    require((audit["upstream_git_blobs"], audit["paired_initial_states"], audit["model_calls"])
            == (24, 20, 398), "model receipts")
    print("RUA verified 24 upstream blobs, 20 matched pairs and 398 archived calls", flush=True)


def check_study(folder):
    summary = load(folder / "summary.json")
    memory = load(folder / "memory.json")
    require(hashlib.sha256((folder / "memory.json").read_bytes()).hexdigest() == summary["memory_sha256"],
            "memory changed")
    prefs = list(rows(folder / "preferences.jsonl"))
    require(len(memory) == len(prefs) == summary["verified_entries"] == 2, "memory count")
    for record in memory.values():
        proof = load(folder / record["proof"])
        branches = proof["branches"]
        winner = branches["recorded_candidate"]
        reject = branches["reference"]
        require(proof["object_id"] == "018_microphone" and proof["seed"] == 0, "mining scope")
        require(all(x["start"] == proof["matched_state"] for x in branches.values()), "branch start")
        with np.load(folder / ("state_" + proof["route"] + ".npz")) as z:
            require(hashlib.sha256(z["integration"].tobytes()).hexdigest() ==
                    proof["matched_state"]["integration"], "checkpoint")
        require(winner == branches["repeat_for_check"] and not winner["errors"]
                and not winner["rejected"] and winner["success"] and not reject["success"], "branch evidence")
        call = list(rows(ROOT / record["source"]))[record["call"] - 1]
        require(json.loads(call["response"]) == winner["first_decision"] and
                record["skill"] == winner["first_decision"]["capability"], "proposal provenance")
        require(any(x["prompt"] == proof["public"] and x["chosen"] == winner["first_decision"]
                    and x["rejected"] == reject["first_decision"] for x in prefs), "preference")
    items, seeds = summary["held_out_objects"], summary["test_seeds"]
    require("018_microphone" not in items and len(set(items)) == 10 and 0 not in seeds, "object split")
    expected = {(r, i, s) for r in ("direct", "relay", "conveyor") for i in items for s in seeds}
    controls = []
    pairs = list(rows(folder / "pairs.jsonl"))
    for row in pairs:
        pair = load(folder / "pairs" / (row["id"] + ".json"))
        a, b = pair["without"], pair["with"]
        require(a["start_state"] == b["start_state"] and not a["hits"], "pair start")
        require((a["success"], b["success"], len(b["hits"]), b["rejected"]) ==
                (row["baseline"], row["memory"], row["hits"], row["rejects"]), "pair summary")
        if row["condition"] == "read_gap":
            expected.remove((row["route"], row["item"], row["seed"]))
            require(not a["success"] and b["success"] and len(b["hits"]) == 1
                    and not b["rejected"] and not b["errors"], row["id"])
            j = b["hits"][0]["turn"] - 1
            require(j > 0 and a["steps"][:j] == b["steps"][:j], "pair public prefix")
            step = b["steps"][j-1]
            r = step["result"]
            skill = step["capability"]
            require(skill == b["steps"][j]["capability"] == b["hits"][0]["skill"]
                    and skill in {"i5h.verify_grasp", "station.check_load"}
                    and r["status"] == "completed" and r["sample_valid"] is False
                    and r["measurement_age_ms"] > 0
                    and r["held" if skill == "i5h.verify_grasp" else "loaded"] is None, "invalid recall")
        else:
            controls.append(row)
            require(a == b, "control changed")
    require(not expected and controls == summary["controls"] and
            sorted(x["condition"] for x in controls) == ["clean", "jam", "uncertain"], "coverage")
    n = len(items) * len(seeds)
    for route in ("direct", "relay", "conveyor"):
        require(summary["main"][route] == dict(pairs=n, baseline=0, memory=n, hits=n, rejects=0), "counts")
    print(f"Verified 2 forks, {n*3} read-gap pairs and 3 unchanged controls")


def check_scan(folder):
    report = load(folder / "summary.json")
    bank = load(folder / "memory.json")
    require(hashlib.sha256((folder / "memory.json").read_bytes()).hexdigest() == report["memory_sha256"],
            "scan memory changed")
    proof = load(folder / "branches.json")
    with np.load(folder / "state.npz") as state:
        require(hashlib.sha256(state["integration"].tobytes()).hexdigest() == proof["start"]["integration"],
                "scan checkpoint")
    candidates = proof["candidates"]
    require(len(proof["history"]) == 19 and len(candidates) == 6, "diagnostic coverage")
    require([p for p, r in candidates.items() if r["success"]] == [bank["probe"]]
            and candidates[bank["probe"]] == load(folder / "repeat.json"), "diagnostic branch")
    expected = {(item, s, permanent) for item, s in [("018_microphone", 0), ("001_bottle", 1),
                ("079_remotecontrol", 2), ("032_screwdriver", 1)] for permanent in (True, False)}
    for row in report["rows"]:
        item, seed, permanent = row["item"], row["seed"], row["permanent"]
        expected.remove((item,seed,permanent))
        label = "permanent" if permanent else "moving"
        trial = load(folder / f"{item}__s{seed}__{label}.json")
        a,b,c = [trial[m] for m in ("reference","immediate","after_stop")]
        require(all(r["start"] == a["start"] and r["stopped"] and row["stopped"][k]
                    and r["success"] == row["success"][k] for k,r in trial.items()), "unmatched trial")
        require((a["success"],b["success"],c["success"]) == (False,False,not permanent), "scan outcome")
        n = len(a["steps"])
        require(c["steps"][:n] == a["steps"] and c["steps"][n]["capability"] == bank["probe"]
                and c["steps"][n]["result"]["in_zone"] == (not permanent), "scan prefix")
        if permanent:
            require(not any(t["capability"] == "i5h.pick" for t in c["steps"]), "unconfirmed pick")
    require(not expected, "missing scan case")
    print("Verified 5 inspection candidates and 24 conveyor trials")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT / "counterfactual/run")
    parser.add_argument("--study-only", action="store_true")
    parser.add_argument("--scan", type=Path, default=ROOT / "counterfactual/scan")
    args = parser.parse_args()
    if not args.study_only:
        check_archive()
        check_scan(args.scan)
    check_study(args.study)

