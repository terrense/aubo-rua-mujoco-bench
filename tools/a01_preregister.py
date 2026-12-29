"""Plan an RGB regression on previously published cases. Never run or resolve an episode."""
import argparse
import ast
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.catalog import index
from benchmark.pairing.shared import wire
from benchmark.runner import pair


CONFIG = "configs/a01-oracle.json"
LOCK = "RUA_CORE_LOCK.json"
SYSTEM = "benchmark/runner/baseline.py"
GRADER = "benchmark/verifiers/a01.py"
MODEL = "benchmark/runner/local_cpu/qwen.lock.json"
FILES = (CONFIG, LOCK, SYSTEM, GRADER, MODEL, "benchmark/catalog/index.py",
         "benchmark/runner/pair.py", "benchmark/runner/rgb.py", "benchmark/runner/invoke.py",
         "benchmark/adapters/arm.py", "benchmark/verifiers/rgb_audit.py")
TREES = ("benchmark_release/stage3/attempts/A01", "benchmark_release/stage3/records/A01")
NAMES_SHA256 = "fc4e30cbec8af37918f93bf668ddc5b24ffd68e65a23e15b9c52f0d3e37f27db"


def cohort(keys, config, consumed):
    """Enumerate IDs only. Do not call catalog.cases(), resolve(), audit() or a scene builder."""
    task, layout, seed = consumed
    wire.require((task, layout, seed) == ("A01", 4, 1040) and config["task"] == task,
                 "review the previous registration before changing layouts")
    wire.require(config["dev"] == [1000, 1001, 1002]
                 and config["diagnostic"] == list(range(1010, 1040)), "prior exposure list changed")
    reserved = set(config["dev"] + config["diagnostic"] + [seed])
    pool = [key for key in keys if key[:2] == (task, layout)]
    wire.require(sorted(pool) == [(task, layout, s) for s in range(1040, 1050)],
                 "layout inventory or multiplicity changed")
    return [list(k) for k in sorted(pool) if k[2] not in reserved]


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def archive_names(revision):
    # Git reads tree objects only. Never open a record, reset vector or solution.
    return git("ls-tree", "-r", "--name-only", revision, "--", *TREES).decode().splitlines()


def exposure(cases, names):
    """Check the fixed inventory of public paths, without making claims about their contents."""
    selected = []
    for task, layout, seed in cases:
        stem = f"{task}/L{layout}-{seed}"
        matches = [name for name in names if "/" + stem in name]
        attempts = [name for name in matches if re.fullmatch(
            rf"benchmark_release/stage3/attempts/{stem}-[0-9a-f]{{12}}\.json\.gz", name)]
        record = f"benchmark_release/stage3/records/{stem}.json.gz"
        wire.require(len(matches) == 2 and len(attempts) == 1 and record in matches,
                     "review changed public archive names for " + stem)
        selected.extend(matches)
    digest = wire.sha(("\n".join(sorted(selected)) + "\n").encode())
    wire.require(digest == NAMES_SHA256, "unexpected public path digest")
    return dict(method="git ls-tree -r --name-only", historical_revision=index.UPSTREAM_COMMIT,
                stage3_attempt_names=len(cases), stage3_record_names=len(cases),
                sorted_path_sha256=digest, public_case_ids=[f"{t}/L{l}-{s}" for t, l, s in cases],
                inference="Public Stage 3 records exist. Prior RGB access or execution is unknown.")


def audit_history():
    cases = cohort(index.KEYS, json.loads((ROOT/CONFIG).read_bytes()), pair.CASE)
    old = exposure(cases, archive_names(index.UPSTREAM_COMMIT))
    current = exposure(cases, archive_names("HEAD"))
    wire.require(old == current, "historical public inventory changed")
    return current


def proposal():
    # Only public configuration, source files and tracked path names are needed.
    revision = git("rev-parse", "HEAD").decode().strip()
    files = {name: (ROOT/name).read_bytes() for name in FILES}
    for name, data in files.items():
        wire.require(data == git("show", f"{revision}:{name}"), "uncommitted input " + name)
    digests = {name: wire.sha(data) for name, data in files.items()}
    config, lock = json.loads(files[CONFIG]), json.loads(files[LOCK])
    wire.require(digests[GRADER] == pair.GRADER and digests[MODEL] == pair.MODEL["model_lock"],
                 "model or physical checks changed")
    prompts = [ast.literal_eval(node.value) for node in ast.parse(files[SYSTEM]).body
               if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "SYSTEM" for t in node.targets)]
    wire.require(len(prompts) == 1 and wire.sha(prompts[0].encode()) == pair.MODEL["system"],
                 "system prompt changed")
    pin = dict(bench_sha=revision, core_sha=lock["commit"], core_sha256=lock["source_sha256"],
               adapter_tree=git("rev-parse", revision + ":benchmark/adapters").decode().strip(),
               lock_sha256=digests[LOCK])
    # Keep the previous model, time and observation contract without granting
    # the new IDs to the executable one-pair runner.
    protocol = pair.registration(pin)
    for k in ("case", "split", "first_registration"):
        del protocol[k]
    wire.require(config["command_steps"] == protocol["budget"] == 2926
                 and config["reset_steps"] == protocol["reset_steps"] == 140
                 and config["time_step_s"] == lock["physics"]["dt_s"] == .002
                 and config["verifier"] == "A01-oracle-v2"
                 and protocol["backends"] == ["mujoco", "isaac"], "budget or protocol change")
    candidates = cohort(index.KEYS, config, pair.CASE)
    prior = exposure(candidates, archive_names(revision))
    return dict(**protocol, status="proposal-only", execution_authorized=False,
                split="regression", blind=False, holdout_eligible=False, public_history=prior,
                cases=candidates, planned_pairs=len(candidates), planned_episodes=2*len(candidates),
                previously_consumed=list(pair.CASE), physics=lock["physics"], input_sha256=digests,
                sampling="All remaining published IDs of layout 4 in ascending order. No substitution.",
                eligibility="Previously published Stage 3 cases. Engineering regression only.",
                execution="One fresh attempt per engine per case, serially in listed order. No adaptive stopping.",
                primary="Count cases with two verified passes divided by nine planned pairs.",
                secondary="Report paired cells and engine-specific confirmed passes. No pooling with oracle runs.",
                missing="Disclose refusals, timeouts, invalid and missing evidence separately. Keep denominator nine.",
                repeats="Record every attempt separately. No first-use or blind-test claims.",
                scope="One fixed layout. No population or cross-layout inference.")


def record(folder, plan, *, verify):
    raw = wire.encode(plan)
    files = {"proposal.json": raw, "proposal.sha256": (wire.sha(raw) + "\n").encode()}
    if verify:
        wire.require({p.name for p in folder.iterdir()} == set(files), "unexpected proposal contents")
        for name, content in files.items():
            wire.require((folder/name).read_bytes() == content, "proposal drift " + name)
    else:
        folder.mkdir(exist_ok=False)
        for name, content in files.items():
            with (folder/name).open("xb") as stream:
                stream.write(content)
    return wire.sha(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path, help="create a new proposal directory")
    mode.add_argument("--verify", type=Path, help="compare an existing directory with this exact checkout")
    mode.add_argument("--audit-history", action="store_true", help="check path names in both Git trees")
    args = parser.parse_args()
    plan = audit_history() if args.audit_history else proposal()
    if args.out or args.verify:
        print(record(args.out or args.verify, plan, verify=args.verify is not None))
    else:
        print(json.dumps(plan, indent=2, allow_nan=False))
