"""Inspect a fixed public MuJoCo snapshot alongside Isaac evidence. No scoring or peer code execution."""
import argparse
import ast
from collections import Counter
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired_isaac.exchange import check_result, hashfile, jsonl, read, require, safe_id

PIN = "fb62884ec3b365946e3bff3488eea254a16d69b0"
TRACES = "docs/paired-trace.html"
TABLE = "docs/paired-results/episodes.csv"


class GitSource:
    """Read committed blobs, ignoring the working tree and forbidding lazy network fetches."""

    def __init__(self, repo):
        self.repo = repo
        self.hashes = {}
        require(self.git("rev-parse", "HEAD").decode().strip() == PIN, "unexpected peer HEAD")

    def git(self, *args):
        return subprocess.run(
            ["git", "--no-lazy-fetch", "--no-replace-objects", "--no-optional-locks",
             "-C", str(self.repo), *args], check=True, capture_output=True, timeout=30,
            env={**os.environ, "GIT_ALLOW_PROTOCOL": "", "GIT_NO_LAZY_FETCH": "1"}).stdout

    def text(self, name):
        raw = self.git("cat-file", "blob", PIN + ":" + name)
        self.hashes[name] = hashlib.sha256(raw).hexdigest()
        return raw.decode("utf-8-sig")


def literal(src, var):
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == var
                                                for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("missing peer constant " + var)


def parse_public(csv_text, html):
    reader = csv.DictReader(io.StringIO(csv_text))
    cols = reader.fieldnames
    require(cols and len(set(cols)) == len(cols), "ambiguous CSV header")
    episodes = list(reader)
    ids = {r["episode_id"] for r in episodes}
    require(len(ids) == len(episodes) == 440 and all(ids), "incomplete or duplicate CSV")
    require(all(None not in r and None not in r.values() for r in episodes), "broken CSV")
    marker = '<script type="application/json" id="data">'
    require(html.count(marker) == 1, "ambiguous pilot data")
    data = json.loads(html.split(marker)[1].split("</script>")[0])
    pilot = data["entries"]
    pids = {r["case"]["episode_id"] for r in pilot}
    require(len(pilot) == len(pids) == 12 and pids.isdisjoint(ids), "pilot overlap or duplicate")
    require({(r["case"]["variant"], r["case"]["mode"], r["case"]["clock"]) for r in pilot}
            == {(v, m, c) for v in ("normal", "miss", "jam") for m in ("open", "rule")
                for c in ("0", "1")}, "pilot coverage")
    for x in pilot:
        prev = 0
        for step in x["public"]:
            require(prev == step["obs"]["sample_tick"] <= step["tick"] <= step["end_tick"],
                    "pilot timeline")
            prev = step["end_tick"]
        require(x["public"] and all(e["episode_id"] == x["case"]["episode_id"] and
                                    0 <= e["tick"] <= prev for e in x["events"]), "pilot events")
    return episodes, data


def from_join(folder):
    # Only read the provisional Isaac side of the frozen full-outer export.
    lines = (folder / "SHA256SUMS").read_text("ascii").splitlines()
    names = {"summary.json", "differences.jsonl", "differences.csv"}
    require(sorted(x[66:] for x in lines) == sorted(names), "unexpected join members")
    for line in lines:
        require(hashfile(folder / line[66:]) == line[:64], "damaged join")
    meta = read(folder / "summary.json")
    sources = meta["sources"]
    require(all(x["engine"] == "isaac" and x["provisional"] for x in sources),
            "requires an Isaac-only provisional export")
    entries = jsonl(folder / "differences.jsonl")
    require(all(x["classification"] == "unpaired" and not x.get("mujoco") for x in entries),
            "unexpected paired row")
    rows = [e["isaac"] for e in entries]
    require(Counter((r["source_run"], r["source_sha256"]) for r in rows) ==
            Counter({(s["run_id"], s["sha256"]): s["episodes"] for s in sources}), "source coverage")
    return rows, hashfile(folder / "SHA256SUMS")


def local_rows(args):
    dirs = {}
    if args.bundles:
        rows, sums = [], []
        for folder in args.bundles:
            bundle = check_result(folder, "isaac")
            require(bundle["run"]["provisional"], "only provisional sources")
            sums.append(bundle["sha256"])
            for r in bundle["rows"]:
                rows.append(r)
                dirs[r["episode_id"]] = folder / "episodes" / r["episode_id"]
        return rows, {"bundle_sha256": sorted(sums)}, dirs
    rows, digest = from_join(args.join)
    for view in args.views:
        for d in (view / "evidence").iterdir():
            require(d.name not in dirs, "ambiguous local evidence")
            dirs[d.name] = d
    return rows, {"join_manifest_sha256": digest}, dirs


def overlap(rows, public, keys):
    require(len({r["episode_id"] for r in rows}) == len(rows) and rows, "duplicate Isaac input")
    require(all(r["contract_sha256"] is None for r in rows), "expected provisional Isaac rows")
    counts = []
    for cols in (["task", "layout", "seed"], ["task", "layout", "seed", "variant"]):
        def project(records):
            return Counter(tuple(str(r[f]) for f in cols) for r in records)
        a, b = project(rows), project(public)
        shared = a.keys() & b.keys()
        counts.append(dict(columns=cols, distinct_shared=len(shared),
                           isaac_rows=sum(a[k] for k in shared), mujoco_rows=sum(b[k] for k in shared)))
    return dict(isaac_rows=len(rows), mujoco_csv_rows=len(public), shared_labels_only=counts,
                private_key_columns_missing_from_csv=sorted(set(keys) - set(public[0])),
                eligible_pairs=0, first_physical_divergence_tick=None,
                blockers=["provisional_isaac", "no_peer_READY_bundle_in_snapshot",
                          "no_peer_raw_signals_or_initial_state", "different_action_interfaces"])


def isaac_timeline(row, folder):
    eid = safe_id(row["episode_id"])
    src = read(folder / "episode.json")
    require(all(k in row and row[k] == v for k, v in src.items()), "local view disagrees with row")
    public, events = (jsonl(folder / name) for name in ("public.jsonl", "events.jsonl"))
    commits = [e for e in events if e["kind"] == "request"]
    require(all(e["episode_id"] == eid for e in events) and len(public) == len(commits) > 0,
            "Isaac request coverage")
    require(all(s["request"] == e["value"] and s["submit_tick"] == e["tick"]
                for s, e in zip(public, commits)), "Isaac request mismatch")
    return dict(episode_id=eid, replicate=row["replicate"], fault_schedule_id=row["fault_schedule_id"],
                public_sha256=hashfile(folder / "public.jsonl"), events_sha256=hashfile(folder / "events.jsonl"),
                first_sample=public[0]["obs"]["sampled_tick"], requests=len(public),
                actions=[[s["request"]["skill"], s["submit_tick"]] for s in public if "skill" in s["request"]],
                events=[[e["kind"], e["tick"]] for e in events
                        if e["kind"] not in ("request", "receipt", "termination")],
                end_tick=row["steps"], limit_ticks=row["budget"]["ticks"])


def pilot_timeline(entry):
    public = entry["public"]
    return dict(episode_id=entry["case"]["episode_id"], first_sample=public[0]["obs"]["sample_tick"],
                requests=len(public), end_tick=public[-1]["end_tick"],
                actions=[[s["request"]["skill"], s["tick"]] for s in public
                         if s["request"].get("skill") not in (None, "wait")],
                events=[[e["kind"], e["tick"]] for e in entry["events"]])


def build(args):
    peer = GitSource(args.peer)
    episodes, data = parse_public(peer.text(TABLE), peer.text(TRACES))
    verify = json.loads(peer.text("docs/paired-results/verification.json"))
    for name in (TABLE, TRACES):
        require(verify["documents"][Path(name).name] == peer.hashes[name], "public evidence digest")
    pilot, = [r for r in verify["pilot_or_bridge"] if r["run_id"] == data["source"]]
    require(pilot["digest"] == data["digest"] and pilot["summary"]["ran"] == 12, "pilot digest")
    wire = peer.text("benchmark/pairing/shared/wire.py")
    keys = literal(wire, "KEYS") + ("prompt_hash",)
    limits = literal(peer.text("benchmark/pairing/runner.py"), "LIMITS")
    require(any(data["source"] in line and "L0/1000" in line
                for line in peer.text("docs/paired.md").splitlines()) and
            re.fullmatch("[0-9a-f]{64}", data["digest"]), "pilot origin")
    rows, hashes, dirs = local_rows(args)
    report = overlap(rows, episodes, keys)
    report.update(scope="Public labels and independent timelines only. No common grade or inferred alignment.",
                  peer=dict(repository="terrense/aubo-rua-mujoco-bench", commit=PIN,
                            historical_contract=verify["contracts"]["interactive"],
                            historical_source=verify["source_commit"], git_blob_sha256=peer.hashes,
                            pilot_source=data["source"], pilot_claimed_digest=data["digest"],
                            pilot_rows_outside_csv=len(data["entries"]), limit_ticks=limits),
                  isaac=hashes)
    examples = [r for r in rows if r["layout"] == 0 and r["seed"] == 1000 and r["policy"] == "feedback"
                and r["clock"]["rho"] == 0 and r["budget"]["rounds"] == 48
                and r["permissions"]["profile"] == "public-v1"]
    belt = [r for r in examples if r["task"] == "D01" and r["replicate"] == 1]
    require(Counter(r["fault"] for r in belt) == Counter(["normal", "short", "jam"]), "D01 views")
    report["D01_L0_1000_paused"] = dict(
        tick_ms=2, convention="Each engine's own clock. [name, tick] for action submissions (wait and polls omitted) and native events.",
        limitations="Nonidentical first observation, skill interface and reset timing. Branch labels and trigger mechanics are not matched.",
        mujoco_rule_pilot={e["case"]["variant"]: pilot_timeline(e) for e in data["entries"]
                           if e["case"]["clock"] == "0" and e["case"]["mode"] == "rule"},
        isaac_feedback={r["fault"]: isaac_timeline(r, dirs[r["episode_id"]]) for r in belt})
    b, = [r for r in examples if r["task"] == "B01" and r["batch"] == "proof01"]
    m, = [r for r in episodes if (r["task"], r["seed"], r["layout"], r["mode"], r["clock"])
          == ("B01", "1000", "0", "rule", "0")]
    report["B01_L0_1000_paused"] = dict(
        mujoco_csv=dict(episode_id=m["episode_id"], requests=int(m["requests"]), end_tick=int(m["end_tick"]),
                        actions=None, events=None),
        isaac_feedback=isaac_timeline(b, dirs[b["episode_id"]]))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--peer", type=Path, required=True)
    sources = ap.add_mutually_exclusive_group(required=True)
    sources.add_argument("--join", type=Path)
    sources.add_argument("--bundles", type=Path, nargs="+")
    ap.add_argument("--views", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    report = build(args)
    with args.out.open("x", encoding="utf8", newline="\n") as out:
        json.dump(report, out, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")
    print("diagnostic only", report["isaac_rows"], report["mujoco_csv_rows"], report["eligible_pairs"])


if __name__ == "__main__":
    main()
