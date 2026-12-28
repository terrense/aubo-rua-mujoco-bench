"""Conservative full outer join. No physics or policy execution."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import csv
import io
import random

from .exchange import (BASE, KEY, VALID, canonical, check_result, checksums, discover,
                       key, ready_runs, require, root_path, write, run_adapter, validate_rows,
                       verify_files, hashfile)

CELLS = ("both_pass", "mujoco_only_pass", "isaac_only_pass", "both_fail")
FIELDS = ("controller_sha256", "geometry_sha256", "implementation_sha256",
          "asset_id", "physical_variant_id", "collision_proxy", "support", "physics")
SIDES = ("isaac", "mujoco")


def _index(rows):
    table, by_base = {}, defaultdict(list)
    for row in rows:
        k = key(row)
        require(k not in table, "duplicate key within one engine across supplied runs")
        table[k] = row
        by_base[key(row, BASE)].append(row)
    return table, by_base


def _eligible(r, contract):
    if r["contract_sha256"] is None:
        return "provisional"
    if r["contract_sha256"] != contract:
        return "unverified_contract"
    if r["status"] not in VALID:
        return r["status"]
    return None


def _unpaired(side, row, why, differences=None):
    return {side:row, "mujoco" if side == "isaac" else "isaac":None,
            "classification":"unpaired", "reason":why, "mismatch_fields":differences or []}


def _diff(a, b, fields):
    return [k for k in fields if canonical(a.get(k)) != canonical(b.get(k))]


def _diagnosis(a,b):
    from .onset import first
    return first(a.get("events"),b.get("events"))


def join(isaac, mujoco, *, contract):
    """Pure join of pre-validated records. A nonmatch never affects the four cells."""
    a, ga = _index(isaac)
    b, gb = _index(mujoco)
    rows = []
    for k in sorted(set(a) | set(b)):
        left, right = a.get(k), b.get(k)
        if not left or not right:
            row, side, peers = (left,"isaac",gb) if left else (right,"mujoco",ga)
            candidates = peers.get(key(row,BASE), [])
            fields = sorted({name for r in candidates for name in _diff(row,r,KEY)})
            missing = "missing_mujoco" if left else "missing_isaac"
            why = _eligible(row,contract) or ("configuration_mismatch" if candidates else missing)
            rows.append(_unpaired(side,row,why,fields))
            continue
        differences = _diff(left,right,("case_id","group_id","prompt_sha256","policy_params"))
        first, second = _eligible(left,contract), _eligible(right,contract)
        if first or second or differences:
            why = "configuration_mismatch" if differences else "counterpart_ineligible"
            rows.extend((_unpaired("isaac",left,first or why,differences),
                         _unpaired("mujoco",right,second or why,differences)))
            continue
        idx = (0 if left["passed"] else 1)+(0 if right["passed"] else 2)
        rows.append(dict(isaac=left,mujoco=right,classification=CELLS[idx],reason=None,
                         mismatch_fields=[], implementation_differences=_diff(left,right,FIELDS),
                         unknown_implementation_fields=[f for f in FIELDS if f not in left or f not in right],
                         diagnosis=_diagnosis(left,right)))
    return rows


def _counts(rows):
    cells = Counter(r["classification"] for r in rows)
    return dict(paired=len(rows)-cells["unpaired"],unpaired=cells["unpaired"],
                **{k:cells[k] for k in CELLS},
                reasons=dict(Counter(r["reason"] for r in rows if r["reason"])))


def _group_stats(rows):
    """Resample entire base scenes, only for cells with at least ten distinct groups."""
    clusters = defaultdict(list)
    for r in rows:
        if r["classification"] in CELLS:
            a, b = r["isaac"], r["mujoco"]
            clusters[a["group_id"]].append(int(a["passed"])-int(b["passed"]))
    n = len(clusters)
    out = dict(base_groups=n, paired=sum(map(len,clusters.values())), interval=None)
    if n < 10:
        out["scope"] = "case_diagnostics_only"
        return out
    totals = [(sum(x),len(x)) for x in clusters.values()]
    def mean(items):
        return sum(x[0] for x in items)/sum(x[1] for x in items)
    rng = random.Random(17)
    estimates = sorted(mean(rng.choices(totals,k=n)) for _ in range(2000))
    out.update(scope="descriptive", method="cluster_percentile_95", draws=2000,
               seed=17, isaac_minus_mujoco=mean(totals), interval=[estimates[49],estimates[1949]])
    return out


def summary(rows):
    cells = defaultdict(list)
    for pair in rows:
        r = pair["isaac"] or pair["mujoco"]
        cells[key(r,("task","policy_hash","permissions","clock","budget"))].append(pair)
    groups = []
    for _, block in sorted(cells.items()):
        r = block[0]["isaac"] or block[0]["mujoco"]
        cell = {k:r[k] for k in ("task","policy_hash","permissions","clock","budget")}
        cell["counts"] = _counts(block)
        cell["inference"] = _group_stats(block)
        for side in SIDES:
            samples = [p[side] for p in block if p[side]]
            counts = Counter(s["status"] for s in samples)
            cell[side] = dict(planned=len(samples), ran=len(samples)-counts["unrun"],
                              valid=counts["valid"]+counts["timeout"], timeout=counts["timeout"],
                              unrun=counts["unrun"], infra_invalid=counts["infra_invalid"],
                              insufficient_evidence=counts["insufficient_evidence"],
                              provisional=sum(s["contract_sha256"] is None for s in samples))
        groups.append(cell)
    return groups


def _evidence(data, rows, info, side):
    run = data["run"]
    info.append(dict(engine=side, run_id=run["run_id"], sha256=data["sha256"],
                     contract_sha256=run["contract_sha256"], provisional=run["provisional"],
                     episodes=len(data["rows"])))
    for r in data["rows"]:
        rows.append(dict(r, source_run=run["run_id"], source_sha256=data["sha256"]))


def _csv(rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow([*BASE,"isaac_episode","mujoco_episode","classification","reason",
                     "mismatch_fields","implementation_differences","isaac_status","mujoco_status",
                     "isaac_passed","mujoco_passed","isaac_reason","mujoco_reason",
                     "first_observed_tick","first_observed_ms","channels"])
    for row in rows:
        r = row["isaac"] or row["mujoco"]
        values = [r[k] for k in BASE]
        def sides(field):
            if field=="reason":
                return [((row[s] or {}).get(field) or " | ".join(str(x) for x in (row[s] or {}).get("reasons",[])))
                        for s in SIDES]
            return [(row[s] or {}).get(field) for s in SIDES]
        values += [*sides("episode_id"),row["classification"],row["reason"],
                   "|".join(row["mismatch_fields"]),"|".join(row.get("implementation_differences",[])),
                   *sides("status"),*sides("passed"),*sides("reason")]
        diag=row.get("onset",{})
        tick=diag.get("first_observed_tick")
        values += [tick,2*tick if tick is not None else None,"|".join(diag.get("channels",[]))]
        writer.writerow(["'"+v if isinstance(v,str) and v.lstrip().startswith(("=","+","-","@"))
                         else v for v in values])
    return stream.getvalue().encode("utf-8-sig")



def _rejudge(data,source,adapter,contract_dir):
    """Return a new view. Preserve the acquisition SHA, original grades and all input identifiers."""
    answer = run_adapter(adapter,contract_dir,"rejudge",result_dir=str(Path(source).resolve()),
                         source_sha256=data["sha256"])
    require(answer.get("source_sha256")==data["sha256"] and verify_files(Path(source))==data["sha256"],
            "wrong or modified source during rejudgment")
    new = answer["results"]
    require(isinstance(new,list) and len(new)==len(data["rows"]), "missing rejudged row")
    indexed = {r["episode_id"]:r for r in new}
    require(set(indexed)=={r["episode_id"] for r in data["rows"]}, "changed rejudged episode set")
    output = []
    for old in data["rows"]:
        grade = indexed[old["episode_id"]]
        require(grade.get("status") in (old["status"],"insufficient_evidence","infra_invalid")
                or (old["status"]=="insufficient_evidence" and grade.get("status")=="valid"),
                "changed acquisition state")
        checks = grade["checks"]
        require(isinstance(checks,dict) and all(type(x) is bool for x in checks.values()),
                "invalid check result")
        if grade["status"]=="valid":
            require(checks and grade["passed"] is all(checks.values()),"inconsistent judgment")
        require(isinstance(grade["reasons"],list),"missing reasons")
        row = dict(old, contract_sha256=contract_dir.name,
                   original_judgment={k:old.get(k) for k in ("passed","status","reasons","checks")})
        row.update({k:grade[k] for k in ("passed","status","reasons","checks")})
        row["rejudge_adapter_sha256"] = hashfile(Path(adapter))
        output.append(row)
    validate_rows(output,contract=contract_dir.name,provisional=False)
    return dict(data,rows=output)


def compare(isaac, mujoco=None, *, out, root=None, adapter=None, rejudge=False):
    """If no peers are listed, consider only READY packages in results/mujoco."""
    out = Path(out)
    require(not out.exists(), "output must be a fresh directory")
    exchange = root_path(root)
    require(not out.resolve().is_relative_to(exchange.resolve()), "reports belong outside the exchange")
    state = discover(exchange,adapter=adapter)
    if rejudge:
        require(adapter and state["status"]=="ready", "rejudge needs a verified contract and --adapter")
    sources, ours, theirs, rejected = [], [], [], []
    paths={}
    for p in isaac:
        data = check_result(p,"isaac")
        if rejudge and data["run"]["provisional"]:
            data = _rejudge(data,p,adapter,exchange/"contracts"/state["contract_sha256"])
        paths[data["sha256"]]=Path(p)
        _evidence(data, ours, sources, "isaac")
    peers = ready_runs(exchange,"mujoco") if mujoco is None else mujoco
    for p in peers:
        try:
            other=check_result(p,"mujoco")
            paths[other["sha256"]]=Path(p)
            _evidence(other, theirs, sources, "mujoco")
        except (ValueError,OSError,KeyError,TypeError,AttributeError) as exc:
            if mujoco is not None:
                raise
            rejected.append(dict(run=Path(p).name,error=type(exc).__name__,reason="invalid_or_incompatible_result"))
    rows = join(ours,theirs,contract=state["contract_sha256"])
    from .onset import aligned
    for row in rows:
        if row["classification"] in CELLS:
            row["onset"]=aligned(row["isaac"],row["mujoco"],paths)
    report = dict(contract=state,sources=sources,rejected=rejected,rejudge=rejudge,
                  counts=_counts(rows),groups=summary(rows))
    out.mkdir(parents=True)
    write(out/"summary.json",report)
    (out/"differences.csv").write_bytes(_csv(rows))
    (out/"differences.jsonl").write_bytes(b"".join(canonical(row)+b"\n" for row in rows))
    (out/"SHA256SUMS").write_bytes(checksums(out))
    return report
