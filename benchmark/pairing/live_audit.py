"""Offline alignment audit for the RUA belt pilot, without provider or simulator imports.

python -B -m benchmark.pairing.live_audit RUN NEW_DIRECTORY
"""
import argparse
import gzip
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from .shared import belt, public, wire as w

FIXTURE = "3478caed9586c0ee64aa7ad0c581e7a35b478194aabb56c62e9e14d465fb0b13"
ORIGINAL = "ad9ab087fa322537228960b1e5a956fc1210c81a9390676d2d3bdb7724450db2"
SYSTEM = dict(rule="c9f733f0100c17da41c0670979ad9a898a634fb7e293dd36b92edfc7b1986d41",
              delegated="7f4a870f355d090af1d721bd3cd182497500e2f3577e98c795d9223d2909b8da",
              default="cd2eb85d0037e7546e266aa3809546957e47b034a9087e28aad7a87ece3c9cf6")
REVISED = "e69d6a499d3d7e55f86ca84a38e20a07c061856a9cbf894f6b9bfdb40a96f7e3"
RECOVERY = "db8bf583e504c9e1050cebfa7a79a2d71850e60f280c05989fcd26e7391ce0ab"
CURRENT = dict(rule="06d6353f85c6455d9f146e9b1c21552326fccacdfc38cbd430c3835dc29f058a",
               delegated="14657785b641edf6c601de873ae890f0f7f0de1491aa8864d457c199bdbd35be",
               default="06171964493b57a670c6ff44b2afec3ad15545ebfeaee6d71299ea6e4b7e56a2")
MODEL = dict(model="deepseek-flash", temperature=.1, max_tokens=180,
             thinking={"type": "disabled"}, response_format={"type": "json_object"})
USAGE = ("prompt_tokens", "completion_tokens", "total_tokens")
FIELDS = ("execution_status", "call_ok", "physical_effect_verified", "failure_code", "detail")


def same(a, b):
    return w.encode(a) == w.encode(b)


def parse(raw):
    # Match upstream agent_harness.agent.hosted_model.parse_json, including fenced responses.
    s = raw.strip()
    if s.startswith("\x60"*3):
        s = s.strip("\x60")
        if s.lower().startswith("json"):
            s = s[4:]
        s = s.strip()
    try:
        a = json.loads(s)
    except json.JSONDecodeError:
        start, end = s.find("{"), s.rfind("}")
        if start < 0 or end <= start:
            raise
        a = json.loads(s[start:end+1])
    if not isinstance(a, dict):
        raise ValueError("non-object")
    return a


def decision(raw, caps, legacy):
    """Reconstruct the transport's validation separately from HostedModelPolicy."""
    try:
        ans = parse(raw)
    except ValueError:
        return dict(op="finish", claim="incomplete"), "adapter_invalid_json", False
    finish = "finish" in ans
    allowed = {"finish", "claimed_success", "reason"} if finish else {"capability", "arguments", "reason"}
    extra = set(ans) - allowed
    bad = (ans["finish"] is not True or type(ans.get("claimed_success")) is not bool) if finish else (
        not isinstance(ans.get("capability"), str) or not isinstance(ans.get("arguments", {}), dict))
    metadata = not legacy and ans.get("type") == "json_object"
    if metadata:
        extra.discard("type")
    if bad or extra:
        why = "adapter_invalid_fields" if bad else (
            "adapter_extra_type" if extra == {"type"} else "adapter_extra_fields")
        return dict(op="finish", claim="incomplete"), why, metadata
    if finish:
        claim = "delivered" if ans["claimed_success"] else (
            "isolated" if ans.get("reason") == "isolated" else "incomplete")
        return dict(op="finish", claim=claim), "model_"+claim, metadata
    if ans["capability"] not in caps:
        return dict(op="finish", claim="incomplete"), "invalid_capability", metadata
    return dict(op="act", skill=ans["capability"][5:], args=ans.get("arguments", {})), "action", metadata


def expected_request(obs, history, receipt, old_fixture):
    names = ["cell."+name for name in obs["tools"]]
    args = {} if old_fixture else {"cell.wait": "ticks", "cell.arm_monitor": "on_arrival, on_stall"}
    caps = [f"{n}({args.get(n, '-')}) [atomic, risk=simulation, mutates=true]" for n in sorted(names)]
    previous = [dict(action="cell."+h["request"]["skill"], args=h["request"]["args"],
                     status=h["reply"]["status"], sample=h["obs"]["sample_tick"],
                     commit=h["tick"], end=h["end_tick"]) for h in history]
    if not old_fixture:
        for step, h in zip(previous[-2:], history[-2:]):
            step["prior_sensors"] = h["obs"]["sensors"]
    payload = dict(obs, tools=names, history=previous)
    if receipt is not None:
        payload["receipt"] = receipt
    return dict(capabilities=names, view=dict(capabilities=caps, payload=payload,
                                              state_version=obs["obs_seq"]))


def ledger(folder):
    # No WAL recovery, writes, attachment or journal creation on the source.
    path = folder / "ledger.sqlite"
    w.require(not (folder / "ledger.sqlite-wal").exists(), "uncheckpointed ledger")
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA trusted_schema=OFF")
        w.require(db.execute("PRAGMA quick_check").fetchone()[0] == "ok", "ledger integrity")
        cmds = [dict(r) for r in db.execute("SELECT * FROM commands ORDER BY rowid")]
        events = defaultdict(list)
        for e in db.execute("SELECT command_id,kind,payload FROM events ORDER BY id"):
            events[e["command_id"]].append((e["kind"], json.loads(e["payload"])))
    w.require(set(events) == {c["command_id"] for c in cmds}, "ledger event coverage")
    w.require(len({c["episode_id"] for c in cmds}) <= 1, "mixed ledger episodes")
    return cmds, events


def receipt_for(c, events, reply, state, check, issue):
    rec = json.loads(c["receipt_json"])
    check(rec["command_id"] == c["command_id"] and rec["episode_id"] == c["episode_id"]
          and rec["resource_key"] == c["resource_key"] == "workcell", "ledger_identity")
    check(events[0] == ("submitted", {"capability": c["capability"]}), "ledger_submission")
    status = c["status"]
    if status == "running":
        # Early backend used REJECTED + None, which ExecutionReceipt explicitly forbids.
        check(reply["status"] == "blocked" and [x[0] for x in events] == ["submitted", "started"]
              and rec["execution_status"] == "queued", "unexpected_unfinished_ledger")
        issue("missing_terminal_receipt")
        return dict(execution_status="failed", call_ok=False, failure_code="internal_error",
                    physical_effect_verified=None,
                    detail="ValueError: rejected execution cannot claim a physical effect")
    check([x[0] for x in events] == ["submitted", "started", "finished"] and
          same(events[-1][1], rec), "ledger_event_chain")
    check(c["created_at"] <= c["finished_at"] and rec["started_at"] <= rec["finished_at"]
          and c["finished_at"] == rec["finished_at"], "ledger_times")
    check(rec["execution_status"] == status and int(rec["call_ok"]) == c["call_ok"] and
          rec["failure_code"] == c["failure_code"] and rec["detail"] == c["detail"] and
          rec["physical_effect_verified"] == c["physical_effect_verified"], "ledger_fields")
    check(same(reply, rec["result"]), "ledger_reply")
    if state == "partial_deadline":
        check(status == "unknown" and not rec["call_ok"] and rec["physical_effect_verified"] is None
              and rec["failure_code"] == "execution_uncertain",
              "partial_action_feedback")
    elif state in ("late_unexecuted", "invalid_request"):
        check(not rec["call_ok"] and status == "failed" and rec["failure_code"] == "action_aborted"
              and rec["physical_effect_verified"] is False, "terminal_action_feedback")
    else:
        ok = reply["status"] == "completed"
        check(rec["call_ok"] is ok and ((ok and status == "completed" and rec["failure_code"] is None
              and rec["physical_effect_verified"] is None) or
              (not ok and status == "failed" and rec["failure_code"] == "action_aborted"
               and rec["physical_effect_verified"] is False)), "execution_status")
    return {k: rec[k] for k in FIELDS}


def raw_projection(raw, tick):
    # Subset reconstructible from the post-integration belt channels without a simulator.
    if tick == 0:
        return {}
    rows = raw["rows"]
    r = belt.Row(*rows[tick-1])
    ray = rows[tick-tick%5-1][16] if tick >= 5 else 0
    return dict(**belt.panel(r.tray_x, r.belt_v, r.drive, ray),
                stall_alarm=bool(r.alarm), isolated=bool(r.lockout), protection=bool(r.protected),
                withdrawn=r.left_x < -.75 and r.right_x > .75 and min(r.left_z, r.right_z) > 1.1)


def usage(entry, fixture, seen, check):
    name = entry["model_returned"]
    if fixture:
        check(name == "fixture" and entry.get("usage") is None, "fixture_identity")
        return {}
    check(name == MODEL["model"] or ("4.1" in name.lower() and "flash" in name.lower()
          and "deepseek" in name.lower()), "provider_model")
    rid = entry.get("response_id")
    check(isinstance(rid, str) and bool(rid) and rid not in seen, "provider_response_id")
    seen.add(rid)
    u = entry.get("usage") or {}
    check(isinstance(entry.get("finish_reason"), str), "provider_finish_reason")
    if not all(type(u.get(k)) is int and u[k] >= 0 for k in USAGE):
        check(False, "missing_token_counts")
        return {}
    check(u["prompt_tokens"]+u["completion_tokens"] == u["total_tokens"], "token_sum")
    if "prompt_cache_hit_tokens" in u and "prompt_cache_miss_tokens" in u:
        check(u["prompt_cache_hit_tokens"]+u["prompt_cache_miss_tokens"] == u["prompt_tokens"],
              "token_cache_sum")
    return {k: u[k] for k in USAGE}


def failure(report):
    causes = []
    if not report.get("valid"):
        causes.append("本轮未取得有效运行结果")
    end = report.get("ending")
    reasons = dict(adapter_extra_type="适配层因多余 type 字段改写为 incomplete",
                   adapter_extra_fields="适配层因额外字段改写为 incomplete",
                   adapter_invalid_fields="回复字段类型或必填项不合约，适配层改写为 incomplete",
                   adapter_invalid_json="无法解析回复，适配层改写为 incomplete",
                   invalid_capability="未列出的技能被 RUA 转为未完成",
                   model_incomplete="模型主动申报未完成",
                   late_unexecuted="收到决策前已截止，最后一次回复未提交到仿真",
                   partial_deadline="动作已经提交，在执行途中到达截止时刻",
                   invalid_request="请求未通过参数校验，未提交到仿真",
                   budget="轮数耗尽，未收到有效结束声明",
                   deadline="最后一次动作结束时已达截止时刻")
    if end in reasons:
        causes.append(reasons[end])
    if report.get("protection"):
        causes.append("保护器接管停带，不能归功于策略")
    if report.get("failed_checks"):
        causes.append("未满足的判据为 " + "、".join(report["failed_checks"]))
    if report.get("issues"):
        causes.append("审计缺口为 " + "、".join(report["issues"]))
    if report.get("errors"):
        causes.append("记录核验异常为 " + "、".join(report["errors"]))
    return "。".join(causes)


def episode(folder, case, cfg, row, report, trace, seen):
    errors, issues = report["errors"], report["issues"]
    index = 0

    def check(ok, label):
        if not ok:
            errors.append(f"{index}/{label}" if index else label)

    def issue(label):
        issues.append(f"{index}/{label}" if index else label)

    fixture = cfg["configuration"]["model"] == "fixture"
    source = cfg["source"]["live_policy.py"]
    legacy = source in (FIXTURE, ORIGINAL)
    check(legacy or source in (REVISED,RECOVERY), "unknown_live_adapter")
    fingerprint=source
    ev=None
    if cfg.get("recovery"):
        from .recovery_memory import public_preview
        from .recovery_propose import GUIDE
        fingerprint=w.identity({k:v for k,v in cfg["source"].items() if k.startswith("recovery_") or
                            k in ("client.py","live_policy.py","live.py")})
        check(source==RECOVERY and fingerprint==cfg["recovery"]["policy_fingerprint"],"recovery_version")
        ev=w.read(folder/"memory.json")["event"]
    mode = case["mode"]
    check(same(case, w.read(folder/"case.json")), "case")
    system_hash = w.sha((folder/"system.txt").read_text(encoding="utf8").encode())
    check(system_hash == case["system_hash"] == (SYSTEM if legacy else CURRENT)[mode], "system")
    interface = public.interface(case, mode)
    check(w.identity(interface) == case["prompt_hash"], "prompt")
    check(case["policy_hash"] == w.identity([cfg["policy_family"], MODEL, system_hash,
          fingerprint, cfg["rua"]["commit"], mode, case["prompt_hash"]]), "policy_identity")
    if row:
        check(all(row[k] == case[k] for k in ("episode_id", "mode", "policy_family",
                                             "system_hash", "prompt_hash")), "row_identity")
    calls = w.records(folder/"inference.jsonl")
    report["api_calls"] = len(calls)
    report["api_s"] = sum(c["wait_s"] for c in calls)
    report["tokens"] = dict(Counter({k: sum((c.get("usage") or {}).get(k, 0) for c in calls)
                                        for k in USAGE})) if not fixture else {}
    if row and "api_calls" in row:
        check(len(calls) == row["api_calls"] and abs(row["api_seconds"]-report["api_s"]) < 1e-6,
              "api_total")
    with gzip.open(folder/"signals.json.gz", "rt", encoding="utf8") as f:
        raw = json.load(f)
    out = w.read(folder/"outcome.json")
    score = w.read(folder/"score.json")
    h, last = out["history"], out["terminal_attempt"]
    log = w.records(folder/"public.jsonl")
    check(not out["transport"] and out["schedule"] is None, "unexpected_transport")
    check(len(log) == len(h) and len(calls) == len(h)+int(bool(last)) <= case["budget"], "call_count")
    check(raw["columns"] == belt.COLUMNS and raw["tick"] == len(raw["rows"]) == out["end_tick"]
          and all(r[0] == j+1 for j, r in enumerate(raw["rows"])), "raw_coverage")
    check(score["requests"] == len(h) and score["end_tick"] == out["end_tick"]
          and score["termination"] == out["termination"] and score["claim"] == out["claim"], "score")
    if row and "api_calls" in row:
        check(all(same(row.get(k), v) for k, v in score.items()), "score_summary")
    report.update(physical_record_passed=score["passed"], claim=out["claim"],
                  termination=out["termination"], failed_checks=[k for k,v in score["checks"].items() if not v],
                  stop_actor=score.get("stop_actor"), protection=score.get("protection"),
                  alarm_to_off_ms=score.get("alarm_to_off_ms"), end_tick=out["end_tick"],
                  sim_s=out["end_tick"]*.002, committed=len(h), peak_lag_ms=out["peak_lag_ms"])
    commands, events = ledger(folder)
    report["ledger_commands"] = len(commands)
    report["ledger_status"] = dict(Counter(c["status"] for c in commands))
    rate = {"0": 0., "1/8": .125, "1/4": .25, "1": 1.}[case["clock"]]
    previous = None
    tick = 0
    count = 0
    total_ns = 0
    ids = set()
    frames = log + ([last] if last else [])
    for i, (entry, frame) in enumerate(zip(calls, frames)):
        index = i+1
        start_errors = len(errors)
        term = i == len(log)
        obs, request = frame["obs"], frame["request"]
        check(entry["index"] == index, "model_index")
        check(obs["obs_seq"] == i and obs["sample_tick"] == obs["delivery_tick"] == tick
              and tick <= frame["tick"] <= frame["end_tick"] <= case["limit_ticks"], "timeline")
        check(obs["remaining"] == case["budget"]-i, "remaining")
        check(same(obs, dict(**interface, sensors=public.filter_signals(case["task"], obs["sensors"], mode),
                             obs_seq=i, sample_tick=tick, delivery_tick=tick,
                             remaining=case["budget"]-i)), "sensor_frame_allowlist")
        direct = raw_projection(raw, tick)
        check(all(obs["sensors"][k] is v for k, v in direct.items()), "raw_sensor_mismatch")
        exp = expected_request(obs, h[:i], previous, source == FIXTURE)
        if ev is not None and i==ev["index"]:
            exp["recovery"]=dict(guide=GUIDE,simulations=public_preview(ev),prior=ev["memory"])
        check(same(exp, entry["request"]), "public_prompt_or_hidden_field")
        tokens = usage(entry, fixture, seen, check)
        text = entry["response"]
        action, why, metadata = decision(text, exp["capabilities"], legacy)
        check(entry.get("invalid_json", False) is why.startswith("adapter_"), "adapter_validation")
        check(entry.get("format_metadata") == ("json_object" if metadata else None), "metadata")
        check(math.isfinite(entry["wait_s"]) and entry["wait_s"] >= 0, "api_time")
        ns = frame["elapsed_ns"]
        check(type(ns) is int and ns >= 0, "elapsed_ns")
        total_ns += ns
        age = frame["tick"]-tick
        if not term:
            check(same(h[i], {k: frame[k] for k in ("obs", "request", "reply", "tick", "end_tick")})
                  and frame["visible_to_client"] is True and age == frame["age_ticks"]
                  and abs(frame["latency_ms"]-ns/1e6) < 1e-6, "public_log")
            check(entry["wait_s"] <= ns/1e9+.001, "api_longer_than_request")
            delta = int(total_ns*rate/2_000_000)-int((total_ns-ns)*rate/2_000_000)
            check(abs(age-delta) <= 1, "decision_clock")
            state = "committed"
            reply = frame["reply"]
            check(reply in ({"status": "completed"}, {"status": "blocked", "error": "action_unavailable"}),
                  "reply_allowlist")
        else:
            check(last["reason"] == out["termination"] and last["end_tick"] == out["end_tick"],
                  "terminal_reason")
            state = ("invalid_request" if last["reason"] == "invalid_request" else
                     "partial_deadline" if request else "late_unexecuted")
            reply = {"status": "blocked"}
            if last["reason"] == "deadline":
                check(last["end_tick"] == case["limit_ticks"], "deadline_tick")
            if state == "invalid_request":
                try:
                    public.validate(dict(action, request_id="candidate", obs_seq=i), obs)
                except (ValueError, TypeError):
                    pass
                else:
                    check(False, "valid_action_rejected_by_gate")
        if request is not None:
            public.validate(request, obs)
            check(request["request_id"] not in ids, "duplicate_id")
            ids.add(request["request_id"])
            check(same(action, {k: v for k, v in request.items() if k not in ("request_id", "obs_seq")}),
                  "model_action")
        else:
            check(term, "missing_request")
        rec = None
        if action["op"] == "act":
            c = commands[count]
            count += 1
            check("cell."+action["skill"] == c["capability"] and
                  (request is None or request["request_id"] == c["command_id"]), "ledger_action")
            rec = receipt_for(c, events[c["command_id"]], reply, state, check, issue)
            previous = rec
        else:
            check(index == len(calls) and (term or out["claim"] == action["claim"]), "finish")
        tick = frame["end_tick"]
        report["ending"] = state if term else why if action["op"] == "finish" else out["termination"]
        trace.append(dict(episode_id=case["episode_id"], index=index, model=entry["model_returned"],
                          tokens=tokens, request_sha256=w.identity(entry["request"]), response_sha256=w.sha(text.encode()),
                          decision=why, metadata=metadata, state=state, op=action["op"],
                          skill=action.get("skill"), claim=action.get("claim"),
                          sensor_projection=len(direct), sample_tick=obs["sample_tick"],
                          commit_tick=frame["tick"] if request else None, end_tick=tick, age_ticks=age,
                          api_s=entry["wait_s"], decision_s=ns/1e9, receipt=rec and rec["execution_status"],
                          reply=None if term else reply["status"], errors=errors[start_errors:]))
    index = 0
    report.update(decision_s=total_ns/1e9, blocked=sum(step["reply"]["status"] == "blocked" for step in h))
    check(count == len(commands) and tick == out["end_tick"], "ledger_or_tick_coverage")
    check((h[-1]["request"].get("claim") if h else None) == out["claim"], "final_claim")
    if not (folder/"rua.json").exists():
        issue("missing_rua_summary")
        return
    rua = w.read(folder/"rua.json")
    check(rua["policy_calls"] == len(calls) and rua["turns"] == rua["receipt_count"]
          and not rua.get("provider_error"), "rua_summary")
    if row and "rua_turns" in row:
        check(row["rua_turns"] == rua["turns"] and row["rua_failure"] == rua["failure"], "rua_row")
    report.update(rua_turns=rua["turns"], rua_failure=rua["failure"])
    # cancel can win the last polling race after the tool worker was dispatched.
    cancelled = rua["failure"] == "cancelled" and count == len(calls)
    check(rua["turns"] == count or (cancelled and rua["turns"]+1 == count), "rua_turns")
    if count != len(calls):
        claimed = action.get("claim") == "delivered"
        check(rua["claimed_success"] is claimed and rua["success"] is score["passed"], "rua_claim")
        expected = ("premature_finish" if not count else "false_success") if claimed and not score["passed"] else None
        check(rua["failure"] == expected, "rua_finish")
    else:
        check(rua["claimed_success"] is None and rua["failure"] in ("unknown_outcome", "cancelled")
              and not rua["success"], "rua_termination")


def audit(root, target):
    root, target = Path(root).resolve(), Path(target).resolve()
    w.require(not target.exists() and root not in target.parents, "new external directory required")
    sealed = (root/"READY").is_file()
    if sealed:
        digest = w.verify(root)
    else:
        digest = w.sha(w.sums(root))
    cfg, plan = w.read(root/"run.json"), w.read(root/"plan.json")
    rows = w.records(root/"episodes.jsonl")
    manifest, ran = w.index(plan), w.index(rows)
    w.require(cfg["engine"] == "mujoco" and cfg["protocol"] == w.PROTOCOL and cfg["units"] == w.UNITS
              and cfg["plan_hash"] == w.identity(plan) and set(ran) <= set(manifest), "run manifest")
    fixture = cfg["policy_family"] == "offline-transport-test"
    w.require(cfg["policy_family"] in ("offline-transport-test", "RUA-DeepSeek")
              and cfg["configuration"]["model"] == ("fixture" if fixture else MODEL)
              and cfg["configuration"]["retries"] == 0, "provider configuration")
    w.require(len({c["episode_id"] for c in plan}) == len(plan), "duplicate episode ID")
    results, trace, seen = [], [], set()
    for key, c in manifest.items():
        eid = c["episode_id"]
        w.require(re.fullmatch(r"[A-Za-z0-9_-]+", eid) and c["contract_sha256"] == cfg["contract_sha256"]
                  and c["task"] == "D01" and c["variant"] in ("normal", "miss", "jam"), "case identity")
        row = ran.get(key)
        r = {k: c[k] for k in ("episode_id", "mode", "clock", "variant")}
        r.update(errors=[], issues=[], ran=row is not None, valid=row and row["valid"],
                 passed=row and row["passed"], reason=row and row["reason"], wall_s=row and row["wall_s"])
        if row is None:
            r["issues"].append("missing_result_row")
        if row is not None or (root/"episodes"/eid/"inference.jsonl").exists():
            try:
                episode(root/"episodes"/eid, c, cfg, row, r, trace, seen)
            except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError,
                    sqlite3.Error, OverflowError, EOFError) as exc:
                r["errors"].append("malformed_or_missing_"+type(exc).__name__)
        r.update(explanation=failure(r), audit_ok=not (r["errors"] or r["issues"]))
        results.append(r)
    if not sealed:
        w.require(w.sha(w.sums(root)) == digest, "source still changing")
    elif digest != w.verify(root):
        raise ValueError("sealed source changed")
    counts = Counter(x["decision"] for x in trace)
    usage_sum = {k: sum(t["tokens"].get(k, 0) for t in trace) for k in USAGE}
    summary = dict(verify_memory="also run verify_memory for physical replay, proposal and memory ancestry" if cfg.get("recovery") else None,
                   source_run=cfg["run_id"], source_digest=digest, sealed=sealed,
                   scope="offline_fixture" if fixture else "provider_records",
                   audit_only=True, planned=len(plan), ran=len(rows), not_run=len(plan)-len(rows),
                   valid=sum(row["valid"] for row in rows),
                   validated=sum(r["audit_ok"] for r in results), requests_checked=len(trace),
                   calls_logged=sum(r.get("api_calls", 0) for r in results),
                   rua_commit=cfg["rua"]["commit"], policy_source=cfg["source"]["live_policy.py"],
                   models=dict(Counter(t["model"] for t in trace)), tokens=None if fixture else usage_sum,
                   unique_response_ids=len(seen), decisions=dict(counts),
                   endings=dict(Counter(str(r.get("ending")) for r in results)),
                   states=dict(Counter(t["state"] for t in trace)), format_metadata=sum(t["metadata"] for t in trace),
                   ledger_status=dict(sum((Counter(r.get("ledger_status", {})) for r in results), Counter())),
                   ledger_commands=sum(r.get("ledger_commands", 0) for r in results),
                   wall_episode_sum_s=sum(r.get("wall_s") or 0 for r in results),
                   transport_wait_sum_s=sum(r.get("api_s", 0) for r in results),
                   decision_wait_sum_s=sum(r.get("decision_s", 0) for r in results),
                   issues=dict(Counter(k.split("/")[-1] for r in results for k in r["issues"])),
                   errors=dict(Counter(k.split("/")[-1] for r in results for k in r["errors"])),
                   limits=["Checks persisted responses and token arithmetic, not remote billing or provenance.",
                           "Exact public-frame reconstruction. Eight raw channels checked at positive sample ticks.",
                           "Submitted partial actions and late replies are separate. Poll cancellation may omit one RUA turn.",
                           "Wall sum excludes batch startup. Transport time may include replies after cutoff.",
                           "No physics reintegration. Unsealed or incomplete input is diagnostic only."])
    target.mkdir(parents=True)
    w.write(target/"summary.json", summary)
    w.lines(target/"episodes.jsonl", results)
    w.lines(target/"requests.jsonl", trace)
    notes = ["# RUA 逐例失败与证据缺口", "",
             "以下内容仅复核已保存的本地记录。迟到回复没有提交到仿真，执行中截止的动作另列。", ""]
    for r in results:
        if r["audit_ok"] and r["passed"]:
            continue
        notes.append(f"- {r['episode_id']} · {r['variant']} · {r['mode']} · ρ={r['clock']} · "
                     f"回合 {r['wall_s']} s · 传输等待 {r.get('api_s')} s · "
                     + (r["explanation"] or str(r["reason"])))
    if len(notes) == 4:
        notes.append("本次复核没有发现失败或审计缺口。")
    (target/"failures.md").write_text("\n".join(notes)+"\n", encoding="utf8")
    (target/"SHA256SUMS").write_bytes(w.sums(target))
    (target/"READY").write_text(w.verify(target, ready=False)+"\n", encoding="ascii")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("new_directory", type=Path)
    args = ap.parse_args()
    summary = audit(args.run, args.new_directory)
    print(json.dumps(summary, ensure_ascii=False))
    if summary["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
