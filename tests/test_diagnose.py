"""Small, purely offline diagnostics. Fixtures are not recorded benchmarks."""
import hashlib
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from paired_isaac.diagnose import (analyze_group, branch, canonical, diagnose,
                                   first, recovery, trace, weight_pair)


def sample(action, seq, previous=None, tick=10, sensors=None):
    rid = f"{seq:024x}"
    request = dict(op="act", skill=action, args={}, request_id=rid, obs_seq=seq)
    obs = dict(obs_seq=seq, sampled_tick=tick, delivered_tick=tick, tick=tick,
               receipt=previous, sensors=sensors or {}, remaining_ticks=500-tick)
    message = dict(request=request, obs=obs, request_ns=42, returned_ns=43, submit_ns=44,
                   submit_tick=tick, wait_ticks=0, age_ticks=0)
    receipt = dict(action=action, start_tick=tick, end_tick=tick+10, request_id=rid,
                   status="completed", error=None)
    events = [dict(kind="request", value=request), dict(kind="receipt", value=receipt)]
    return message, receipt, events


def scale(variant, mode="feedback"):
    sensors = dict(appearance="box")
    if mode not in ("category", "masked"):
        sensors["scale_g"] = None
    a, x, e = sample("weigh", 0, sensors=sensors)
    result = dict(sensors)
    if "scale_g" in result:
        result["scale_g"] = 45 if variant == "m045" else 75
    choice = "pick" if mode == "feedback" and variant == "m045" else "retain"
    b, y, f = sample(choice, 1, x, 20, result)
    data = trace([a,b],[x,y],e+f)
    data.update(row=dict(episode_id=mode+variant, policy=mode, task="C04", variant=variant,
                         reasons=[], status="valid", passed=choice == "pick" or variant == "m075",
                         metrics=dict(claim="reloaded" if choice == "pick" else "retained")),
                source="fake", offset_m=[0,0,0])
    return data


class PublicPairs(unittest.TestCase):
    def test_weights_flip_only_when_used(self):
        groups = {p:{v:scale(v,p) for v in ("m045","m075")}
                  for p in ("open_loop","category","masked","feedback")}
        out = analyze_group(dict(purpose="weights", task="C04"), groups)
        self.assertTrue(out["policies"]["feedback"]["correct_choice_flip"])
        self.assertTrue(out["policies"]["feedback"]["prefix"]["no_early_cue"])
        for p, pairs in out["vs_feedback"].items():
            self.assertFalse(out["policies"][p]["correct_choice_flip"])
            self.assertTrue(pairs["m045"]["no_early_cue"])
            self.assertTrue(pairs["m045"]["changes_choice"])
            self.assertEqual(pairs["m045"]["passed"], [True,False])
            self.assertFalse(pairs["m075"]["changes_choice"])

    def test_receipt_time_is_public_even_on_reveal_frame(self):
        a,b = scale("m045"),scale("m075")
        b["frames"][1]["obs"]["receipt"]["end_tick"] += 1
        pair = weight_pair(a,b)
        self.assertFalse(pair["no_early_cue"])
        self.assertEqual(pair["first_prefix_difference"]["field"], "obs.receipt.end_tick")
        self.assertNotEqual(*pair["prefix_sha256"])

    def test_illegal_early_or_masked_scale(self):
        a,b = scale("m045"), scale("m075")
        for data in (a,b):
            data["frames"][0]["obs"]["sensors"]["scale_g"] = 45
        self.assertFalse(weight_pair(a,b)["no_early_cue"])
        a,b = scale("m045","masked"), scale("m075","masked")
        b["frames"][1]["obs"]["sensors"]["scale_g"] = 75
        self.assertFalse(weight_pair(a,b)["no_early_cue"])

    def test_missing_reveal_not_positive(self):
        a,b = scale("m045"),scale("m075")
        b["frames"].pop()
        self.assertIsNone(weight_pair(a,b)["no_early_cue"])
        self.assertEqual(first({"x":False},{"x":0})["field"],"x")

    def test_bad_receipt_binding_is_not_normalized_away(self):
        a, x, e = sample("weigh",0)
        b, y, f = sample("retain",1,dict(x, request_id="d"*24),20)
        self.assertIn("receipt binding at 1", trace([a,b],[x,y],e+f)["errors"])


class Recovery(unittest.TestCase):
    def test_takeover_is_not_an_agent_decision_and_uses_poststep_time(self):
        data = scale("m045","open_loop")
        data.update(trigger_m=.155)
        data["row"].update(task="D01", fault="jam",
                           metrics=dict(stall_observed_tick=220, stop_tick=1099))
        for frame in data["frames"]:
            frame["obs"]["sensors"].update(drive_enabled=False)
        data["events"] += [dict(kind="feed_limited",tick=45), dict(kind="takeover",tick=945),
                           dict(kind="drive_edge",tick=1100,value=dict(drive_enabled=False))]
        out = recovery(data)
        self.assertEqual(out["effect_actor"],"protection")
        self.assertEqual(out["observed_to_effect_ms"],1760)
        self.assertTrue(out["event_physics_edges_agree"])
        self.assertIsNone(out["decision"])
        other = scale("m075","open_loop")
        for frame in other["frames"]:
            frame["obs"]["sensors"].update(drive_enabled=False)
        other["frames"][1]["obs"]["delivered_tick"] += 1
        diff = branch(other,data)
        self.assertFalse(diff["before_trigger_equal"])
        self.assertEqual(diff["first_public_difference"]["field"],"obs.delivered_tick")

    def test_missing_trigger_is_unknown(self):
        data = scale("m045")
        data.update(trigger_m=.155)
        data["row"].update(task="D01", fault="short")
        for frame in data["frames"]:
            frame["obs"]["sensors"].update(drive_enabled=False)
        self.assertIsNone(branch(data,data)["before_trigger_equal"])


class ReadOnlyViews(unittest.TestCase):
    def test_two_views_join_and_bad_checksum_or_duplicate_rejected(self):
        files = {}
        for name,variant in zip(("a","b"),("m045","m075")):
            row = dict(purpose="weights", task="C04", variant=variant, fault="normal", layout=0, seed=1000,
                       replicate=0, episode_id=name, policy="masked", permissions=dict(scale=False),
                       clock=dict(dt_s=.002), budget={}, group_id="g", policy_hash="p", prompt_sha256="u",
                       implementation_sha256="i", controller_sha256="c", status="unrun", passed=None,
                       executed=False, reasons=["unrun"])
            root = Path(name)
            raw = canonical(row)+b"\n"
            files[root/"episodes.jsonl"] = raw
            files[root/"complete.json"] = canonical(dict(rows=hashlib.sha256(raw).hexdigest()))
            files[root/"metadata.json"] = canonical(dict(judge_sha256="s",contract_status="provisional"))
            for kind in ("episode","spec"):
                files[root/"evidence"/name/(kind+".json")] = canonical(row)
        with patch.object(Path,"read_bytes",lambda path:files[path]):
            result = diagnose(["a","b"])
            self.assertEqual(len(result["groups"]),1)
            self.assertFalse(result["groups"][0]["policies"]["masked"]["valid_complete"])
            json.dumps(result,allow_nan=False)
            with self.assertRaisesRegex(ValueError,"duplicate episode"):
                diagnose(["a","a"])
            files[Path("a")/"episodes.jsonl"] += b" "
            with self.assertRaisesRegex(ValueError,"checksum"):
                diagnose(["a"])


if __name__ == "__main__":
    unittest.main()
