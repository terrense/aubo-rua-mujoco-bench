"""Offline D01 anti-cheating checks. Fixtures never request inference."""
import unittest
from copy import deepcopy

from benchmark.pairing.client import Gate
from benchmark.pairing.shared import public
from benchmark.pairing.runner import grade as old_grade
from benchmark.pairing.sensor_grade import grade, authority
from benchmark.pairing.sensor_plant import Plant


class Decisions:
    """Fixed physical audit fixture. Its only input is the public station frame."""
    def __init__(self):
        self.checked = False

    def send(self, frame):
        obs = frame["obs"]
        s, n = obs["sensors"], obs["obs_seq"]

        def act(skill, **args):
            return dict(op="act", skill=skill, args=args)

        if n < 3:
            return act(("dispatch", "pick", "load")[n])
        if n == 3 and "arm_monitor" in obs["tools"]:
            return act("arm_monitor", on_arrival=True, on_stall=True)
        if s["motor_busy"]:
            return act("wait", ticks=150)
        if s["drive_relay"]:
            if not s["monitor_lamp"] and (s["stall_lamp"] or s["photoeye"] and s["travel_mm"] >= 500):
                return act("press_stop")
            return act("wait", ticks=125)
        if not s["photoeye"] and not s["stall_lamp"]:
            return act("press_start")
        if not self.checked:
            self.checked = True
            return act("inspect")
        if s["stall_lamp"]:
            if not s["lock_lamp"]:
                return act("isolate")
            if min(s["left_z_mm"], s["right_z_mm"]) <= 1100:
                return act("withdraw")
            return dict(op="finish", claim="isolated")
        return dict(op="finish", claim="delivered")


def play(mode, variant):
    case = dict(task="D01", layout=0, seed=1000, variant=variant, jam_m=.11, mode=mode,
                control="manual" if mode == "rule" else mode, clock="0", budget=48, limit_ticks=30000)
    p = Plant(case)
    gate = Gate(p, case["budget"])
    client = Decisions()
    h = []
    for i in range(case["budget"]):
        obs = dict(**public.interface(case, mode), sample_tick=p.tick, delivery_tick=p.tick,
                   obs_seq=i, remaining=gate.left, sensors=p.observe())
        req = dict(client.send(dict(obs=obs)), obs_seq=i, request_id=str(i))
        tick = p.tick
        reply = gate.submit(req, obs)
        h.append(dict(obs=obs, request=req, tick=tick, end_tick=p.tick, reply=reply))
        if req["op"] == "finish":
            break
    out = dict(history=h, claim=req.get("claim"), peak_lag_ms=0, end_tick=p.tick, termination=None)
    return case, p.evidence(), out


class SensorGradeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.miss = play("rule", "miss")
        cls.jam = play("delegated", "jam")
        cls.normal = play("default", "normal")

    def test_physical_gates_preserved(self):
        for sample in (self.miss, self.jam, self.normal):
            with self.subTest(case=sample[0]["variant"]):
                judge = grade(*sample)
                self.assertTrue(judge["passed"], judge)
                self.assertTrue(judge["valid"])
                for k, v in old_grade(*sample)["checks"].items():
                    self.assertEqual(judge["checks"][k], v)
        self.assertTrue(authority(*self.miss)["retry_after_feedback"])
        self.assertTrue(authority(*self.miss)["retry_effective"])

    def test_pre_step_monitor_cannot_act_on_private_alarm(self):
        result = authority(*self.jam)
        self.assertTrue(result["valid"], result)
        t = result["triggers"][0]["tick"]
        self.assertEqual(t, next(k for k, s in self.jam[1]["sensors"] if s["stall_lamp"]))
        self.assertGreater(t, result["alarm_tick"])
        self.assertFalse(result["stop_after_alarm"])  # delegated, not a manual selection
        self.assertEqual(result["stop_actor"], "delegated")
        self.assertEqual(authority(*self.normal)["stop_actor"], "default")

    def test_forged_public_field_or_prompt(self):
        case, raw, out = self.miss
        for field in ("secret", "bool_as_int", "clock", "tool", "goal", "reply"):
            with self.subTest(field=field):
                forged = deepcopy(out)
                step = forged["history"][1]
                obs = step["obs"]
                if field == "secret":
                    obs["sensors"]["ground_truth"] = 1
                elif field == "bool_as_int":
                    obs["sensors"]["travel_mm"] = False
                elif field == "clock":
                    obs["sample_tick"] -= 1
                elif field == "tool":
                    obs["tools"].append("arm_monitor")
                elif field == "goal":
                    obs["goal"] += " miss"
                else:
                    step["reply"]["truth"] = "private"
                self.assertFalse(authority(case, raw, forged)["valid"])
        self.assertFalse(grade(case, raw, forged)["passed"])

    def test_forged_clock_or_bus(self):
        case, raw, out = self.jam
        for change in ("repeat", "drop", "drive", "alarm", "encoder", "early", "lamp", "motor", "wrist"):
            with self.subTest(change=change):
                x = dict(raw, sensors=deepcopy(raw["sensors"]), events=deepcopy(raw["events"]))
                frames = x["sensors"]
                idx = next(i for i, (_, v) in enumerate(frames) if v["stall_lamp"])
                if change == "repeat":
                    frames[idx][0] = frames[idx-1][0]
                elif change == "drop":
                    del frames[idx]
                elif change == "drive":
                    frames[idx][1]["drive_relay"] = False
                elif change == "alarm":
                    frames[idx-1][1]["stall_lamp"] = True
                elif change == "lamp":
                    frames[idx][1]["monitor_lamp"] = False
                elif change == "motor":
                    frames[idx][1]["motor_busy"] = True
                elif change == "wrist":
                    frames[idx][1]["left_x_mm"] += 1
                elif change == "encoder":
                    frames[idx][1]["travel_mm"] += 1
                else:
                    next(e for e in x["events"] if e["kind"] == "trigger")["tick"] -= 1
                self.assertFalse(authority(case, x, out)["valid"])

    def test_fake_credit_and_unauthorized_trigger(self):
        case, raw, out = self.jam
        forged = deepcopy(out)
        arm = next(h for h in forged["history"] if h["request"].get("skill") == "arm_monitor")
        arm["request"]["args"]["on_stall"] = False
        self.assertFalse(authority(case, raw, forged)["valid"])
        x = dict(raw, events=deepcopy(raw["events"]))
        next(e for e in x["events"] if e["kind"] == "trigger")["actor"] = "agent"
        self.assertFalse(authority(case, x, out)["valid"])
        x = dict(raw, attempts=[])
        self.assertFalse(authority(case, x, out)["valid"])


if __name__ == "__main__":
    unittest.main()
