"""Synthetic provenance checks only. No MuJoCo episode or frozen outcomes."""
import unittest

from benchmark.pairing.authority import verify_authority
from benchmark.pairing.shared.belt import ACTORS, COLUMNS, Row, TRACK


def fixture(mode="rule", jam=False, guard=False):
    control = mode if mode in ("delegated", "default") else "manual"
    local = control != "manual"
    case = dict(task="D01", mode=mode, control=control)
    cue = 153 if jam else 5
    off = cue + 1
    end = cue + 372 if local else off
    events, attempts, history, rows = [], [], [], []

    def note(t, kind, actor, value):
        events.append(dict(tick=t, kind=kind, actor=actor, value=value,
                           phase="pre" if kind == "trigger" else "post"))

    def motion(a, b, button, actor="agent"):
        attempts.append(dict(start=a, end=b, button=button, actor=actor))
        if actor == "agent":
            note(a, "press_attempt", actor, button)

    def commit(a, b, skill, **args):
        obs = dict(sample_tick=a, sensors=dict(
            drive_enabled=3 <= a < off, stall_alarm=jam and a >= cue,
            optical_latched=not jam and a >= cue, protection=guard and a >= off,
            motion_stopped=not 3 <= a < off or (jam and a >= 4),
            center_in_pick_window=not jam and a >= cue))
        history.append(dict(tick=a, end_tick=b, obs=obs, request=dict(
            op="act", skill=skill, args=args), reply={"status": "completed"}))

    if local:
        flags = dict(on_arrival=True, on_stall=True)
        if mode == "delegated":
            commit(0, 0, "arm_monitor", **flags)
        note(0, "arm", "agent" if mode == "delegated" else "default", flags)
    commit(0, 2, "press_start")
    motion(0, 2, 0)
    commit(2, 3, "press_start")
    motion(2, 3, 0)
    note(3, "drive_edge", "agent", 1)
    commit(3, cue, "wait", ticks=cue - 3)
    if jam:
        note(cue, "alarm", "sensor", True)
    actor = "protection" if guard else control if local else "agent"
    if local:
        note(cue, "trigger", actor, "alarm" if jam else "optical")
        motion(cue, cue + 371, 1, actor)
        commit(cue, end, "wait", ticks=end - cue)
    elif guard:
        note(off, "takeover", actor, dict(reason="overtravel"))
        commit(cue, end, "wait", ticks=1)
    else:
        motion(cue, end, 1)
        commit(cue, end, "press_stop")
    note(off, "drive_edge", actor, 0)
    for t in range(1, end + 1):
        source = "agent" if t <= 3 else actor if cue < t <= cue + 371 else "none"
        run = 3 <= t < off
        r = Row(*([0] * len(COLUMNS)))._replace(
            tick=t, drive=int(run), belt_v=.1 if run and not (jam and t >= 4) else 0,
            tray_x=.39 if guard and t >= off else .30 if not jam and t >= cue else -.1,
            surf=2, alarm=int(jam and t >= cue), protected=int(guard and t >= off),
            rim=int(not jam and t == cue), left_z=.9 if t == 1 else 1.10,
            actor=ACTORS.index(source), left_m=.004 if t == 3 else 0,
            right_m=.004 if t == off and not guard else 0,
            caps=1 if t == 3 else 2 if t == off and not guard else 0)
        rows.append(list(r))
    raw = dict(track=TRACK, columns=COLUMNS, rows=rows, tick=end, events=events,
               attempts=attempts, key0_z=.8)
    return case, raw, dict(history=history, end_tick=end)


class AuthorityTests(unittest.TestCase):
    def audit(self, sample):
        result = verify_authority(*sample)
        self.assertTrue(result["valid"], result)
        return result

    def test_feedback_and_open_schedule_differ_despite_same_physics(self):
        for mode in ("open", "rule", "delegated", "default"):
            with self.subTest(mode=mode):
                r = self.audit(fixture(mode))
                self.assertEqual(r["miss_tick"], 2)
                self.assertTrue(r["retry_effective"])
                self.assertEqual(r["retry_after_feedback"], mode != "open")
                self.assertEqual(r["stop_after_optical"], mode == "rule")
                self.assertEqual(r["stop_decision"], {
                    "open": "first_frame", "rule": "agent"}.get(mode, mode))

    def test_guard_no_autonomous_stop_credit(self):
        r = self.audit(fixture(guard=True))
        self.assertTrue(r["protection"])
        self.assertEqual(r["stop_actor"], "protection")
        self.assertFalse(r["stop_after_optical"])

    def test_stall_and_local_controller(self):
        for mode in ("rule", "delegated", "default"):
            r = self.audit(fixture(mode, jam=True))
            self.assertEqual(r["alarm_seen_tick"], 153)
            self.assertEqual(r["stop_after_alarm"], mode == "rule")

    def test_wrong_actor_or_command(self):
        for attack in ("agent", "button", "sensor", "stroke", "attempt", "edge", "drive"):
            case, raw, out = fixture()
            if attack == "agent":
                raw["rows"][-1][COLUMNS.index("actor")] = 2
            elif attack == "button":
                out["history"][-1]["request"]["skill"] = "wait"
            elif attack == "sensor":
                out["history"][1]["obs"]["sensors"]["drive_enabled"] = True
            elif attack == "stroke":
                raw["rows"][-1][COLUMNS.index("right_m")] = .00399
            elif attack == "attempt":
                raw["attempts"][-1]["start"] -= 1
            elif attack == "edge":
                raw["events"][-1]["actor"] = "default"
            else:
                raw["rows"][-1][COLUMNS.index("drive")] = 1
            self.assertFalse(verify_authority(case, raw, out)["valid"], attack)

    def test_permissions_and_armed_trigger(self):
        for attack in ("receipt", "args", "wrong_control", "disabled", "cue", "time"):
            case, raw, out = fixture("delegated")
            h = out["history"][0]
            trigger = next(e for e in raw["events"] if e["kind"] == "trigger")
            if attack == "receipt":
                h["reply"]["status"] = "blocked"
            elif attack == "args":
                h["request"]["args"]["on_arrival"] = False
            elif attack == "wrong_control":
                case["control"] = "default"
            elif attack == "disabled":
                h["request"]["args"]["on_arrival"] = raw["events"][0]["value"]["on_arrival"] = False
            elif attack == "cue":
                trigger["value"] = "alarm"
            else:
                trigger["tick"] -= 1
            self.assertFalse(verify_authority(case, raw, out)["valid"], attack)

    def test_partial_command_at_deadline(self):
        case, raw, out = fixture()
        out["terminal_attempt"] = out["history"].pop()
        out["terminal_attempt"].pop("reply")
        self.assertEqual(self.audit((case, raw, out))["stop_actor"], "agent")
        out["terminal_attempt"]["request"] = None
        self.assertFalse(verify_authority(case, raw, out)["valid"])

    def test_non_belt(self):
        self.assertFalse(verify_authority(dict(task="C04"), {}, {})["applicable"])


if __name__ == "__main__":
    unittest.main()
