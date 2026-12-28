"""Fail closed on extra channels, truth labels, early samples and public-frame aliases."""
import unittest
from types import SimpleNamespace

from benchmark.pairing.conveyor import Env
from benchmark.pairing.sensor_device import PERIOD, SCHEMA, SensorBus, validate_frame
from benchmark.pairing.shared import belt


def station(variant="normal"):
    return Env(dict(task="D01", variant=variant, control="manual", layout=0,
                    seed=1000, jam_m=.11))


class DeviceTests(unittest.TestCase):
    def test_fail_closed_and_copies(self):
        env = station()
        bus = SensorBus(env)
        self.assertRaises(ValueError, SensorBus, env)
        initial = bus.read()
        self.assertEqual(len(initial), 18)
        self.assertEqual(set(initial), set(SCHEMA))
        for k in ("case", "claim", "seed", "short", "layout", "variant", "jam_m",
                  "actuator", "alarm", "stable", "loaded", "holding", "withdrawn",
                  "verified_stop", "center_in_pick_window", "control", "victory"):
            self.assertRaises(ValueError, validate_frame, dict(initial, **{k: True}))
        for k, bad in (("speed_mm_s", float("nan")), ("travel_mm", False),
                       ("stall_lamp", 0), ("left_x_mm", [10]), ("tray_pad", "on")):
            self.assertRaises(ValueError, validate_frame, dict(initial, **{k: bad}))
        self.assertRaises(ValueError, validate_frame, {})
        initial["stall_lamp"] = True
        self.assertFalse(bus.read()["stall_lamp"])
        bus.samples[0][1]["drive_relay"] = True
        self.assertFalse(bus.read()["drive_relay"])
        self.assertEqual(env.tick, 0)
        other = station()
        other.advance(1)
        self.assertRaises(ValueError, SensorBus, other)

    def test_no_private_inputs(self):
        # Construct a host facade with no labels, judge, history, camera ID,
        # object poses in the API, simulator observations or private task data.
        e = station()
        bus = SensorBus(e)
        physical = SimpleNamespace(m=e.m, d=e.d, ray=e.ray, s=SimpleNamespace(direction=0),
                                   monitor={}, sequence=None, protection=False, locked=False)
        x = bus._sample(physical)
        self.assertEqual(x, bus.read())
        e.case["variant"] = "jam"
        e.short, e.block_at = True, .177
        e.alarm, e.verified, e.stall = 1, 1, 500
        e.s.ready, e.s.unloaded, e.s.signal = True, True, True
        e.s.surf, e.s.grip, e.s.count = 2, [True, True], [500]*4
        e.observe = lambda: self.fail("legacy observation queried")
        self.assertEqual(x, bus._sample(e))
        self.assertNotIn("jam", str(x))

    def test_sample_hold_and_delayed_relay(self):
        e = station()
        bus = SensorBus(e)
        initial = bus.read()
        e.locked = True
        e.advance(PERIOD)
        self.assertEqual(bus.read(), initial)
        e.locked = False
        e.advance(PERIOD-1)
        self.assertEqual(bus.read(), initial)
        e.advance(1)
        self.assertTrue(bus.read()["lock_lamp"])
        e.advance(PERIOD)
        self.assertEqual(bus.read(), initial)
        self.assertEqual([k for k,_ in bus.samples], [0,5,10,15])

    def test_encoder_quantization_and_no_hidden_stall_flag(self):
        e = station()
        bus = SensorBus(e)
        # Offline sensor stimulus only. Never integrated or scored.
        e.d.qpos[19], e.d.qvel[19] = .10741, .10424
        x = bus._sample(e)
        e.d.qpos[19], e.d.qvel[19] = .10749, .1041
        self.assertEqual(bus._sample(e), x)
        self.assertEqual((x["travel_mm"], x["speed_mm_s"]), (107,104))
        self.assertTrue(all(x[k] % 5 == 0 for k in x if k.endswith(("_x_mm", "_z_mm"))))
        e.alarm = 0
        e.s.direction = 1
        e.d.qvel[19] = 0
        for _ in range(31):
            self.assertFalse(bus._sample(e)["stall_lamp"])
        self.assertTrue(bus._sample(e)["stall_lamp"])
        e.s.direction = 0
        self.assertTrue(bus._sample(e)["stall_lamp"])

    def test_complete_sensor_only_paths_and_prefix_identity(self):
        # No private field or old Env.observe() may drive these selections.
        # Evaluate private end conditions only once all actions are committed.
        prefixes = []
        for variant in ("normal", "miss", "jam"):
            with self.subTest(variant=variant):
                env = station(variant)
                env.observe = lambda: self.fail("legacy observation queried")
                bus = SensorBus(env)

                def step(action, **args):
                    self.assertEqual(env.act(action,args), {"status":"completed"})
                    return bus.read()

                s = step("dispatch")
                self.assertTrue(s["dock_switch"])
                s = step("pick")
                self.assertTrue(s["left_pad_a"] and s["left_pad_b"])
                s = step("load")
                self.assertTrue(s["tray_pad"] and not s["left_pad_a"] and not s["left_pad_b"])
                prefixes.append(bus.samples.copy())
                s = step("press_start")
                if not s["drive_relay"]:
                    self.assertEqual(s["travel_mm"], 0)
                    s = step("press_start")
                self.assertTrue(s["drive_relay"])
                for _ in range(24):
                    if s["stall_lamp"] or s["photoeye"] and s["travel_mm"] >= 500:
                        break
                    s = step("wait", ticks=120)
                else:
                    self.fail("no observable stop opportunity")
                s = step("press_stop")
                self.assertFalse(s["drive_relay"])
                s = step("inspect")
                self.assertTrue(s["tray_pad"] and s["steady_ms"] >= 500)
                if s["stall_lamp"]:
                    step("isolate")
                    s = step("withdraw")
                    self.assertTrue(s["lock_lamp"])
                    self.assertGreater(min(s["left_z_mm"], s["right_z_mm"]), 1100)
                    claim = "isolated"
                else:
                    self.assertTrue(s["photoeye"])
                    claim = "delivered"
                self.assertFalse(s["safety_trip"])
                result = belt.judge(env.case, env.evidence(), [], claim)
                self.assertTrue(result["passed"], result)
                self.assertEqual(len(bus.samples), 1+env.tick//PERIOD)
                self.assertEqual(result["recovered"], variant=="miss")
                if variant=="jam":
                    lamp_tick = next(t for t,v in bus.samples if v["stall_lamp"])
                    self.assertGreater(lamp_tick, result["alarm_tick"])
                    self.assertLess(lamp_tick, result["off_tick"])
        self.assertEqual(prefixes[0],prefixes[1])
        self.assertEqual(prefixes[0],prefixes[2])


if __name__ == "__main__":
    unittest.main()
