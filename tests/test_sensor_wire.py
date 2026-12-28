"""Pure offline contract checks for the sensor-only wire and provider gateway.

The test jail is a transcript in memory. No WSL, host simulation, or remote model
is started. Kernel isolation is exercised separately by the live jail probe.
"""
import ast
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from benchmark.pairing import sensor_broker as broker
from benchmark.pairing import sensor_jail as jail
from benchmark.pairing import sensor_wire as wire
from benchmark.pairing import sensor_world as world
from benchmark.pairing.sensor_device import SCHEMA
from benchmark.pairing.shared import public


MODEL_KIND = "hosted"
ACT = {"op": "act", "skill": "press_start", "args": {}}
RAW = '{"capability":"cell.press_start","arguments":{},"reason":"public"}'
PROPOSAL = '{"options":[{"skill":"inspect"},{"skill":"wait","args":{"ticks":25}},{"skill":"cell.press_start"}]}'
INCOMPLETE = {"op": "finish", "claim": "incomplete"}


def frame(mode="rule", seq=0, variant="normal"):
    s = {k: False if t == "bool" else 0 for k, t in SCHEMA.items()}
    s.update(dock_switch=True, tray_pad=True, steady_ms=1200)
    return dict(**public.interface({"task": "D01", "variant": variant}, mode),
                sensors=s, obs_seq=seq, sample_tick=500 * seq,
                delivery_tick=500 * seq, remaining=48 - seq)


def plain(o, h=()):
    return dict(op="decision", view=wire.projected(o, h))


class WireTests(unittest.TestCase):
    def test_transport_rejects_ambiguous_json(self):
        self.assertEqual(jail.strict_json(b'{"seq":1}\n'), {"seq": 1})
        for line in (b'', b'{}', b'{} trailing\n', b'{}{}\n', b'{"a":1,"a":2}\n',
                     b'{"args":{"x":1,"x":2}}\n', b'{"x":NaN}\n', b'{"x":Infinity}\n',
                     b'{"x":-Infinity}\n', b'{"x":1e999}\n', b'{"x":-1e999}\n',
                     b'{"x":"' + b'x' * 65536 + b'"}\n'):
            with self.subTest(prefix=line[:32]), self.assertRaises(ValueError):
                jail.strict_json(line)
        for x in (float("inf"), float("-inf"), float("nan")):
            with self.assertRaises(ValueError):
                wire.canonical({"sensor": x})

    def test_model_output_is_not_a_tool_execution_channel(self):
        tools = frame()["tools"]
        self.assertEqual(wire.interpret(RAW, tools), ACT)
        for name in ("delivered", "isolated", "incomplete"):
            msg = dict(finish=True, claimed_success=name == "delivered", reason=name)
            self.assertEqual(wire.interpret(wire.canonical(msg), tools), {"op": "finish", "claim": name})
        for raw in ('{"capability":"cell.foo"}', '{"capability":"cell.arm_monitor"}',
                    '{"capability":"cell.pick","score":1}', '{"capability":"cell.pick","seed":7}',
                    '{"finish":true,"claimed_success":true,"reason":"isolated"}',
                    '{"finish":true,"claimed_success":true,"reason":"delivered","score":100}',
                    '{"capability":"cell.inspect","capability":"cell.pick"}',
                    '{"capability":"cell.wait","arguments":{"ticks":0,"ticks":10}}',
                    '{"capability":"cell.inspect","reason":NaN}',
                    '{"capability":"cell.inspect","reason":1e999}',
                    '{"capability":"cell.press_start","arguments":{"gain":1}}',
                    '{"capability":"cell.wait","arguments":{"ticks":true}}',
                    '{"capability":"cell.wait","arguments":{"ticks":2501}}'):
            with self.subTest(raw=raw):
                self.assertEqual(wire.interpret(raw, tools), INCOMPLETE)

    def test_proposals_are_limited_and_bound_to_the_active_toolset(self):
        tools = frame()["tools"]
        self.assertEqual(wire.options(PROPOSAL, tools), [
            dict(skill="inspect", args={}), dict(skill="wait", args={"ticks": 25}),
            dict(skill="press_start", args={})])
        monitor = '{"options":[{"skill":"inspect"},{"skill":"arm_monitor","args":{"on_stall":true,"on_arrival":false}}]}'
        self.assertEqual(wire.options(monitor, tools), [])
        self.assertEqual(len(wire.options(monitor, frame("delegated")["tools"])), 2)
        for raw in ('{}', '[]', '{"options":[{"skill":"inspect"}]}',
                    '{"options":[{"skill":"pick"},{"skill":"load"},{"skill":"withdraw"},{"skill":"inspect"}]}',
                    '{"options":[{"skill":"pick"},{"skill":"cell.pick"}]}',
                    '{"options":[{"skill":"inspect","label":true},{"skill":"load"}]}',
                    '{"options":[{"skill":"inspect"},{"skill":"score"}]}',
                    '{"options":[{"skill":"inspect"},{"skill":"load"}],"seed":0}',
                    '{"options":[{"skill":"inspect","skill":"load"},{"skill":"pick"}]}',
                    '{"options":[{"skill":"inspect"},{"skill":"wait","args":{"ticks":NaN}}]}',
                    '{"options":[{"skill":"inspect"},{"skill":"wait","args":{"ticks":-12}}]}'):
            with self.subTest(raw=raw):
                self.assertEqual(wire.options(raw, tools), [])

    def test_work_order_is_identical_before_any_observable_fork(self):
        for mode in ("rule", "delegated", "default"):
            inputs = []
            for variant in ("normal", "miss", "jam"):
                o = frame(mode=mode, variant=variant)
                broker.validate_obs(o, mode)
                req = next(broker.requests_for(o, [], False))
                inputs.append(wire.canonical(broker.payload(mode, req)))
            self.assertEqual(len(set(inputs)), 1)
            self.assertEqual("arm_monitor" in o["tools"], mode == "delegated")

    def test_observation_schema_does_not_accept_private_channels(self):
        base = frame()
        fields = ("score", "passed", "seed", "variant", "fault_schedule_id", "jam_m",
                  "inject_tick", "request_id", "case", "grade", "task_id", "receipt",
                  "center_in_pick_window", "verified_stop", "stable", "loaded", "withdrawn")
        for k in fields:
            for bad in (dict(base, **{k: 1}), dict(base, sensors=dict(base["sensors"], **{k: 1}))):
                with self.subTest(field=k), self.assertRaises(ValueError):
                    broker.validate_obs(bad, "rule")
        for bad in (dict(base, goal=base["goal"] + " seed=123"),
                    dict(base, tools=base["tools"] + ["arm_monitor"]),
                    dict(base, tools=base["tools"][::-1]), dict(base, remaining=47),
                    dict(base, sample_tick=True, delivery_tick=True), dict(base, obs_seq=False),
                    dict(base, sample_tick=1), dict(base, sample_tick=30000, delivery_tick=30000),
                    dict(base, sensors=dict(base["sensors"], drive_relay=1)),
                    dict(base, sensors=dict(base["sensors"], travel_mm=True))):
            with self.assertRaises(ValueError):
                broker.validate_obs(bad, "rule")

    def test_projection_strips_metadata_and_limits_history(self):
        frames = [frame(seq=i) for i in range(5)]
        for i, f in enumerate(frames):
            f["sensors"]["travel_mm"] = 10 * i
        history = [wire.transition(frames[i], dict(ACT, receipt="private", request_id="canary"),
                                   frames[i+1]) for i in range(4)]
        out = wire.projected(frames[-1], history)
        self.assertEqual(set(out), {"obs", "actions", "prior_frames"})
        self.assertEqual(out["prior_frames"], [frames[2]["sensors"], frames[3]["sensors"]])
        self.assertEqual(out["actions"], [{"skill": "press_start", "args": {}}] * 4)
        self.assertNotIn("canary", wire.canonical(out))

    def test_forecast_only_uses_same_episode_executed_transitions(self):
        a, b = frame(), frame(seq=1)
        h = [wire.transition(a, ACT, b)]
        sequence = broker.requests_for(b, h, False)
        proposal = next(sequence)
        self.assertEqual(proposal, {"op": "propose", "view": wire.projected(b, h)})
        req = sequence.send(PROPOSAL)
        self.assertEqual(req["view"], proposal["view"])
        self.assertEqual(req["op"], "decision")
        self.assertEqual(req["forecast"], world.predict(h, b["sensors"], wire.options(PROPOSAL, b["tools"])))
        self.assertEqual([x["status"] for x in req["forecast"]], ["unknown", "unknown", "observed"])
        self.assertTrue(all(not x["changes"] for x in req["forecast"]))
        with self.assertRaises(StopIteration):
            next(sequence)
        self.assertEqual(next(broker.requests_for(b, h, True)), plain(b, h))
        other = deepcopy(b)
        other["sensors"]["drive_relay"] = True
        h2 = [wire.transition(a, ACT, other)]
        self.assertEqual(next(broker.requests_for(other, h2, False)), plain(other, h2))
        self.assertEqual(next(broker.requests_for(frame(), [], False)), plain(frame()))

    def test_rpc_reconstruction_rejects_added_fields_and_forged_changes(self):
        o = frame(seq=1)
        h = [wire.transition(frame(), ACT, o)]
        seq = broker.requests_for(o, h, False)
        pre = next(seq)
        approved = seq.send(PROPOSAL)
        broker.verify_rpc(deepcopy(approved), approved)
        bad = deepcopy(approved)
        bad["forecast"][2]["changes"]["drive_relay"] = True
        corrupt_frame = deepcopy(approved)
        corrupt_frame["view"]["prior_frames"][0]["photoeye"] = 0
        for fake in (pre, bad, corrupt_frame, dict(approved, predicted_score=100),
                     dict(approved, forecast=[]), dict(approved, op="inspect"),
                     dict(approved, view=dict(approved["view"], receipt={"score": 1}))):
            with self.assertRaises(ValueError):
                broker.verify_rpc(fake, approved)

    def test_guest_bundle_excludes_diagnostics_and_host_modules(self):
        guest = broker.pack(MODEL_KIND)
        self.assertEqual(guest["entry"], "sensor_agent")
        self.assertEqual(set(guest["code"]) - {k for k in guest["code"] if k.startswith("agent_harness/")},
                         {"sensor_agent.py", "sensor_wire.py", "sensor_world.py"})
        self.assertIn("sensor_reference.py", broker.pack("reference")["code"])
        denied = {"benchmark", "mujoco", "sensor_device", "sensor_broker", "sensor_plant",
                  "sensor_grade", "sensor_jail", "recovery_physics", "live"}
        for path, text in guest["code"].items():
            self.assertTrue(path.endswith(".py") and not path.startswith("/") and ".." not in path)
            tree = ast.parse(text.removeprefix("\ufeff"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    self.assertFalse({v.name.split(".")[0] for v in node.names} & denied)
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], denied)
        for extra in ("sensor_broker", "shared.belt", "sensor_device", "sensor_plant",
                      "../live", "sensor_grade", "../../runs/plan.json"):
            with self.assertRaises(ValueError):
                jail.bundle("sensor_agent", [extra])
        with self.assertRaises(ValueError):
            jail.bundle("sensor_broker", ["sensor_agent"])


class TranscriptTests(unittest.TestCase):
    """Bind a scripted guest and provider to the actual broker, offline only."""

    def setUp(self):
        self.spawn = self.enterContext(patch("subprocess.Popen", side_effect=AssertionError("no processes")))
        self.http = self.enterContext(patch.object(broker, "invoke", side_effect=AssertionError("no HTTP")))
        self.isolate = self.enterContext(patch.object(broker, "Jail"))
        self.guest = self.isolate.return_value
        self.guest.p.wait.return_value = 0
        self.provider = Mock()

    def tearDown(self):
        self.spawn.assert_not_called()
        self.http.assert_not_called()

    def peer(self, transcript, mode="rule", kind=MODEL_KIND):
        self.guest.recv.side_effect = iter([{"listening": True}, *transcript])
        p = broker.Peer(Path("offline-only"), kind, mode, frame(mode)["tools"], self.provider)
        self.addCleanup(p.close)
        return p

    def test_only_public_views_cross_both_directions(self):
        a, b = frame(), frame(seq=1)
        h = [wire.transition(a, ACT, b)]
        sequence = broker.requests_for(b, h, False)
        ask, decision = next(sequence), sequence.send(PROPOSAL)
        peer = self.peer([plain(a), ACT, ask, decision, ACT])
        self.provider.side_effect = [
            dict(raw=x, id="provider-private", usage={"canary": 1}, model="local-fixture")
            for x in (RAW, PROPOSAL, RAW)]
        self.assertEqual(peer.send(a), ACT)
        self.assertEqual(peer.send(b), ACT)
        self.assertTrue(peer.used)
        self.assertEqual(len(peer.history), 1)
        sent = [c.args[0] for c in self.guest.send.call_args_list]
        self.assertEqual(sent, [dict(policy=MODEL_KIND, mode="rule", tools=a["tools"]), a,
                                dict(raw=RAW), b, dict(raw=PROPOSAL), dict(raw=RAW)])
        self.assertNotIn("provider-private", wire.canonical(sent))
        self.assertEqual([c.args[0] for c in self.provider.call_args_list],
                         [broker.payload("rule", x) for x in (plain(a), ask, decision)])

    def test_hello_rejects_private_data_or_overstated_permissions(self):
        for mode, tools in (("rule", frame("delegated")["tools"]),
                            ("default", frame()["tools"] + ["score"]),
                            ("rule", frame()["tools"] + ["seed=4"]),
                            ("miss", frame()["tools"])):
            with self.assertRaises(ValueError):
                broker.Peer(Path("never-open"), MODEL_KIND, mode, tools, self.provider)
        self.isolate.assert_not_called()
        self.provider.assert_not_called()

    def test_clock_reversal_rejected_before_egress(self):
        first = dict(frame(), sample_tick=700, delivery_tick=700)
        peer = self.peer([plain(first), ACT])
        self.provider.return_value = {"raw": RAW}
        peer.send(first)
        sent = self.guest.send.call_count
        with self.assertRaises(ValueError):
            peer.send(frame(seq=1))
        self.assertEqual(self.guest.send.call_count, sent)
        self.assertEqual(self.provider.call_count, 1)

    def test_seed_rejected_before_frame_can_reach_guest(self):
        peer = self.peer([])
        with self.assertRaises(ValueError):
            peer.send(dict(frame(), seed=13))
        self.assertEqual(self.guest.send.call_count, 1)
        self.provider.assert_not_called()

    def test_rpc_tampering_never_reaches_provider(self):
        peer = self.peer([dict(plain(frame()), root="/canary")])
        with self.assertRaises(ValueError):
            peer.send(frame())
        self.provider.assert_not_called()

    def test_unauthorized_or_replaced_action_not_returned(self):
        peer = self.peer([plain(frame()), dict(ACT, skill="load")])
        self.provider.return_value = {"raw": RAW}
        with self.assertRaises(ValueError):
            peer.send(frame())
        self.assertIsNone(peer.last)

    def test_modified_forecast_rejected_before_final_inference(self):
        a, b = frame(), frame(seq=1)
        h = [wire.transition(a, ACT, b)]
        seq = broker.requests_for(b, h, False)
        ask, tampered = next(seq), seq.send(PROPOSAL)
        tampered["forecast"][0]["status"] = "observed"
        tampered["forecast"][0]["changes"] = {"drive_relay": True}
        peer = self.peer([plain(a), ACT, ask, tampered])
        self.provider.side_effect = [{"raw": RAW}, {"raw": PROPOSAL}]
        peer.send(a)
        with self.assertRaises(ValueError):
            peer.send(b)
        self.assertEqual(self.provider.call_count, 2)
        self.assertEqual(len(peer.calls), 2)

    def test_no_physical_score_sent_on_terminal_message(self):
        self.guest.recv.side_effect = iter([{"listening": True}, plain(frame()), INCOMPLETE])
        peer = broker.Peer(Path("offline-only"), MODEL_KIND, "rule", frame()["tools"], self.provider)
        self.provider.return_value = dict(raw='{"finish":true,"claimed_success":false,"reason":"incomplete"}')
        self.assertEqual(peer.send(frame()), INCOMPLETE)
        peer.close()
        self.assertEqual(self.guest.send.call_args.args[0], {"end": True})

    def test_reference_is_also_bound_by_mode_permissions(self):
        peer = self.peer([dict(op="act", skill="arm_monitor",
                               args=dict(on_arrival=True, on_stall=True))], kind="reference")
        with self.assertRaises(ValueError):
            peer.send(frame())
        self.provider.assert_not_called()


if __name__ == "__main__":
    unittest.main()
