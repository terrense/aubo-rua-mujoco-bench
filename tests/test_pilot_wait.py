import unittest
from benchmark.pairing.pilot_plant import DIGITAL, SCHEMA, switches, wait_on_bus, heartbeat


class TestPanelSubscription(unittest.TestCase):
    def setUp(self):
        self.frame = {k: False if v == "bool" else 0 for k, v in SCHEMA.items()}
        self.first = switches(self.frame)
        self.clock = 0

    def step(self, n):
        self.clock += n

    def test_no_event_runs_full_time(self):
        self.assertEqual(wait_on_bus(self.first, 2500, self.frame.copy, self.step), 2500)
        self.assertEqual(self.clock, 2500)

    def test_same_response_for_every_boolean_channel(self):
        self.assertEqual(len(DIGITAL), 11)
        for name in DIGITAL:
            self.clock = 0

            def read():
                return dict(self.frame, **{name: self.clock >= 15})

            self.assertEqual(wait_on_bus(self.first, 200, read, self.step), 15)
            self.assertEqual(self.clock, 15)

    def test_pending_change_does_not_erase_inference_time(self):
        self.frame["monitor_lamp"] = True
        self.clock = 188
        self.assertEqual(wait_on_bus(self.first, 2500, self.frame.copy, self.step), 0)
        self.assertEqual(self.clock, 188)

    def test_continuous_measurements_do_not_trigger(self):
        self.frame.update(travel_mm=519, speed_mm_s=104, steady_ms=500)
        self.assertEqual(wait_on_bus(self.first, 135, self.frame.copy, self.step), 135)

    def test_falling_edge_no_special_casing(self):
        first = switches(dict(self.frame, left_pad_b=True))
        self.assertEqual(wait_on_bus(first, 99, self.frame.copy, self.step), 0)
        self.assertFalse(any(switches(self.frame)))

    def test_heartbeat_has_no_station_inputs(self):
        self.assertEqual([heartbeat(n) for n in (1, 249, 250, 251, 2500)], [1, 249, 250, 250, 250])
        for travel in (0, 150, 475, 550, 650):
            self.frame["travel_mm"] = travel
            self.assertEqual(wait_on_bus(self.first, heartbeat(2500), self.frame.copy, self.step), 250)

    def test_digital_change_precedes_heartbeat(self):
        def read():
            return dict(self.frame, dock_switch=self.clock >= 111)

        self.assertEqual(wait_on_bus(self.first, heartbeat(1000), read, self.step), 111)
