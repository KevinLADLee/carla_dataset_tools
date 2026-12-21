import csv
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import carla

from recorder.traffic_lights import TrafficLights


def light(actor_id, state):
    actor = Mock(spec=carla.TrafficLight, id=actor_id)
    actor.get_opendrive_id.return_value = str(actor_id + 100)
    actor.get_red_time.return_value = 3.0
    actor.get_green_time.return_value = 10.0
    actor.get_yellow_time.return_value = 1.0
    actor.get_state.return_value = state
    return actor


class TrafficLightTests(unittest.TestCase):
    def setUp(self):
        self.world = Mock()
        self.first = light(2, carla.TrafficLightState.Red)
        self.last = light(10, carla.TrafficLightState.Green)
        self.world.get_actors.return_value = [self.last, Mock(spec=carla.Vehicle), self.first]
        self.snapshot = Mock(id=17, frame=41)
        self.snapshot.timestamp.elapsed_seconds = 2.05
        self.world.get_snapshot.return_value = self.snapshot

    def test_existing_cycle_only_profile_does_not_record_or_drive_the_world(self):
        lights = TrafficLights(self.world, dict(red_time=3, green_time=10, yellow_time=1))
        with TemporaryDirectory() as tmp, ExitStack() as cleanup:
            self.assertIsNone(lights.begin(tmp, cleanup))
            lights.observe(self.snapshot)
            self.assertEqual(list(Path(tmp).iterdir()), [])
        for actor in (self.first, self.last):
            actor.set_red_time.assert_called_once_with(3)
            actor.set_green_time.assert_called_once_with(10)
            actor.set_yellow_time.assert_called_once_with(1)
            actor.get_state.assert_not_called()
            actor.set_state.assert_not_called()
            actor.freeze.assert_not_called()
        self.world.tick.assert_not_called()
        self.world.get_snapshot.assert_not_called()

    def test_record_only_keeps_map_timings_and_reads_each_sample(self):
        lights = TrafficLights(self.world, dict(record_states=True))
        with TemporaryDirectory() as tmp:
            with ExitStack() as cleanup:
                meta = lights.begin(tmp, cleanup)
                self.assertEqual(meta['actors']['2'], dict(opendrive_id='102', red_time=3.0,
                                                          green_time=10.0, yellow_time=1.0))
                lights.observe(self.snapshot)
                self.snapshot.frame = 43
                self.snapshot.timestamp.elapsed_seconds = 2.15
                self.last.get_state.return_value = carla.TrafficLightState.Yellow
                lights.observe(self.snapshot)
            with (Path(tmp) / meta['file']).open(newline='') as stream:
                self.assertEqual(list(csv.reader(stream)), [
                    ['frame', 'timestamp', 'actor_id', 'state'],
                    ['41', '2.05', '2', 'Red'], ['41', '2.05', '10', 'Green'],
                    ['43', '2.15', '2', 'Red'], ['43', '2.15', '10', 'Yellow'],
                ])
        for actor in (self.first, self.last):
            actor.set_red_time.assert_not_called()
            actor.set_green_time.assert_not_called()
            actor.set_yellow_time.assert_not_called()
        self.world.tick.assert_not_called()
        self.world.get_actors.assert_called_once_with()

    def test_competing_tick_or_reload_cannot_publish_a_mixed_frame(self):
        lights = TrafficLights(self.world, dict(record_states=True))
        with TemporaryDirectory() as tmp, ExitStack() as cleanup:
            meta = lights.begin(tmp, cleanup)
            for current in (Mock(id=17, frame=42), Mock(id=18, frame=41)):
                self.world.get_snapshot.return_value = current
                with self.assertRaisesRegex(RuntimeError, 'frame 41'):
                    lights.observe(self.snapshot)
            self.assertEqual(len((Path(tmp) / meta['file']).read_text().splitlines()), 1)

    def test_recording_requires_traffic_lights(self):
        self.world.get_actors.return_value = []
        lights = TrafficLights(self.world, dict(record_states=True))
        with TemporaryDirectory() as tmp, ExitStack() as cleanup:
            with self.assertRaisesRegex(RuntimeError, 'no traffic lights'):
                lights.begin(tmp, cleanup)
            self.assertEqual(list(Path(tmp).iterdir()), [])
