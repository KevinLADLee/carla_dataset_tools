from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock
import carla

from config.config_manager import ConfigManager, ConfigValidationError
from recorder.pedestrians import Crossings


class PedestrianCrossingTests(unittest.TestCase):
    def setUp(self):
        self.manager = ConfigManager()
        self.config = self.manager.load_profile('pedestrian_crossing')

    def test_invalid_endpoints_and_async(self):
        crossing = self.config['pedestrians']['crossings'][0]
        crossing['goal'] = crossing['start'].copy()
        with self.assertRaisesRegex(ConfigValidationError, 'distinct XY'):
            self.manager._validate_pedestrians(self.config['pedestrians'], self.config['world_settings'])
        with self.assertRaisesRegex(ConfigValidationError, 'synchronous'):
            self.manager._validate_pedestrians(self.config['pedestrians'], {'synchronous_mode': False})

    def test_failed_controller_spawn_releases_walker(self):
        world = Mock()
        world.get_map.return_value.get_crosswalks.return_value = []
        walker = Mock()
        world.spawn_actor.side_effect = [walker, RuntimeError('controller spawn failed')]
        with TemporaryDirectory() as tmp, ExitStack() as cleanup:
            crossings = Crossings(world, self.config['pedestrians'], tmp, cleanup)
            with self.assertRaisesRegex(RuntimeError, 'crossing_01'):
                crossings.spawn()
        walker.destroy.assert_called_once()
        self.assertEqual(crossings.metadata['actors'], {})

    def test_owned_controller_stops_before_actors_are_destroyed(self):
        world = Mock()
        world.get_map.return_value.get_crosswalks.return_value = []
        events = []
        walker = Mock(id=42, type_id='walker.pedestrian.0050')
        controller = Mock(id=43)
        walker.destroy.side_effect = lambda: events.append('destroy walker')
        controller.stop.side_effect = lambda: events.append('stop')
        controller.destroy.side_effect = lambda: events.append('destroy controller')
        world.spawn_actor.side_effect = [walker, controller]
        with TemporaryDirectory() as tmp, ExitStack() as cleanup:
            crossings = Crossings(world, self.config['pedestrians'], tmp, cleanup)
            crossings.spawn()
            self.assertTrue((Path(tmp)/'pedestrian_tracks.csv').is_file())
            self.assertEqual(crossings.metadata['actors']['crossing_01']['actor_id'], 42)
        self.assertEqual(events, ['stop', 'destroy controller', 'destroy walker'])

    def test_arrival_on_unsaved_tick_holds_goal_and_frame_identity(self):
        world = Mock()
        world.get_map.return_value.get_crosswalks.return_value = []
        spec = self.config['pedestrians']
        with TemporaryDirectory() as tmp, ExitStack() as cleanup:
            crossing = Crossings(world, spec, tmp, cleanup)
            walker, controller = Mock(id=58), Mock()
            crossing.walkers = [(spec['crossings'][0], walker, controller)]
            crossing.writer = Mock()
            snapshot = Mock(frame=101)
            snapshot.timestamp.elapsed_seconds = 5.05
            snapshot.find.return_value.get_transform.return_value = carla.Transform(carla.Location(-31,59,1.05))
            crossing.observe(snapshot, save=False)
            crossing.writer.writerow.assert_not_called()
            crossing.observe(snapshot, save=True)
            controller.set_max_speed.assert_called_once_with(0.)
            row = crossing.writer.writerow.call_args.args[0]
            self.assertEqual((row['actor_id'], row['frame'], row['timestamp'], row['y'], row['arrived']),
                             (58, 101, 5.05, -59., 1))
            snapshot.find.return_value = None
            with self.assertRaisesRegex(RuntimeError, '58 missing at frame 101'):
                crossing.observe(snapshot, save=True)
