"""Contracts shared by the CLI, the archived capture specification and its indices."""
import csv
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import carla
import yaml

from config.config_manager import ConfigManager, ConfigValidationError
from recorder.actor_factory import ActorFactory
from recorder.actor_tree import ActorTree
from recorder.index_manager import IndexManager


EXAMPLE = Path(__file__).resolve().parents[1] / 'config' / 'examples' / 'capture.yaml'


class CaptureConfigTests(unittest.TestCase):
    def setUp(self):
        self.manager = ConfigManager()
        self.config = self.manager.load_config(EXAMPLE)

    def test_explicit_file_preserves_contents_and_map_while_profile_honors_override(self):
        with patch.dict(os.environ, {'CARLA_MAP': 'Town01_Opt'}):
            self.assertEqual(self.manager.load_config(EXAMPLE)['recording']['map'], 'Town12')
            self.assertEqual(self.manager.source_bytes, EXAMPLE.read_bytes())
            self.assertEqual(hashlib.sha256(self.manager.source_bytes).hexdigest(),
                             '4fdc4d64bb3a22a7bcfaa7a429ea13ece7eb58a9ed2486aa95707d27f5f94c6a')
            self.assertEqual(self.manager.load_profile('simple')['recording']['map'], 'Town01_Opt')

    def test_unknown_fields_and_duplicate_names_report_yaml_paths(self):
        bad_specs = [
            ('recording.frame_totla', lambda c: c['recording'].update(frame_totla=20)),
            ('actors[0].sensors[0].image_siz_x', lambda c: c['actors'][0]['sensors'][0].update(image_siz_x=80)),
            ('actors[0].sensors[1].name', lambda c: c['actors'][0]['sensors'][1].update(name='rgb_front')),
            ('actors[0].sensors[1].sensor_tick', lambda c: c['actors'][0]['sensors'][1].update(sensor_tick=0.1)),
        ]
        for path, mutate in bad_specs:
            with self.subTest(field=path):
                spec = yaml.safe_load(EXAMPLE.read_bytes())
                mutate(spec)
                with self.assertRaises(ConfigValidationError) as ctx:
                    self.manager._validate_config(spec, 'capture.yaml')
                self.assertIn(path, str(ctx.exception))
        self.config['recording']['frame_step'] = 4
        self.config['actors'][0]['sensors'][1]['sensor_tick'] = 0.1
        self.manager._validate_config(self.config, 'capture.yaml')

    def test_committed_observation_counter_and_raw_index_reject_incomplete_group(self):
        with tempfile.TemporaryDirectory() as output:
            index = IndexManager(output, self.config)
            sensors = {'rgb_front': {'file': '42.png', 'raw_file': '42.npy'},
                       'lidar_roof': {'file': '42.ply'}}
            observations = {'ego_vehicle': {'type': 'vehicle', 'sensors': sensors}}
            index.collect_frame_info(42, 2.1, observations)
            del sensors['lidar_roof']
            with self.assertRaisesRegex(ValueError, '43.*ego_vehicle/lidar_roof'):
                index.collect_frame_info(43, 2.15, observations)
            index.finalize()
            index.publish_run(status='partial')
            manifest = json.loads((Path(output) / 'dataset_info.json').read_bytes())
            self.assertEqual((manifest['last_complete_frame'], manifest['complete_frame_groups']), (42, 1))
            self.assertEqual(manifest['sensor_observations'], {'ego_vehicle/rgb_front': 1, 'ego_vehicle/lidar_roof': 1})
            with (Path(output) / 'ego_vehicle' / 'sensor_index.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['rgb_front_raw_file'], '42.npy')

    def test_preflight_validates_spawn_indices_and_preserves_reserved_locations(self):
        world = Mock()
        points = [carla.Transform(carla.Location(x=i)) for i in range(4)]
        world.get_map.return_value.get_spawn_points.return_value = points
        factory = ActorFactory(world)
        factory.blueprint_lib.filter.return_value = [Mock()]
        commands = factory.create_other_vehicle_spawn_commands({'count': 2, 'spawn_points': [1]}, [points[0]])
        self.assertEqual(sorted(cmd['transform'].location.x for cmd in commands), [1, 2, 3])
        self.config['actors'][0]['spawn_point'] = len(points)
        tree = ActorTree(world, self.config, 'example')
        self.addCleanup(tree.destroy)
        with self.assertRaisesRegex(ValueError, r'actors\[0\].spawn_point.*index 4'):
            tree.prepare_spawn_commands()
        world.spawn_actor.assert_not_called()

    def test_synchronous_index_rejects_mismatched_cadence_before_publishing(self):
        with tempfile.TemporaryDirectory() as output:
            self.config['actors'] = []
            index = IndexManager(output, self.config)
            index.collect_frame_info(20, 1.0, {})
            for frame, timestamp in ((20, 1.05), (22, 1.05), (21, 1.2), (21, float('nan'))):
                with self.subTest(frame=frame, timestamp=timestamp), self.assertRaises(ValueError):
                    index.collect_frame_info(frame, timestamp, {})
            self.assertEqual(len(index.master_index_data), 1)
