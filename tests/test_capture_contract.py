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

from config.config_manager import ConfigManager, ConfigValidationError, with_actor_names
from recorder.archive import archive_request
from recorder.actor_factory import ActorFactory
from recorder.actor_tree import ActorTree
from recorder.index_manager import IndexManager
from recorder.infrastructure import Infrastructure


EXAMPLE = Path(__file__).resolve().parents[1] / 'config' / 'examples' / 'capture.yaml'


class CaptureConfigTests(unittest.TestCase):
    def setUp(self):
        self.manager = ConfigManager()
        self.config = self.manager.load_config(EXAMPLE)

    def test_request_keeps_source_and_effective_profile_across_loads(self):
        with tempfile.TemporaryDirectory() as output:
            root = Path(output)
            profiles = root / 'profiles'
            profiles.mkdir()
            path = profiles / 'demo.yaml'
            original = b'# request A\r\n' + EXAMPLE.read_bytes()
            path.write_bytes(original)
            manager = ConfigManager(root)
            with patch.dict(os.environ, CARLA_MAP='Town01_Opt'):
                first = manager.load_request(profile='demo')
            path.write_bytes(b'# request B\n' + EXAMPLE.read_bytes())
            second = manager.load_request(path)
            with patch.dict(os.environ, {}, clear=True):
                fields = archive_request(root, first)
            self.assertEqual(first.config['recording']['map'], 'Town01_Opt')
            self.assertEqual((root / 'capture.yaml').read_bytes(), original)
            self.assertEqual(fields['config_sha256'], hashlib.sha256(original).hexdigest())
            self.assertEqual(fields['config_source'], 'profile')
            self.assertEqual(fields['config_overrides'], {'recording.map': 'Town01_Opt'})
            self.assertEqual(second.config['recording']['map'], 'Town12')
            self.assertNotEqual(first.sha256, second.sha256)
            (root / 'dataset_info.json').write_text(json.dumps(fields))
            with patch.dict(os.environ, CARLA_MAP='Town02_Opt'):
                self.assertEqual(manager.load_recording(root), first.config)
                self.assertEqual(archive_request(root, second)['config_overrides'], {})

    def test_request_requires_one_unambiguous_source(self):
        with self.assertRaisesRegex(ValueError, 'either'):
            self.manager.load_request()
        with self.assertRaisesRegex(ValueError, 'either'):
            self.manager.load_request(EXAMPLE, profile='simple')

    def test_explicit_file_preserves_contents_and_map_while_profile_honors_override(self):
        with patch.dict(os.environ, {'CARLA_MAP': 'Town01_Opt'}):
            self.assertEqual(self.manager.load_config(EXAMPLE)['recording']['map'], 'Town12')
            self.assertEqual(self.manager.source_bytes, EXAMPLE.read_bytes())
            self.assertEqual(hashlib.sha256(self.manager.source_bytes).hexdigest(),
                             '2d367d1e6a4efa58ac7466994ae19eb9616bba93131ad4f056e7b8b984068a3d')
            self.assertEqual(self.manager.load_profile('simple')['recording']['map'], 'Town01_Opt')

    def test_default_anonymous_rigs_keep_disk_names_and_are_required_at_the_frame_barrier(self):
        spec = self.manager.load_profile('default')
        names = [a['name'] for a in spec['actors']]
        self.assertEqual(names, ['vehicle.tesla.model3.master', 'vehicle.tesla.model3_2', 'vehicle.tesla.model3_3',
                                 'vehicle.tesla.model3_4', 'vehicle.tesla.model3_5', 'infra_t_junction'])
        self.assertNotIn('name', yaml.safe_load(self.manager.source_bytes)['actors'][1])
        expected = {f"{a['name']}/{s['name']}" for a in spec['actors'] for s in a['sensors']}
        with tempfile.TemporaryDirectory() as out:
            index = IndexManager(out, yaml.safe_load(self.manager.source_bytes))
            self.assertEqual(index.expected_sensors, expected)
            self.assertEqual(len(index.dataset_metadata['sensors']), 7)
            self.assertEqual(set(index.dataset_metadata['actors']), set(names))
            rows = {a['name']: {'type': 'vehicle', 'sensors': {s['name']: {'file': 'file'} for s in a['sensors']}}
                    for a in spec['actors']}
            del rows['vehicle.tesla.model3_2']
            with self.assertRaisesRegex(ValueError, 'missing indexed observations.*model3_2/rgb_front'):
                index.collect_frame_info(1, 0.1, rows)

    def test_generated_names_reserve_later_explicit_names_and_do_not_mutate_input(self):
        spec = {'actors': [{'type': 'vehicle.test'}, {'type': 'vehicle.test'},
                           {'type': 'vehicle.test', 'name': 'vehicle.test_1'}, {'type': 'infrastructure.roadside'}]}
        resolved = with_actor_names(spec)
        self.assertEqual([a['name'] for a in resolved['actors']],
                         ['vehicle.test_2', 'vehicle.test_3', 'vehicle.test_1', 'others.infrastructure_4'])
        self.assertNotIn('name', spec['actors'][0])
        self.assertEqual(with_actor_names(resolved), resolved)
        with self.assertRaisesRegex(ConfigValidationError, r'actors\[0\].type'):
            with_actor_names({'actors': [{'type': 'vehicle.test/invalid'}]})

    def test_unknown_fields_and_duplicate_names_report_yaml_paths(self):
        bad_specs = [
            ('recording.frame_totla', lambda c: c['recording'].update(frame_totla=20)),
            ('world_settings.synchronous_mode', lambda c: c['world_settings'].update(synchronous_mode=False)),
            ('actors[0].sensors[0].image_siz_x', lambda c: c['actors'][0]['sensors'][0].update(image_siz_x=80)),
            ('actors[0].sensors[1].name', lambda c: c['actors'][0]['sensors'][1].update(name='rgb_front')),
            ('actors[0].sensors[1].sensor_tick', lambda c: c['actors'][0]['sensors'][1].update(sensor_tick=0.1)),
            ('actors[0].sensors[1].sensor_tick', lambda c: c['actors'][0]['sensors'][1].update(sensor_tick=0.075)),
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

    def test_actors_cannot_overwrite_world_indices(self):
        for name in ('others.world', 'others.world_0', 'others.world_objects'):
            self.config['actors'][0]['name'] = name
            with self.subTest(name=name), self.assertRaisesRegex(ConfigValidationError, 'reserved'):
                self.manager._validate_config(self.config, 'capture.yaml')

    def test_uninstrumented_roadside_anchor_is_present_in_master(self):
        self.config['actors'] = [dict(type='infrastructure', name='anchor', spawn_point={})]
        with tempfile.TemporaryDirectory() as output:
            index = IndexManager(output, self.config)
            anchor = Infrastructure(1, 'anchor', output, carla.Transform())
            for frame in (1, 2):
                row = anchor.save_to_disk(frame, frame * .05)
                index.collect_frame_info(frame, frame * .05, {'anchor': row})
            self.assertEqual([r['has_anchor'] for r in index.master_index_data], [True, True])
            self.assertTrue((Path(output) / 'anchor/infrastructure_metadata.json').is_file())

    def test_duplicate_yaml_keys_fail_before_merge_but_templates_allow_overrides(self):
        original = EXAMPLE.read_text()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'request.yaml'
            for key, source in (
                ('frame_total', original.replace('frame_total: 200', 'frame_total: 1\n  "frame_total": 200')),
                ('name', original.replace('name: rgb_front', 'name: lost\n        name: rgb_front')),
                ('map', original.replace('map: Town12', 'map: Unknown\n  map: Town12')),
            ):
                path.write_text(source)
                with self.subTest(key=key), self.assertRaises(ConfigValidationError) as ctx:
                    self.manager.load_config(path)
                self.assertIn(f"duplicate configuration key '{key}'", str(ctx.exception))
                self.assertIn("line ", str(ctx.exception))
                self.assertIsNone(self.manager.source_bytes)
            path.write_text(original.replace('frame_total: 200', '<<: {frame_total: 1}\n  frame_total: 200'))
            self.assertEqual(self.manager.load_config(path)['recording']['frame_total'], 200)
            for profile in self.manager.list_profiles():
                with self.subTest(profile=profile):
                    self.manager.load_profile(profile)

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

    def test_raw_sidecar_cannot_overwrite_another_sensors_file_column(self):
        image = dict(name='front_raw', type='sensor.camera.rgb', spawn_point={})
        for kind in ('sensor.camera.semantic_segmentation', 'sensor.camera.optical_flow'):
            front = dict(name='front', type=kind, spawn_point={})
            for pair in ([image, front], [front, image]):
                with self.subTest(pair=pair), self.assertRaisesRegex(ConfigValidationError, 'front_raw_file'):
                    self.manager._validate_sensors(pair, 0, 'capture.yaml')
        self.manager._validate_sensors([image, dict(image, name='front')], 0, 'capture.yaml')
        self.config['actors'][0]['sensors'] = [front, image]
        index = IndexManager('example', self.config)
        readings = {'front': dict(file='42.png', raw_file='raw/42.png'), 'front_raw': dict(file='42.png')}
        with self.assertRaisesRegex(ValueError, 'front_raw_file'):
            index.collect_frame_info(42, 2.1, {'ego_vehicle': dict(type='vehicle', sensors=readings)})
        self.assertFalse(index.master_index_data)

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

    def test_traffic_seed_controls_background_spawn_points_and_models(self):
        world = Mock()
        get_points = world.get_map.return_value.get_spawn_points
        get_points.return_value = [carla.Transform(carla.Location(x=i)) for i in range(25)]
        world.get_blueprint_library.return_value.filter.return_value = ['sedan', 'van', 'truck']

        def plan(**recording):
            tree = ActorTree(world, dict(actors=[], recording=recording, other_vehicles=dict(count=5)), 'example')
            self.addCleanup(tree.destroy)
            tree.prepare_spawn_commands()
            return [(cmd['transform'].location.x, cmd['blueprint']) for cmd in tree.spawn_commands]

        self.assertEqual(plan(), plan(seed=42))
        self.assertEqual(plan(seed=0), plan(seed=0))
        self.assertNotEqual(plan(seed=17), plan(seed=73))
