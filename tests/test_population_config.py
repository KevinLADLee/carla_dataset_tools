"""Random traffic stays optional in both standalone and frozen capture requests."""
from copy import deepcopy
from dataclasses import FrozenInstanceError
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import yaml

from config.config_manager import ConfigManager, ConfigValidationError, pedestrian_seed, traffic_seed, walker_name
from config.traffic import pedestrian_population, require_background, vehicle_population
from core.batch_plan import open_plan
from tools.config_capture import generate_config


class PopulationConfigTests(unittest.TestCase):
    def setUp(self):
        self.manager = ConfigManager()
        self.example = Path('config/examples/town10hd_population.yaml')
        self.config = self.manager.load_config(self.example)

    def validate(self, **changes):
        self.manager._validate_config(self.config | changes, 'population.yaml')

    def test_population_settings_are_snapshots_and_share_horizontal_distance_rules(self):
        source = dict(recording=dict(seed=17),
                      other_vehicles=dict(count=3, spawn_points=[1, 2], radius_m=5),
                      pedestrians=dict(count=4, crossings=[{'name': 'fixed'}], radius_m=5, seed=0))
        previous = deepcopy(source)
        cars, people = vehicle_population(source), pedestrian_population(source)
        self.assertEqual(previous, source)
        source['other_vehicles']['spawn_points'].clear()
        source['pedestrians']['seed'] = 99
        self.assertEqual((cars.count, cars.fixed_count, cars.requested, cars.seed), (3, 2, 5, 17))
        self.assertEqual((people.count, people.fixed_count, people.requested, people.seed), (4, 1, 5, 0))
        origin = SimpleNamespace(x=10, y=20, z=200)
        for population in (cars, people):
            self.assertTrue(population.contains(13, 24, origin))
            self.assertFalse(population.contains(13.01, 24, origin))
            with self.assertRaisesRegex(ValueError, 'origin'):
                population.contains(0, 0, None)
            with self.assertRaises(FrozenInstanceError):
                population.seed = 1
        self.assertTrue(vehicle_population({}).contains(100, 200, None))

    def test_strict_background_policy_preserves_profiles_and_omitted_fields(self):
        request = dict(other_vehicles=dict(count=1))
        self.assertTrue(require_background(request, 'file'))
        self.assertFalse(require_background(request, 'profile'))
        self.assertFalse(require_background(dict(request, pedestrians=dict(count=0)), 'in_memory'))
        self.assertTrue(require_background(dict(request, pedestrians=dict(count=1)), 'in_memory'))
        for spec in (dict(seed=0), dict(radius_m=50)):
            self.assertTrue(require_background(dict(other_vehicles=spec), 'profile'))
        self.assertEqual(request, dict(other_vehicles=dict(count=1)))

    def test_seeds_override_independently_and_accept_zero(self):
        self.assertEqual((traffic_seed(self.config), pedestrian_seed(self.config)), (17, 73))
        for request, expected in (
            ({}, (42, 42)),
            (dict(recording=dict(seed=0)), (0, 0)),
            (dict(recording=dict(seed=17), pedestrians=dict(seed=0)), (17, 0)),
            (dict(recording=dict(seed=17), other_vehicles=dict(seed=0)), (0, 17)),
        ):
            self.assertEqual((traffic_seed(request), pedestrian_seed(request)), expected)

    def test_zero_counts_and_full_map_need_no_anchor(self):
        for count in (0, 2):
            self.validate(actors=[], other_vehicles=dict(count=count), pedestrians=dict(count=count))
        with self.assertRaisesRegex(ConfigValidationError, 'radius_m'):
            self.validate(actors=[])

    def test_invalid_population_options_fail_before_recording(self):
        for key in ('other_vehicles', 'pedestrians'):
            for field, invalid in [('count', (-1, True, 1.5, '1')), ('radius_m', (False, 0, -1, None, float('inf'))),
                                   ('seed', (True, 1.1, -1, 2**31)), ('radius', (5,))]:
                for value in invalid:
                    with self.subTest(key=key, field=field, value=value), self.assertRaisesRegex(
                            ConfigValidationError, key):
                        self.validate(**{key: {'count': 1, field: value}})
        for people in ({}, {'crossings': []}, {'count': 2, 'crossings': None}, {'count': 1, 'cross_factor': 1.1}):
            with self.assertRaisesRegex(ConfigValidationError, 'pedestrians'):
                self.validate(pedestrians=people)

    def test_extra_random_walkers_cannot_shadow_named_participants(self):
        people = self.manager.load_profile('pedestrian_crossing')['pedestrians']
        people.update(count=2, radius_m=15)
        self.validate(pedestrians=people)
        people['crossings'][0]['name'] = walker_name(1)
        with self.assertRaisesRegex(ConfigValidationError, 'duplicates actor'):
            self.validate(pedestrians=people)
        self.config['actors'][0]['name'] = walker_name(0)
        with self.assertRaisesRegex(ConfigValidationError, 'duplicates actor'):
            self.validate()

    def test_seed_default_change_preserves_local_overrides_in_batch(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'take.yaml'
            config, digest = generate_config(source, self.example, duration=1, seed=0, background=6)
            self.assertEqual((traffic_seed(config), pedestrian_seed(config)), (17, 73))
            self.assertEqual(config['other_vehicles'], dict(count=6, radius_m=85, seed=17))
            self.assertEqual(config['pedestrians'], self.config['pedestrians'])
            batch = root / 'batch'
            batch.mkdir()
            job, = open_plan(batch, [source])['jobs']
            self.assertEqual(job['config_sha256'], digest)
            self.assertEqual(yaml.safe_load((batch / job['config']).read_bytes()), config)
