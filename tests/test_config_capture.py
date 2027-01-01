"""Offline handoff of a standalone capture YAML, independent of CARLA services."""
import hashlib
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from config.config_manager import ConfigManager, ConfigValidationError
from tools.config_capture import DEFAULT_CONFIG, ROOT, generate_config


class CaptureGenerationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.output = self.root / 'first take.yaml'
        self.source = self.root / 'source.yaml'
        self.spec = yaml.safe_load(DEFAULT_CONFIG.read_bytes())

    def cli(self, tool, *args):
        return subprocess.run([sys.executable, ROOT / 'tools' / tool, *args], cwd=self.root,
                              env=dict(os.environ, CARLA_MAP='Town01_Opt'), text=True, capture_output=True)

    def test_generate_validate_and_change_duration_only(self):
        result = self.cli('config_capture.py', self.output)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(list(self.root.iterdir()), [self.output])
        self.assertEqual(self.output.read_bytes(), DEFAULT_CONFIG.read_bytes())
        for field in ('Town12', 'HardRainNight', '5 background vehicles', '200 saved frame groups',
                      'ego_vehicle/rgb_front', 'ego_vehicle/lidar_roof', hashlib.sha256(self.output.read_bytes()).hexdigest()):
            self.assertIn(field, result.stdout)
        self.assertEqual(shlex.split(result.stdout.splitlines()[-1])[-2:], ['--config', str(self.output)])
        validated = self.cli('config_validate.py', self.output)
        self.assertEqual(validated.returncode, 0, validated.stdout)
        self.assertIn('Map: Town12', validated.stdout)
        short = self.root / 'short.yaml'
        result = self.cli('config_capture.py', short, '--from-config', self.output, '--duration', '5')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.spec['recording']['frame_total'] = 100
        self.assertEqual(yaml.safe_load(short.read_bytes()), self.spec)
        self.assertIn('10 seconds', self.output.read_text())
        self.assertNotIn('10 seconds', short.read_text())
        self.assertEqual(self.output.read_bytes(), DEFAULT_CONFIG.read_bytes())

    def test_invalid_duration_or_options_do_not_create_output(self):
        for duration in ('0', '-1', 'nan', 'inf', 'bad', '0.01', '5.001', '1.00000000000000000000000000001'):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                generate_config(self.output, duration=duration)
            self.assertFalse(self.output.exists())
        for flag, invalid in (('--weather', 'Hurricane'), ('--map', ''), ('--background', '-1')):
            with self.subTest(flag=flag):
                result = self.cli('config_capture.py', self.output, flag, invalid)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn('Traceback', result.stderr)
                self.assertFalse(self.output.exists())

    def test_overwrite_is_refused_even_if_input_equals_output(self):
        initial = DEFAULT_CONFIG.read_bytes()
        self.output.write_bytes(initial)
        result = self.cli('config_capture.py', self.output, '--from-config', self.output, '--duration', '5')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('already exists', result.stderr)
        self.assertEqual(self.output.read_bytes(), initial)

    def test_seed_override_only_changes_recording_seed(self):
        result = self.cli('config_capture.py', self.output, '--seed', '0')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.spec['recording']['seed'] = 0
        self.assertEqual(yaml.safe_load(self.output.read_bytes()), self.spec)
        with self.assertRaisesRegex(ConfigValidationError, 'recording.seed'):
            generate_config(self.source, seed=-1)
        self.assertFalse(self.source.exists())

    def test_world_ticks_background_total_and_original_actor_structure(self):
        self.spec['recording']['frame_step'] = 2
        self.spec['other_vehicles']['spawn_points'] = [7, 8]
        del self.spec['actors'][0]['name']
        sensor = self.spec['actors'][0]['sensors'][0]
        sensor['attributes'] = {'fov': sensor.pop('fov')}
        self.source.write_text(yaml.safe_dump(self.spec))
        with self.assertRaisesRegex(ValueError, 'fixed'):
            generate_config(self.output, self.source, background=1)
        config, _ = generate_config(self.output, self.source, duration='0.15', map_name='Town02_Opt',
                                    weather='ClearNoon', background=4)
        self.assertEqual(config['recording']['frame_total'], 3)
        self.spec['recording'].update(map='Town02_Opt', weather='ClearNoon', frame_total=3)
        self.spec['other_vehicles']['count'] = 2
        self.assertEqual(yaml.safe_load(self.output.read_bytes()), self.spec)

    def test_external_route_is_checked_then_frozen_for_handoff(self):
        (self.root / 'routes').mkdir()
        route = self.root / 'routes' / 'main.yaml'
        route.write_text('map: Town12\nwaypoints: [{x: 0, y: 1, z: 2}, {x: 1, y: 1, z: 2}]\n')
        self.spec['actors'][0]['route'] = {'from_file': route.name, 'speed_kmh': 10}
        self.source.write_text(yaml.safe_dump(self.spec))
        with patch('tools.config_capture.ConfigManager', return_value=ConfigManager(self.root / 'config')):
            with self.assertRaisesRegex(ConfigValidationError, 'differs from recording.map'):
                generate_config(self.output, self.source, map_name='Town01_Opt')
            expected, _ = generate_config(self.output, self.source)
        route.unlink()
        self.assertNotIn('from_file', self.output.read_text())
        actual = ConfigManager().load_config(self.output)
        self.assertEqual(actual, expected)
        self.assertEqual(actual['actors'][0]['route']['speed_kmh'], 10)
