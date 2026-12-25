"""Round-trip the public JSON converter without a running simulator."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import yaml

from config.config_manager import ConfigManager

ROOT = Path(__file__).resolve().parents[1]


class ConfigConvertTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.capture = yaml.safe_load((ROOT / 'config/examples/capture.yaml').read_bytes())

    def convert(self, *args, success=True):
        run = subprocess.run([sys.executable, ROOT / 'tools/config_convert.py', *args],
                             cwd=self.folder, capture_output=True, text=True)
        self.assertEqual(run.returncode == 0, success, run.stdout + run.stderr)

    def write(self, path, data):
        target = self.folder / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data))
        return target

    def test_all_sensors_round_trip_and_no_overwrite(self):
        source = yaml.safe_load((ROOT / 'tests/fixtures/all_sensors.yaml').read_bytes())
        path = self.write('capture.json', source)
        self.convert(path)
        output = path.with_suffix('.yaml')
        self.assertEqual(yaml.safe_load(output.read_bytes()), source)
        resolved = ConfigManager().load_request(output).config
        self.assertEqual(sum(len(a['sensors']) for a in resolved['actors']), 20)
        original = output.read_bytes()
        self.write('capture.json', self.capture)
        self.convert(path, success=False)
        self.assertEqual(output.read_bytes(), original)

    def test_batch_preserves_subdirectories_and_reports_partial_failure(self):
        self.write('jobs/a/run.json', self.capture)
        self.capture['recording']['seed'] = 17
        self.write('jobs/b/run.json', self.capture)
        self.capture['recording']['frame_step'] = 0
        self.write('jobs/invalid.json', self.capture)
        self.convert('jobs', '--batch', '-o', 'out.yaml', success=False)
        self.assertFalse((self.folder / 'out.yaml').exists())
        self.convert('jobs', '--batch', '-o', 'out', success=False)
        for folder, seed in [('a', None), ('b', 17)]:
            spec = yaml.safe_load((self.folder / f'out/{folder}/run.yaml').read_bytes())
            self.assertEqual(spec['recording'].get('seed'), seed)
        self.assertFalse((self.folder / 'out/invalid.yaml').exists())

    def test_nested_references_require_the_sensor_file(self):
        actor, = self.capture.pop('actors')
        sensors = actor.pop('sensors')
        actor['sensors_setting'] = 'sensors.json'
        self.write('actors.json', {'actors': [actor]})
        self.capture.update(self.capture.pop('recording'), actor_settings='actors.json')
        path = self.write('world.json', self.capture)
        self.convert(path, success=False)
        self.assertFalse(path.with_suffix('.yaml').exists())
        self.write('sensors.json', {'sensors': sensors})
        self.convert(path)
        spec = yaml.safe_load(path.with_suffix('.yaml').read_bytes())
        self.assertEqual(spec['actors'][0]['sensors'], sensors)
