"""Cross-layer contracts for the capture library and offline deployment."""
import ast
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from config.config_manager import ConfigManager
from config.sensor_catalog import AGGREGATE_TABLES, MESSAGE_TYPES, PRIMARY_TABLES, RAW_TYPES, SUMMARY_TABLES
from core.verification import CAMERA_TYPES, NONVISUAL_TYPES, validate_observation
from recorder.actor_factory import SENSOR_WRITERS
from recorder.table_sensor import TableSensor
from recorder.v2x_sensor import V2XReceiver
from tests import test_verify_recording

ROOT = Path(__file__).resolve().parents[1]


class ArchitectureTests(unittest.TestCase):
    def test_dependency_direction_including_function_local_imports(self):
        allowed = {
            'config': set(),
            'core': {'config'},
            'recorder': {'config', 'core', 'carla', 'param'},
            'batch': {'config', 'core'},
            'label_tools': {'config', 'core', 'param'},
        }
        boundaries = set(allowed) | {'tools', 'tests', 'carla', 'param', 'data_recorder', 'data_label'}
        violations = []
        for package, dependencies in allowed.items():
            forbidden = boundaries - dependencies - {package}
            for path in (ROOT / package).rglob('*.py'):
                for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
                    if isinstance(node, ast.Import):
                        modules = [item.name for item in node.names]
                    elif isinstance(node, ast.ImportFrom) and not node.level:
                        modules = [node.module]
                    else:
                        continue
                    for module in modules:
                        if module.split('.')[0] in forbidden:
                            violations.append(f'{path.relative_to(ROOT)}:{node.lineno} imports {module}')
        self.assertEqual(violations, [])

    def test_every_supported_blueprint_has_one_writer_layout_and_decoder(self):
        kinds = ConfigManager.VALID_SENSOR_TYPES
        self.assertEqual(kinds, SENSOR_WRITERS.keys())
        self.assertEqual(kinds, CAMERA_TYPES | NONVISUAL_TYPES)
        self.assertTrue(CAMERA_TYPES.isdisjoint(NONVISUAL_TYPES))
        self.assertLessEqual(RAW_TYPES, CAMERA_TYPES)
        self.assertLessEqual(AGGREGATE_TABLES.keys(), NONVISUAL_TYPES)
        self.assertTrue(PRIMARY_TABLES.keys().isdisjoint(SUMMARY_TABLES))
        self.assertEqual({k for k, cls in SENSOR_WRITERS.items() if issubclass(cls, TableSensor)},
                         PRIMARY_TABLES.keys())
        self.assertEqual({k for k, cls in SENSOR_WRITERS.items() if issubclass(cls, V2XReceiver)}, MESSAGE_TYPES)
        for kind, filename in SUMMARY_TABLES.items():
            self.assertEqual(SENSOR_WRITERS[kind].summary_file, filename)

    def test_shared_csv_writers_round_trip_in_native_column_order(self):
        vector = SimpleNamespace(x=1., y=-2., z=3.)
        values = {
            'sensor.other.imu': dict(accelerometer=vector, gyroscope=vector, compass=.25),
            'sensor.other.gnss': dict(latitude=32.5, longitude=-110., altitude=5.),
        }
        for kind, measurement in values.items():
            with self.subTest(kind=kind), TemporaryDirectory() as directory:
                actor = Mock(type_id=kind, id=15, attributes={'noise_seed': '9'})
                sensor = SENSOR_WRITERS[kind](7, 'reading', directory, Mock(), actor)
                root = Path(directory)
                for frame in (9, 10):
                    clock = dict(frame=frame, timestamp=frame * .05)
                    result = sensor.save_to_disk_impl(root, SimpleNamespace(**clock, **measurement))
                    self.assertTrue(result['success'])
                    self.assertEqual(result['file'], PRIMARY_TABLES[kind])
                    sensor._first_frame = False
                meta = json.loads((root / 'sensor_metadata.json').read_bytes())
                self.assertEqual(meta['attributes'], actor.attributes)
                with (root / meta['file_name']).open(newline='') as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(list(rows[0]), list(meta['data_fields']))
                self.assertEqual([r['frame'] for r in rows], ['9', '10'])
                for row in rows:
                    index = dict(frame=row['frame'], timestamp=row['timestamp'], reading_file=meta['file_name'])
                    validate_observation(kind, root, index, 'reading', aggregate=row)

    def test_verify_in_isolated_deployment_without_simulator_tests_or_viewer(self):
        fixture = test_verify_recording.VerifyRecordingTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        with TemporaryDirectory() as directory:
            deploy = Path(directory)
            for package in ('config', 'core'):
                shutil.copytree(ROOT / package, deploy / package, ignore=shutil.ignore_patterns('__pycache__'))
            script = """
import json, sys
sys.path.insert(0, sys.argv[1])
for module in ('tools', 'tests', 'carla', 'open3d', 'recorder', 'batch', 'data_recorder'):
    sys.modules[module] = None
from core.verification import verify_recording
print(json.dumps(verify_recording(sys.argv[2])))
"""
            result = subprocess.run([sys.executable, '-I', '-c', script, deploy, fixture.root],
                                    capture_output=True, cwd=directory, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertTrue(report['passed'], report['error'])
        self.assertEqual(report['verified_frame_groups'], 2)

    def test_scheduler_and_session_import_without_cli_or_test_side_effects(self):
        script = """
import sys
sys.path.insert(0, sys.argv[1])
for module in ('tools', 'tests', 'data_recorder', 'open3d'):
    sys.modules[module] = None
from batch import BatchOptions, batch_status, run_batch
from config.capture import RecorderOptions as SharedOptions
assert 'recorder' not in sys.modules and 'carla' not in sys.modules
from recorder.session import DataRecorder, RecorderOptions
assert RecorderOptions is SharedOptions
"""
        result = subprocess.run([sys.executable, '-I', '-c', script, ROOT],
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, '')
