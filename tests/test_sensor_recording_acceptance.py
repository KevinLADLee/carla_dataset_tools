"""Cross-file corruption cases that per-sensor decoders alone cannot detect."""
from contextlib import redirect_stderr, redirect_stdout
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from tests.test_sensor_data_format import main as check_data_format
from tests.validate_sensor_recording import validate_recording


class TestRecordingAcceptance(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rig = self.root / 'reference'
        self.sensor = self.rig / 'imu'
        self.sensor.mkdir(parents=True)
        self.frames = [(14, 1.0), (16, 1.1)]
        self.recording = {'map': 'Town01_Opt', 'frame_total': 3, 'frame_step': 2}
        self.config = {
            'recording': self.recording,
            'world_settings': {'fixed_delta_seconds': 0.05, 'synchronous_mode': True, 'substepping': True,
                               'max_substeps': 10, 'max_substep_delta_time': 0.01},
            'traffic_lights': {'red_time': 5, 'green_time': 5, 'yellow_time': 1},
            'actors': [{'name': 'reference', 'type': 'infrastructure', 'spawn_point': {}, 'sensors': [
                {'name': 'imu', 'type': 'sensor.other.imu', 'spawn_point': {}, 'noise_seed': 8}]}],
        }
        archive = json.dumps(self.config).encode()
        (self.root / 'capture.yaml').write_bytes(archive)
        self.manifest = dict(status='complete', failure_reason=None, server_version='1.0', client_version='1.0',
                             map='Town01_Opt', total_frames=2, complete_frame_groups=2, last_complete_frame=16,
                             requested_world_steps=3, frame_step=2, config_source='file', config_file='capture.yaml',
                             config_sha256=hashlib.sha256(archive).hexdigest(),
                             vehicles={'requested': 0, 'spawned': 0}, background_vehicles={'requested': 0, 'spawned': 0},
                             actors={'reference': {'type': 'infrastructure'}},
                             sensors={'imu': {'parent': 'reference', 'type': 'sensor.other.imu'}},
                             sensor_observations={'reference/imu': 2})
        self.write_manifest()
        (self.sensor / 'sensor_metadata.json').write_text(json.dumps({
            'sensor_type': 'sensor.other.imu', 'sensor_id': 'imu', 'attributes': {'noise_seed': '8'}}))
        self.table(self.root / 'master_index.csv', [], [])
        self.table(self.rig / 'sensor_index.csv', ['imu_file'], ['imu_data.csv'])
        self.table(self.sensor / 'poses.csv', ['x', 'y', 'z', 'roll', 'pitch', 'yaw'], [0] * 6)
        self.table(self.sensor / 'imu_data.csv', ['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z', 'compass'],
                   [0, 0, 9.81, 0, 0, 0, 0])

    def write_manifest(self):
        (self.root / 'dataset_info.json').write_text(json.dumps(self.manifest))

    def table(self, path, extra_fields, values):
        with path.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['frame', 'timestamp', *extra_fields])
            writer.writerows([frame, timestamp, *values] for frame, timestamp in self.frames)

    def validate(self):
        return validate_recording(self.root, self.config)

    def test_complete_subsampled_record_and_profile_override(self):
        self.assertEqual(self.validate(), {'sensor.other.imu': 2})
        self.manifest.update(config_source='profile', map='Town02_Opt', config_overrides={'recording.map': 'Town02_Opt'})
        self.write_manifest()
        self.assertEqual(self.validate(), {'sensor.other.imu': 2})

    def test_rejects_changed_archive_even_with_valid_data(self):
        (self.root / 'capture.yaml').write_bytes(b'another configuration')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            self.validate()

    def test_rejects_fictitious_counts(self):
        self.manifest['sensor_observations']['reference/imu'] = 3
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, 'observation counts'):
            self.validate()

    def test_rejects_unindexed_aggregate_row(self):
        with (self.sensor / 'imu_data.csv').open('a') as stream:
            stream.write('18,1.2,0,0,9.81,0,0,0,0\n')
        with self.assertRaisesRegex(ValueError, 'imu_data.csv'):
            self.validate()

    def test_rejects_duplicated_aggregate_field_before_dict_conversion(self):
        path = self.sensor / 'imu_data.csv'
        rows = path.read_text().splitlines()
        path.write_text('\n'.join([rows[0] + ',compass', *(row + ',0' for row in rows[1:])]))
        with self.assertRaisesRegex(ValueError, 'imu_data.csv.*duplicate'):
            self.validate()

    def test_rejects_pose_clock_drift(self):
        self.frames[1] = (16, 1.1001)
        self.table(self.sensor / 'poses.csv', ['x', 'y', 'z', 'roll', 'pitch', 'yaw'], [0] * 6)
        with self.assertRaisesRegex(ValueError, 'frame 16, timestamp'):
            self.validate()

    def test_format_cli_checks_only_selected_batch_runs_and_reports_corruption(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()) as output:
            batch = Path(directory) / 'raw_data' / 'batches' / 'sample'
            run = shutil.copytree(self.root, batch / 'selected')
            rejected = shutil.copytree(self.root, batch / 'rejected')
            (rejected / 'reference/imu/imu_data.csv').unlink()
            (batch / 'batch_acceptance.json').write_text(json.dumps({
                'status': 'passed', 'segments': [{'recording': 'selected'}],
            }))
            self.assertEqual(check_data_format(['--data-dir', directory, '-v']), 0)
            self.assertIn('sensor.other.imu: 2', output.getvalue())
            self.assertNotIn('rejected', output.getvalue())
            (run / 'reference/imu/imu_data.csv').unlink()
            with redirect_stderr(io.StringIO()) as errors:
                self.assertEqual(check_data_format(['--data-dir', str(run)]), 1)
            self.assertIn('imu_data.csv', errors.getvalue())


if __name__ == '__main__':
    unittest.main()
