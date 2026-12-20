"""Cross-instance negative controls with matching YAML, frame IDs, timestamps and payload shapes."""
import csv
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
from plyfile import PlyData

from core.batch_plan import open_plan
from core.frame_sources import SOURCE_INDEX, batch_token, validate_instances
from core.recording_index import discover_recordings
from recorder.index_manager import IndexManager
from tests import test_verify_recording
from tools.verify_recording import segment_summary, verify_batch, verify_recording


class FrameSourceTests(unittest.TestCase):
    def setUp(self):
        # Use the existing two-group fixture, including the aggregate GNSS rows.
        fixture = test_verify_recording.VerifyRecordingTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.plan = open_plan(self.root, [fixture.request, fixture.request])
        self.servers = [dict(host='127.0.0.1', port=port, tm_port=port + 3) for port in (3650, 3660)]
        self.runs, self.segments = [], []
        for i, job in enumerate(self.plan['jobs']):
            run = (self.root / job['config']).parent / 'attempt-001' / 'record_same_name'
            shutil.copytree(fixture.root, run, ignore=shutil.ignore_patterns(
                'master_index.csv', 'objects_index.csv', 'sensor_index.csv', 'dataset_info.json'))
            self.runs.append(run)
            cfg = json.loads(fixture.request.read_bytes())
            manager = IndexManager(str(run), cfg)
            endpoint = dict(self.servers[i], token=batch_token(self.plan, job['job_id'], 1))
            manager.publish_run(
                status='running', run_id=run.name, config_file='capture.yaml', traffic_seed=42,
                config_source='file', config_sha256=job['config_sha256'], requested_world_steps=3,
                client_version='1.0', server_version='1.0', vehicles=fixture.meta['vehicles'],
                background_vehicles=fixture.meta['background_vehicles'], capture_endpoint=endpoint,
                actual_tm_port=endpoint['tm_port'], actual_map=job['map'], actual_weather=job['weather'],
                weather_parameters=dict(precipitation=100.0), world_id=91 + i)
            for frame, stamp in ((10, 1.0), (12, 1.1)):
                stem = f'{frame:010d}'
                rig = run / 'ego_vehicle'
                if i == 1:
                    cv2.imwrite(str(rig / 'rgb_front' / f'{stem}.png'), np.full((2, 4, 4), 42, np.uint8))
                    ply = rig / 'lidar_roof' / f'{stem}.ply'
                    cloud = PlyData.read(ply, mmap=False)
                    cloud['vertex']['x'][0] = 42.0
                    cloud.write(ply)
                sensors = dict(rgb_front=dict(file=f'{stem}.png'), lidar_roof=dict(file=f'{stem}.ply', points_count=1),
                               gps=dict(file='gnss_data.csv'))
                manager.collect_frame_info(frame, stamp, {
                    'ego_vehicle': dict(type='vehicle', sensors=sensors),
                    'others.world': dict(type='world', file=f'{stem}.pkl', objects_count=1, vehicle_count=1),
                })
            manager.publish_run(status='complete')
            report = verify_recording(run)
            self.assertTrue(report['passed'], report)
            summary = segment_summary(report)
            self.segments.append(dict(summary, recording=run.relative_to(self.root).as_posix(),
                                      job_id=job['job_id'], attempt=1))
        self.publish()

    def publish(self, **updates):
        record = dict(format='capture-batch-v1', status='passed', plan_sha256=self.plan['plan_sha256'],
                      total_frames=4, segments=self.segments, instances=self.servers)
        (self.root / 'batch_acceptance.json').write_text(json.dumps(record | updates))

    def test_both_instances_can_publish_identical_frame_numbers(self):
        self.assertEqual(discover_recordings(self.root), self.runs)
        report = verify_batch(self.root)
        self.assertTrue(report['passed'], report)
        self.assertEqual(report['verified_frame_groups'], 4)
        self.assertEqual(report['source_frame_groups'], 4)
        self.assertEqual(report['source_files_verified'], 8)
        for segment in report['segments']:
            self.assertEqual(segment['source_frame_groups'], 2)
            self.assertEqual(segment['source_files_verified'], 4)
        for i, run in enumerate(self.runs):
            with (run / SOURCE_INDEX).open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(row['frame']) for row in rows], [10, 12])
            self.assertEqual({row['token'] for row in rows}, {self.segments[i]['capture_endpoint']['token']})

    def test_swapped_valid_sensor_files_fail_at_exact_frame(self):
        for relative in ('ego_vehicle/rgb_front/0000000012.png', 'ego_vehicle/lidar_roof/0000000012.ply'):
            first, second = [path / relative for path in self.runs]
            original = first.read_bytes()
            first.write_bytes(second.read_bytes())
            with self.subTest(sensor=relative):
                report = verify_batch(self.root)
                self.assertFalse(report['passed'])
                bad, good = report['segments']
                self.assertTrue(good['passed'])
                self.assertEqual(bad['last_verified_frame'], 10)
                self.assertIn(f'{relative} at frame 12: source SHA-256 mismatch', bad['error'])
            first.write_bytes(original)

    def test_another_instances_table_or_metadata_is_rejected(self):
        first, second = self.runs
        table = first / SOURCE_INDEX
        original = table.read_bytes()
        table.write_bytes((second / SOURCE_INDEX).read_bytes())
        self.assertIn('checkpoint', verify_recording(first)['error'])
        table.write_bytes(original)
        manifest = first / 'dataset_info.json'
        meta = json.loads(manifest.read_bytes())
        for updates in (dict(capture_endpoint=self.segments[1]['capture_endpoint']),
                        dict(world_id=92), dict(weather_parameters=dict(precipitation=0)),
                        dict(actual_tm_port=3663), dict(actual_map='OtherTown'), dict(actual_weather='ClearNoon')):
            with self.subTest(update=updates):
                manifest.write_text(json.dumps(meta | updates))
                self.assertFalse(verify_recording(first)['passed'])
        del meta['capture_endpoint']
        manifest.write_text(json.dumps(meta))
        self.assertIn('source checkpoint', verify_recording(first)['error'])

    def test_parallel_publication_cannot_change_pool_or_adopt_another_attempt(self):
        a, b = self.segments
        changes = (dict(instances=self.servers[1:]), dict(instances=self.servers[1:] * 2),
                   dict(segments=[a | dict(capture_endpoint=b['capture_endpoint']), b]),
                   dict(segments=[a | dict(frame_sources_sha256=b['frame_sources_sha256']), b]),
                   dict(segments=[a | dict(capture_endpoint=dict(a['capture_endpoint'], token='other')), b]))
        for update in changes:
            with self.subTest(change=update):
                self.publish(**update)
                self.assertFalse(verify_batch(self.root)['passed'])
                with self.assertRaises(ValueError):
                    discover_recordings(self.root)

    def test_replacing_entire_take_with_another_valid_take_is_rejected(self):
        first, second = self.runs
        first.rename(self.root / 'original')
        shutil.copytree(second, first)
        self.assertTrue(verify_recording(first)['passed'])
        report = verify_batch(self.root)
        self.assertFalse(report['passed'])
        self.assertIn('capture_endpoint', report['segments'][0]['error'])
        with self.assertRaisesRegex(ValueError, 'Frame source differs'):
            discover_recordings(self.root)

    def test_uncommitted_tail_is_hidden_only_on_interrupted_attempt(self):
        run = self.runs[0]
        with (run / SOURCE_INDEX).open('ab') as stream:
            stream.write(b'partial append\xff')
        self.assertIn('unexpected tail', verify_recording(run)['error'])
        manifest = run / 'dataset_info.json'
        manifest.write_text(json.dumps(json.loads(manifest.read_bytes()) | dict(status='partial')))
        report = verify_recording(run)
        self.assertEqual(report['verified_frame_groups'], 2)
        self.assertIn('verified committed prefix only', report['error'])

    def test_instance_validation_rejects_collision_with_tm_or_stream(self):
        first, second = self.servers
        for update in (dict(tm_port=3650), dict(port=3652), dict(port=3653, host='localhost'),
                       dict(tm_port=3661), dict(port=0), dict(port=True), dict(host='')):
            with self.subTest(change=update), self.assertRaises(ValueError):
                validate_instances([first, second | update])
