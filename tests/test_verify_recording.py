"""End-to-end offline CLI checks on a tiny, real PNG / PLY / GNSS recording."""

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import pickle
import shutil
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
from plyfile import PlyData, PlyElement

from config.config_manager import ConfigManager
from core.geometry import Location, Rotation, Transform
from core.types import ObjectLabel
from recorder.index_manager import IndexManager
from tests.test_recording_reader import table
from tools.verify_recording import main, verify_batch


class VerifyRecordingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.archive = self.root / 'capture.yaml'
        self.request = self.root / 'request.yaml'
        self.manifest = self.root / 'dataset_info.json'
        cfg = ConfigManager().load_config(Path(__file__).parents[1] / 'config/examples/capture.yaml')
        cfg['recording'].update(frame_total=3, frame_step=2, index_segment_frames=1)
        cfg['other_vehicles']['count'] = 0
        sensors = cfg['actors'][0]['sensors']
        sensors[0].update(image_size_x=4, image_size_y=2)
        sensors.append(dict(name='gps', type='sensor.other.gnss', spawn_point={}, sensor_tick=.1))
        source = json.dumps(cfg).encode()
        self.request.write_bytes(source)
        self.archive.write_bytes(source)
        manager = IndexManager(str(self.root), cfg)
        manager.publish_run(status='running', failure_reason=None, run_id='tiny', traffic_seed=42,
                            config_file=self.archive.name, config_source='file',
                            config_sha256=hashlib.sha256(source).hexdigest(),
                            client_version='1.0', server_version='1.0', requested_world_steps=3,
                            vehicles=dict(requested=1, spawned=1), background_vehicles=dict(requested=0, spawned=0))
        self.rig = self.root / 'ego_vehicle'
        world = self.root / 'others.world_0'
        world.mkdir()
        self.rig.mkdir()
        (self.rig / 'vehicle_metadata.json').write_text(json.dumps(dict(vehicle_name=self.rig.name, carla_actor_id=7)))
        clock = [dict(frame=10, timestamp=1.), dict(frame=12, timestamp=1.1)]
        poses = [dict(row, x=0, y=0, z=0, roll=0, pitch=0, yaw=0) for row in clock]
        table(self.rig / 'vehicle_status.csv', poses)
        for sensor in sensors:
            directory = self.rig / sensor['name']
            directory.mkdir()
            info = dict(sensor_id=directory.name, sensor_type=sensor['type'], carla_blueprint=dict(attributes=sensor))
            if directory.name == 'rgb_front':
                info['camera_info'] = dict(width=4, height=2, fx=2, fy=2, cx=2, cy=1)
                info['transform'] = dict(relative_to_parent={key: 0 for key in ('x', 'y', 'z', 'roll', 'pitch', 'yaw')})
                table(directory / 'camera_info.csv', [info['camera_info']])
            (directory / 'sensor_metadata.json').write_text(json.dumps(info))
            table(directory / 'poses.csv', poses)
        table(self.rig / 'gps/gnss_data.csv', [dict(r, latitude=45, longitude=90, altitude=20) for r in clock])
        points = np.zeros(1, dtype=[(k, 'f4') for k in ('x', 'y', 'z', 'intensity')])
        for row in clock:
            stem = f"{row['frame']:010d}"
            image, ply, snapshot = stem + '.png', stem + '.ply', stem + '.pkl'
            cv2.imwrite(str(self.rig / 'rgb_front' / image), np.zeros((2, 4, 4), np.uint8))
            PlyData([PlyElement.describe(points, 'vertex')]).write(self.rig / 'lidar_roof' / ply)
            obj = ObjectLabel(**row, label_type='vehicle', carla_id=7, bounding_box=None,
                              transform=Transform(Location(0, 0, 0), Rotation()))
            (world / snapshot).write_bytes(pickle.dumps([obj]))
            files = dict(rgb_front=dict(file=image), lidar_roof=dict(file=ply, points_count=1),
                         gps=dict(file='gnss_data.csv'))
            manager.collect_frame_info(row['frame'], row['timestamp'], {
                self.rig.name: dict(type='vehicle', sensors=files),
                'others.world': dict(type='world', file=snapshot, objects_count=1, vehicle_count=1),
            })
        self.meta = manager.publish_run(status='complete')

    def verify(self, *, passed=False):
        with redirect_stdout(io.StringIO()) as out:
            code = main([str(self.root), '--config', str(self.request)])
        result = json.loads(out.getvalue())
        self.assertEqual(result['passed'], passed, result)
        self.assertEqual(code, 0 if passed else 1)
        return result

    def test_complete_mixed_rates_report_decoded_counts(self):
        report = self.verify(passed=True)
        self.assertEqual(report['requested_frame_groups'], 2)
        self.assertEqual(report['verified_frame_groups'], 2)
        self.assertEqual(report['last_verified_frame'], 12)
        self.assertEqual(report['sensor_observations'], {
            'ego_vehicle/rgb_front': 2, 'ego_vehicle/lidar_roof': 2, 'ego_vehicle/gps': 2,
        })

    def test_batch_selects_only_published_takes_and_checks_each_summary(self):
        root = self.root / 'batch'
        root.mkdir()
        (root / 'interrupted').mkdir()
        (root / 'interrupted/dataset_info.json').write_text('{"status":"partial"}')
        for folder in ('first', 'second'):
            shutil.copytree(self.root, root / folder, ignore=shutil.ignore_patterns('batch'))
        spec = dict(recording='first', seed=42, config_sha256=self.meta['config_sha256'],
                    frames=2, first_frame=10, last_frame=12,
                    decoded={'sensor.camera.rgb': 2, 'sensor.lidar.ray_cast': 2, 'sensor.other.gnss': 2})
        manifest = root / 'batch_acceptance.json'

        def save(**updates):
            meta = dict(status='passed', total_frames=4, segments=[spec, dict(spec, recording='second')])
            manifest.write_text(json.dumps(meta | updates))

        save()
        with redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(main([str(root), '--batch']), 0)
        report = json.loads(stdout.getvalue())
        self.assertEqual(report['verified_frame_groups'], 4)
        self.assertEqual(report['decoded']['sensor.camera.rgb'], 4)
        self.assertEqual(len(report['segments']), 2)
        save(segments=[spec, spec])
        self.assertIn('Duplicate recording', verify_batch(root)['error'])
        save(segments=[dict(spec, recording='../first')])
        self.assertIn('Invalid indexed path', verify_batch(root)['error'])
        save(total_frames=5)
        self.assertIn('total_frames', verify_batch(root)['error'])
        for bad in ({'seed': 0}, {'frames': 4}, {'config_sha256': 'wrong'}, {'last_frame': 13}, {'decoded': {}}):
            save(segments=[dict(spec, **bad)], total_frames=2)
            result = verify_batch(root)
            self.assertFalse(result['passed'])
            self.assertIn(next(iter(bad)), result['segments'][0]['error'])
        save()
        (root / 'first/dataset_info.json').unlink()
        result = verify_batch(root)
        self.assertFalse(result['passed'])
        self.assertEqual([s['passed'] for s in result['segments']], [False, True])

    def test_request_and_archive_hashes_are_both_checked(self):
        source = self.request.read_bytes()
        self.request.write_bytes(source + b'\n')
        self.assertIn('requested YAML hash', self.verify()['error'])
        self.request.write_bytes(source)
        self.archive.write_bytes(source + b'\n')
        self.assertIn('archived configuration hash', self.verify()['error'])

    def test_corrupt_image_cloud_or_missing_data_identifies_sensor_and_frame(self):
        for name in ('rgb_front/0000000012.png', 'lidar_roof/0000000012.ply'):
            file = self.rig / name
            original = file.read_bytes()
            with self.subTest(name=name):
                for operation in (lambda: file.write_bytes(b'corrupt'), file.unlink):
                    operation()
                    report = self.verify()
                    self.assertIn(f'{file.parent.name} at frame 12', report['error'])
                    self.assertEqual(report['last_verified_frame'], 10)
                    self.assertEqual(report['status'], 'complete')
                file.write_bytes(original)

    def test_partial_ignores_damaged_uncommitted_aggregate_and_index_tail(self):
        for path in (self.rig / 'gps/gnss_data.csv', self.rig / 'sensor_index.csv'):
            with path.open('ab') as stream:
                stream.write(b'14,\xff')
        for status in ('partial', 'running'):
            self.manifest.write_text(json.dumps(dict(self.meta, status=status, failure_reason='timeout rgb_front')))
            report = self.verify()
            self.assertEqual(report['failure_reason'], 'timeout rgb_front')
            self.assertEqual(report['last_verified_frame'], 12)
            self.assertEqual(report['sensor_observations']['ego_vehicle/gps'], 2)
            self.assertIn('committed prefix', report['error'])

    def test_failed_missing_or_inconsistent_manifest_cannot_pass(self):
        for update, expected in ((dict(vehicles=dict(requested=1, spawned=0)), 'vehicles'),
                                 (dict(traffic_seed=17), 'traffic seed'),
                                 (dict(weather='ClearNoon'), 'Weather'),
                                 (dict(status='failed', failure_reason='unknown map'), 'failed')):
            self.manifest.write_text(json.dumps(dict(self.meta, **update)))
            self.assertIn(expected, self.verify()['error'])
        self.manifest.unlink()
        self.assertIn('dataset_info.json', self.verify()['error'])

    def test_vehicle_position_and_sensor_clock_must_agree(self):
        for path, before, after in (('vehicle_status.csv', '12,1.1,0', '12,1.1,5'),
                                    ('vehicle_status.csv', '12,1.1,0,0,0,0,0,0', '12,1.1,0,0,0,0,0,nan'),
                                    ('rgb_front/poses.csv', '12,1.1,0', '12,1.1,9999'),
                                    ('rgb_front/poses.csv', '12,1.1,0', '12,1.2,0')):
            file = self.rig / path
            original = file.read_text()
            file.write_text(original.replace(before, after))
            self.assertIn('frame 12', self.verify()['error'])
            file.write_text(original)

    def test_first_snapshot_must_have_at_least_the_claimed_vehicles(self):
        config = json.loads(self.request.read_bytes())
        config['other_vehicles']['count'] = 5
        self.request.write_text(json.dumps(config))
        self.archive.write_bytes(self.request.read_bytes())
        self.meta['config_sha256'] = hashlib.sha256(self.request.read_bytes()).hexdigest()
        self.meta['background_vehicles'] = {'requested': 5, 'spawned': 5}
        self.manifest.write_text(json.dumps(self.meta))
        self.assertIn('fewer than 6 vehicles', self.verify()['error'])

    def test_world_only_crossing_requires_the_same_identity_clock_and_pose(self):
        cfg = ConfigManager().load_config(Path(__file__).parents[1] / 'config/profiles/pedestrian_crossing.yaml')
        cfg['recording']['frame_total'] = 1
        cfg['actors'] = []
        person, = cfg['pedestrians']['crossings']
        self.root = self.root / 'world_only'
        world = self.root / 'others.world_0'
        world.mkdir(parents=True)
        self.request.write_text(json.dumps(cfg))
        (self.root / 'capture.yaml').write_bytes(self.request.read_bytes())
        manager = IndexManager(str(self.root), cfg)
        counts = dict(requested=0, spawned=0)
        manager.publish_run(status='running', config_file='capture.yaml', config_source='file',
                            config_sha256=hashlib.sha256(self.request.read_bytes()).hexdigest(),
                            client_version='1.0', server_version='1.0', requested_world_steps=1,
                            vehicles=counts, background_vehicles=counts)
        obj = ObjectLabel(frame=20, timestamp=1., label_type='pedestrian', carla_id=9, bounding_box=None,
                          transform=Transform(Location(1, 2, 3), Rotation()))
        (world / '0000000020.pkl').write_bytes(pickle.dumps([obj]))
        manager.collect_frame_info(20, 1., {'others.world': dict(type='world', file='0000000020.pkl',
                                                                 objects_count=1, pedestrian_count=1)})
        manager.finalize()
        manager.publish_run(status='complete')
        self.assertIn('Pedestrian manifest', self.verify()['error'])
        actors = {person['name']: dict(actor_id=9, controller_id=10, blueprint=person['blueprint'])}
        track = self.root / 'pedestrian_tracks.csv'
        manager.publish_run(pedestrians=dict(requested=1, actors=actors, trajectory_file=track.name))
        self.assertIn(track.name, self.verify()['error'])
        row = dict(frame=20, timestamp=1., name=person['name'], actor_id=9, x=1, y=2, z=3, roll=0, pitch=0, yaw=0)
        table(track, [row])
        self.assertEqual(self.verify(passed=True)['pedestrian_ids'], {person['name']: 9})
        for diff in ({'actor_id': 12}, {'timestamp': 1.05}, {'x': 1.5}, {'frame': 21}):
            table(track, [row | diff])
            self.assertIn('frame 20', self.verify()['error'])
        table(track, [row, row])
        self.assertIn('after final frame', self.verify()['error'])
        manager.publish_run(status='partial', failure_reason='interrupted')
        self.assertEqual(self.verify()['verified_frame_groups'], 1)

    def test_only_early_rsu_recordings_may_omit_rig_metadata(self):
        config = json.loads(self.request.read_bytes())
        config['actors'][0]['type'] = 'infrastructure'
        self.request.write_text(json.dumps(config))
        self.archive.write_bytes(self.request.read_bytes())
        self.meta['config_sha256'] = hashlib.sha256(self.request.read_bytes()).hexdigest()
        self.meta['actors'][self.rig.name]['type'] = 'infrastructure'
        self.meta['vehicles'] = dict(requested=0, spawned=0)
        self.manifest.write_text(json.dumps(self.meta))
        self.assertIn('infrastructure_metadata.json', self.verify()['error'])
        del self.meta['index_checkpoint']
        self.manifest.write_text(json.dumps(self.meta))
        self.assertIn('RSU metadata', self.verify(passed=True)['warnings'][0])
