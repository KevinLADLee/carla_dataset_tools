"""Streaming reads at clock, sensor, and checkpoint boundaries."""
import csv
import hashlib
import json
from pathlib import Path
import pickle
import tempfile
import unittest

from config.config_manager import ConfigManager
from core.recording_reader import RecordingReader
from core.types import ObjectLabel


def table(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


class RecordingReaderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rig = self.root / 'ego'
        self.world = self.root / 'others.world_0'
        self.world.mkdir()
        config = ConfigManager().load_config(Path(__file__).parents[1] / 'config/profiles/simple.yaml')
        config['recording'].update(frame_total=5, frame_step=2)
        actor = config['actors'][0]
        kinds = dict(front='sensor.camera.rgb', imu='sensor.other.imu', sem='sensor.camera.semantic_segmentation')
        actor.update(name='ego', sensors=[dict(name=k, type=v, spawn_point={}) for k, v in kinds.items()])
        source = json.dumps(config).encode()
        (self.root / 'capture.yaml').write_bytes(source)
        self.meta = dict(client_version='1.0', server_version='1.0', status='complete', total_frames=3,
                         complete_frame_groups=3, last_complete_frame=104, map=config['recording']['map'],
                         config_sha256=hashlib.sha256(source).hexdigest(), frame_step=2, requested_world_steps=5,
                         actors={'ego': {'type': actor['type']}},
                         sensors={k: dict(parent='ego', type=v) for k, v in kinds.items()},
                         sensor_observations={f'ego/{k}': 3 for k in kinds})
        self.publish()
        self.clock = [dict(frame=f, timestamp=t) for f, t in ((100, 1.0), (102, 1.1), (104, 1.2))]
        self.poses = [dict(r, x=1, y=2, z=3, roll=0, pitch=0, yaw=90) for r in self.clock]
        table(self.root / 'master_index.csv', self.clock)
        for name, kind in kinds.items():
            folder = self.rig / name
            folder.mkdir(parents=True)
            (folder / 'sensor_metadata.json').write_text(json.dumps(dict(
                sensor_type=kind, sensor_id=name, parent_actor='ego', camera_info={'fx': 10})))
            table(folder / 'poses.csv', self.poses)
        (self.rig / 'vehicle_metadata.json').write_text(json.dumps(dict(vehicle_name='ego', carla_actor_id=17)))
        table(self.rig / 'vehicle_status.csv', [dict(r, brake=.1) for r in self.clock])
        table(self.rig / 'imu/imu_data.csv', [dict(r, acc_x=i) for i, r in enumerate(self.clock)])
        self.index = []
        world = []
        (self.rig / 'sem/raw').mkdir()
        for r in self.clock:
            f = r['frame']
            image = f'{f:010}.png'
            for name in ('front', 'sem', 'sem/raw'):
                (self.rig / name / image).touch()
            self.index.append(dict(r, front_file=image, sem_file=image, sem_raw_file='raw/' + image,
                                   imu_file='imu_data.csv'))
            label = ObjectLabel(**r, label_type='vehicle', carla_id=17, transform=None, bounding_box=None)
            filename = f'{f:010}.pkl'
            (self.world / filename).write_bytes(pickle.dumps([label]))
            world.append(dict(r, pkl_file=filename, object_count=1))
        table(self.rig / 'sensor_index.csv', self.index)
        table(self.world / 'objects_index.csv', world)

    def publish(self):
        (self.root / 'dataset_info.json').write_text(json.dumps(self.meta))

    def test_absolute_frames_time_window_and_joined_streams(self):
        reader = RecordingReader(self.root)
        self.assertEqual(reader.calibration('ego', 'front')['camera_info']['fx'], 10)
        selected = list(reader.frames('ego', ['front', 'imu'], first_frame=102, start_time=1, end_time=1.1))
        self.assertEqual([r.frame for r in selected], [102])
        sample = selected[0]
        self.assertEqual(sample.vehicle_status['brake'], '0.1')
        self.assertEqual(sample.objects[0].carla_id, reader.actor_metadata('ego')['carla_actor_id'])
        self.assertEqual(sample.observations['imu'].data['acc_x'], '1')
        self.assertEqual(sample.observations['front'].pose['yaw'], '90')
        self.assertEqual(sample.observations['front'].path, self.rig / 'front/0000000102.png')
        self.assertNotIn('sem', sample.observations)
        self.assertEqual(reader.read(104, 'ego', 'sem').observations['sem'].raw_path,
                         self.rig / 'sem/raw/0000000104.png')
        with self.assertRaisesRegex(KeyError, '101'):
            reader.read(101, 'ego')

    def test_checkpoint_excludes_torn_unpublished_suffix(self):
        files = {}
        for path in self.root.rglob('*.csv'):
            prefix = b''.join(path.read_bytes().splitlines(keepends=True)[:3])
            if path.name.endswith('_index.csv'):
                files[str(path.relative_to(self.root))] = dict(bytes=len(prefix), sha256=hashlib.sha256(prefix).hexdigest())
            path.write_bytes(prefix + b'104,\xff')
        self.meta.update(index_checkpoint=dict(version=1, files=files, segments=1, segment_frames=2,
                                               last_segment_groups=2, last_segment_first_frame=100),
                         last_complete_frame=102,
                         complete_frame_groups=2, total_frames=2)
        for k in self.meta['sensor_observations']:
            self.meta['sensor_observations'][k] = 2
        for state in ('partial', 'running'):
            self.meta.update(status=state)
            self.publish()
            with self.assertRaisesRegex(ValueError, state):
                RecordingReader(self.root)
            reader = RecordingReader(self.root, allow_partial=True)
            self.assertEqual([f.frame for f in reader.frames('ego')], [100, 102])
            self.assertEqual([g.actors['ego'].sensor_index['frame'] for g in reader.frame_groups()], ['100', '102'])
            with self.assertRaisesRegex(KeyError, '104'):
                reader.read(104, 'ego')
        master = self.root / 'master_index.csv'
        master.write_bytes(master.read_bytes().replace(b'102', b'103'))
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            RecordingReader(self.root, allow_partial=True)

    def test_complete_scan_rejects_extra_pose_but_window_can_end_earlier(self):
        table(self.rig / 'front/poses.csv', self.poses + [self.poses[-1]])
        reader = RecordingReader(self.root)
        self.assertEqual([f.frame for f in reader.frames('ego', last_frame=102)], [100, 102])
        with self.assertRaisesRegex(ValueError, 'poses.csv.*unexpected row after frame 104'):
            list(reader.frames('ego'))

    def test_missing_measurement_reported_at_affected_sensor_and_frame(self):
        (self.rig / 'front/0000000102.png').unlink()
        reader = RecordingReader(self.root)
        # Payloads outside the selection need not be available.
        self.assertEqual(reader.read(104, 'ego').frame, 104)
        self.assertEqual(reader.read(102, 'ego', 'imu', world=False).objects, [])
        with self.assertRaisesRegex(ValueError, 'ego/front at frame 102'):
            list(reader.frames('ego'))

    def test_wrong_frame_timestamp_and_raw_file(self):
        table(self.rig / 'imu/imu_data.csv', self.clock[::2])
        reader = RecordingReader(self.root)
        with self.assertRaisesRegex(ValueError, 'imu_data.csv at frame 102'):
            list(reader.frames('ego', 'imu'))
        self.poses[1]['timestamp'] += .001
        table(self.rig / 'front/poses.csv', self.poses)
        with self.assertRaisesRegex(ValueError, 'front/poses.csv at frame 102'):
            reader.read(102, 'ego', 'front')
        self.index[1]['sem_raw_file'] = self.index[2]['sem_raw_file']
        table(self.rig / 'sensor_index.csv', self.index)
        with self.assertRaisesRegex(ValueError, 'ego/sem raw at frame 102'):
            reader.read(102, 'ego', 'sem')

    def test_wrong_world_pickle_does_not_alias_neighbour(self):
        (self.world / '0000000102.pkl').write_bytes((self.world / '0000000104.pkl').read_bytes())
        with self.assertRaisesRegex(ValueError, 'at frame 102'):
            RecordingReader(self.root).read(102, 'ego')

    def test_short_master_or_wrong_manifest_cannot_silently_reduce_output(self):
        table(self.root / 'master_index.csv', self.clock[:2])
        with self.assertRaisesRegex(ValueError, 'master_index.csv at frame 104'):
            list(RecordingReader(self.root).frames('ego'))
        self.meta.update(complete_frame_groups=2)
        self.publish()
        with self.assertRaisesRegex(ValueError, 'committed frame count'):
            RecordingReader(self.root)
