"""Offline tests for ray-traced lens calibration, indexed triplets and per-stream validation."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from config.sensor_catalog import (
    RT_DISTANCE, RT_DISTANCE_FORMAT, RT_DISTANCE_NPY_FORMAT, RT_INSTANCE, RT_INSTANCE_FORMAT, RT_RGB,
)
from core.recording_index import LabelFrames
from core.recording_reader import RecordingReader
from core.rt_distance import write_distance
from core.rt_lens import RTLens
from core.verification import validate_observation
from tests.test_recording_reader import table


class RTLensReaderTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.actor = self.root / 'ego'
        self.actor.mkdir()
        self.types = dict(rgb=RT_RGB, distance=RT_DISTANCE, labels=RT_INSTANCE)
        sensors = [dict(name=k, type=v, spawn_point={}) for k, v in self.types.items()]
        vehicle = dict(name='ego', type='vehicle.tesla.model3', spawn_point=0, sensors=sensors)
        config = dict(actors=[vehicle], recording=dict(map='Town02_Opt', frame_total=1, frame_step=1),
                      world_settings=dict(synchronous_mode=True, fixed_delta_seconds=.05,
                                          substepping=True, max_substeps=10, max_substep_delta_time=.01))
        source = json.dumps(config).encode()
        (self.root / 'capture.yaml').write_bytes(source)
        manifest = dict(client_version='1.0', server_version='1.0', status='complete', total_frames=1,
                        complete_frame_groups=1, last_complete_frame=71, map='Town02_Opt', frame_step=1,
                        config_sha256=hashlib.sha256(source).hexdigest(), requested_world_steps=1,
                        actors={'ego': {'type': vehicle['type']}},
                        sensors={k: dict(parent='ego', type=v) for k, v in self.types.items()},
                        sensor_observations={f'ego/{k}': 1 for k in self.types})
        (self.root / 'dataset_info.json').write_text(json.dumps(manifest))
        clock = dict(frame=71, timestamp=3.55)
        self.index = dict(clock, rgb_file='0000000071.png', distance_file='0000000071.npy',
                          labels_file='0000000071.png')
        table(self.root / 'master_index.csv', [clock])
        table(self.actor / 'sensor_index.csv', [self.index])
        table(self.actor / 'vehicle_status.csv', [clock])
        mount = dict(x=1., y=0., z=1.8, roll=-90., pitch=0., yaw=-90.)
        for name, kind in self.types.items():
            folder = self.actor / name
            folder.mkdir()
            table(folder / 'poses.csv', [dict(clock, **mount)])
            attrs = dict(image_size_x='2', image_size_y='1', camera_model='kannala_brandt',
                         distortion_coeffs='.03,.001,0,0', theta_max_deg='85', fov='170', lut='',
                         fx='.5', fy='0', cx='.5', cy='.5', samples_per_pixel='1', enable_denoiser='false')
            info = dict(width=2, height=1, camera_model='kannala_brandt', distortion_coeffs=[.03, .001, 0, 0],
                        theta_max_deg=85., fov=170., lut='', intrinsics_source='explicit',
                        fx_normalized=.5, fy_normalized=0., cx_normalized=.5, cy_normalized=.5,
                        fx=1., fy=1., cx=1., cy=.5)
            metadata = dict(sensor_id=name, sensor_type=kind, parent_actor='ego',
                            pose_axes='x_right_y_down_z_forward', transform=dict(relative_to_parent=mount),
                            carla_blueprint=dict(type=kind, attributes=attrs), camera_info=info,
                            data_format={RT_DISTANCE: RT_DISTANCE_NPY_FORMAT, RT_INSTANCE: RT_INSTANCE_FORMAT,
                                         RT_RGB: dict(file_format='png', encoding='bgra8')}[kind])
            self.save_metadata(name, metadata)
        self.distance_path = self.actor / 'distance' / self.index['distance_file']
        np.save(self.distance_path, np.array([[7.125, 100000.]], np.float32))
        self.label_path = self.actor / 'labels' / self.index['labels_file']
        cv2.imwrite(str(self.label_path), np.array([[[0xab, 0xcd, 14, 255], [255, 255, 11, 255]]], np.uint8))
        cv2.imwrite(str(self.actor / 'rgb' / self.index['rgb_file']), np.array([[[5, 3, 2, 255]] * 2], np.uint8))
        self.reader = RecordingReader(self.root)

    def save_metadata(self, name, metadata):
        folder = self.actor / name
        (folder / 'sensor_metadata.json').write_text(json.dumps(metadata))
        table(folder / 'camera_info.csv', [metadata['camera_info']])

    def validate(self, name):
        validate_observation(self.types[name], self.actor / name, self.index, name)

    def lens(self):
        return RTLens(self.reader, 'ego', 'rgb', 'distance', 'labels')

    def use_compressed_distance(self):
        data = np.load(self.distance_path, allow_pickle=False)
        self.distance_path = self.distance_path.with_suffix('.zst')
        digest = write_distance(self.distance_path, data)
        meta = self.reader.calibration('ego', 'distance')
        meta['data_format'] = RT_DISTANCE_FORMAT
        self.save_metadata('distance', meta)
        self.index.update(distance_file=self.distance_path.name, distance_raw_sha256=digest)
        table(self.actor / 'sensor_index.csv', [self.index])
        return data

    def test_compressed_distance_matches_raw_bytes_in_triplet(self):
        data = self.use_compressed_distance()
        self.validate('distance')
        sample = self.reader.read(71, 'ego', world=False)
        self.assertEqual(sample.observations['distance'].raw_sha256, hashlib.sha256(data).hexdigest())
        frame = self.lens().read(sample.observations)
        self.assertEqual(frame.distance_m.tobytes(), data.tobytes())
        np.testing.assert_array_equal(frame.valid, ~frame.sky)

    def assert_digest_error(self):
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            self.validate('distance')
        sample = self.reader.read(71, 'ego', world=False)
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            self.lens().read(sample.observations)

    def test_compressed_distance_requires_matching_source_digest(self):
        self.use_compressed_distance()
        for digest in (None, '', '0' * 64):
            with self.subTest(digest=digest):
                if digest is None:
                    del self.index['distance_raw_sha256']
                else:
                    self.index['distance_raw_sha256'] = digest
                table(self.actor / 'sensor_index.csv', [self.index])
                self.assert_digest_error()

    def test_rejects_valid_compressed_payload_from_another_frame(self):
        self.use_compressed_distance()
        other = self.distance_path.with_name('0000000072.zst')
        write_distance(other, np.array([[8.125, 100000.]], np.float32))
        other.replace(self.distance_path)
        self.assert_digest_error()

    def test_rejects_distance_metadata_and_suffix_disagreement(self):
        self.use_compressed_distance()
        for suffix, wrong_format in (('npy', RT_DISTANCE_FORMAT), ('zst', RT_DISTANCE_NPY_FORMAT)):
            with self.subTest(suffix=suffix):
                meta = self.reader.calibration('ego', 'distance')
                meta['data_format'] = wrong_format
                self.save_metadata('distance', meta)
                self.index['distance_file'] = f'0000000071.{suffix}'
                table(self.actor / 'sensor_index.csv', [self.index])
                with self.assertRaises(ValueError):
                    self.validate('distance')
                sample = self.reader.read(71, 'ego', world=False)
                with self.assertRaises(ValueError):
                    self.lens().read(sample.observations)

    def test_independent_validation_and_joint_read(self):
        for name in self.types:
            self.validate(name)
        lens = self.lens()
        sample = self.reader.read(71, 'ego', lens.names, world=False)
        frame = lens.read(sample.observations)
        self.assertEqual(frame.frame, 71)
        self.assertEqual(frame.timestamp, 3.55)
        self.assertEqual(frame.rgb[0, 0].tolist(), [2, 3, 5])
        self.assertEqual(frame.distance_m.dtype, np.float32)
        self.assertEqual(frame.distance_m.tolist(), [[7.125, 100000.]])
        self.assertEqual(frame.valid.tolist(), [[True, False]])
        self.assertEqual(frame.sky.tolist(), [[False, True]])
        self.assertEqual(frame.instance.dtype, np.uint16)
        self.assertEqual(frame.instance.tolist(), [[0xabcd, 65535]])
        self.assertEqual(frame.semantic.tolist(), [[14, 11]])
        tags, ids = LabelFrames(self.root, 'ego', ['labels']).instance_mask(71, 'labels')
        np.testing.assert_array_equal(tags, frame.semantic)
        np.testing.assert_array_equal(ids, frame.instance)

    def test_rejects_malformed_distances(self):
        for data in (np.zeros((2, 1), np.float32), np.zeros((1, 2), np.float16),
                     *(np.array([[1., v]], np.float32) for v in (-.1, 100001., np.nan, np.inf))):
            np.save(self.distance_path, data)
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, 'distance'):
                self.validate('distance')
        self.distance_path.write_bytes(b'truncated')
        with self.assertRaisesRegex(ValueError, 'distance'):
            self.validate('distance')

    def test_rejects_wrong_instance_bytes_and_encoding(self):
        for data in (np.zeros((1, 2, 3), np.uint8), np.full((1, 2, 4), 255, np.uint8)):
            cv2.imwrite(str(self.label_path), data)
            with self.assertRaises(ValueError):
                self.validate('labels')
        meta = self.reader.calibration('ego', 'labels')
        meta['data_format'].update(instance_low_byte='B', instance_high_byte='G')
        self.save_metadata('labels', meta)
        with self.assertRaisesRegex(ValueError, 'data format'):
            self.validate('labels')

    def test_rejects_different_lens_even_when_individually_valid(self):
        meta = self.reader.calibration('ego', 'distance')
        meta['camera_info']['theta_max_deg'] = 82.
        self.save_metadata('distance', meta)
        with self.assertRaisesRegex(ValueError, 'theta_max_deg'):
            self.validate('distance')
        meta['carla_blueprint']['attributes']['theta_max_deg'] = '82'
        self.save_metadata('distance', meta)
        self.validate('distance')
        with self.assertRaisesRegex(ValueError, 'intrinsics'):
            self.lens()

    def test_fov_calibration_and_wrong_optical_axes(self):
        for name in self.types:
            meta = self.reader.calibration('ego', name)
            meta['carla_blueprint']['attributes']['fx'] = '0'
            info = meta['camera_info']
            info.update(fx_normalized=0., intrinsics_source='fov')
            for key in ('fx', 'fy', 'cx', 'cy'):
                info.pop(key)
            self.save_metadata(name, meta)
        self.assertEqual(self.lens().camera_info['intrinsics_source'], 'fov')
        meta = self.reader.calibration('ego', 'rgb')
        meta['pose_axes'] = 'body'
        self.save_metadata('rgb', meta)
        with self.assertRaisesRegex(ValueError, 'optical pose'):
            self.lens()

    def test_rejects_mount_and_per_frame_pose_or_clock_mismatch(self):
        lens = self.lens()
        for key, value in [('frame', 72), ('timestamp', 3.6), ('x', 1.002), ('yaw', -89.99)]:
            observations = self.reader.read(71, 'ego', world=False).observations
            observations['distance'].pose[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'frame 71'):
                lens.read(observations)
        meta = self.reader.calibration('ego', 'labels')
        meta['transform']['relative_to_parent']['z'] += .02
        self.save_metadata('labels', meta)
        with self.assertRaisesRegex(ValueError, 'mount'):
            self.lens()
