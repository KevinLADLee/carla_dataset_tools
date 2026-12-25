"""CARLA 1.0 RT render settings, calibration and lossless writer contracts."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import carla
import cv2
import numpy as np

from config.config_manager import ConfigManager, ConfigValidationError
from config.sensor_catalog import RT_DISTANCE, RT_DISTANCE_FORMAT, RT_INSTANCE, RT_INSTANCE_FORMAT, RT_RGB
from core.instances import instance_ids
from core.rt_distance import read_distance
from recorder.actor_factory import ActorFactory
from recorder.index_manager import IndexManager


class RayTracedWriterTests(unittest.TestCase):
    def setUp(self):
        self.factory = ActorFactory(Mock())
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_geometry_defaults_and_no_rgb_settings(self):
        for kind in (RT_DISTANCE, RT_INSTANCE):
            spec = dict(type=kind, name='geometry', spawn_point={})
            bp = self.factory.blueprint_lib.find.return_value
            bp.reset_mock()
            self.factory.create_sensor_spawn_command(spec, 'ego')
            self.assertEqual(dict(call.args for call in bp.set_attribute.call_args_list),
                             {'samples_per_pixel': '1', 'enable_denoiser': 'False'})
            self.assertNotIn('samples_per_pixel', spec)
            for field, value in (('samples_per_pixel', 64), ('samples_per_pixel', True),
                                 ('enable_denoiser', True), ('post_process_profile', 'AutomotiveHDR')):
                with self.subTest(kind=kind, field=field), self.assertRaisesRegex(ConfigValidationError, field):
                    ConfigManager()._validate_sensors([dict(spec, attributes={field: value})], 0, 'test.yaml')

    def test_manifest_reports_lens_model_for_all_three_streams(self):
        sensors = [dict(type=kind, name=name, fx=.5, camera_model='kannala_brandt')
                   for name, kind in [('rgb', RT_RGB), ('range', RT_DISTANCE), ('inst', RT_INSTANCE)]]
        config = {'actors': [dict(type='vehicle.tesla.model3', name='ego', sensors=sensors)]}
        manifest = IndexManager(str(self.root), config).dataset_metadata
        for spec in sensors:
            entry = manifest['sensors'][spec['name']]
            self.assertEqual(entry['type'], spec['type'])
            self.assertEqual(entry['camera_model'], 'kannala_brandt')
            self.assertNotIn('fov', entry)

    def save(self, name, kind, array):
        attrs = dict(image_size_x='3', image_size_y='2', camera_model='kannala_brandt',
                     fov='160', theta_max_deg='80', distortion_coeffs='.03,.001,0,0',
                     fx='.4', fy='.6', cx='.5', cy='.5', lut='')
        actor = Mock(type_id=kind, id=101, attributes=attrs)
        actor.get_transform.return_value = carla.Transform(carla.Location(1., -2., 3.))
        ego = Mock()
        ego.name = 'ego'
        ego.get_carla_transform.return_value = carla.Transform()
        ego.get_save_dir.return_value = str(self.root)
        writer = self.factory.create_sensor_object(dict(sensor_type=kind, sensor_name=name), actor, ego)
        writer.queue.put(SimpleNamespace(frame=91, timestamp=4.55, transform=actor.get_transform(),
                                         width=3, height=2, raw_data=array.tobytes()))
        result = writer.save_to_disk(91, 4.55)
        folder = self.root / name
        meta = json.loads((folder / 'sensor_metadata.json').read_bytes())
        self.assertEqual(result['camera_info'], meta['camera_info'])
        self.assertEqual(meta['pose_axes'], 'x_right_y_down_z_forward')
        self.assertEqual(meta['sensor_type'], kind)
        if kind == RT_DISTANCE:
            self.assertEqual(result['raw_sha256'], hashlib.sha256(array.tobytes()).hexdigest())
        return folder / result['file'], meta['data_format']

    def test_round_trip_with_sky_and_shared_calibration(self):
        pixels = np.zeros((2, 3, 4), np.uint8)
        pixels[0, 0] = [255, 255, 11, 255]
        pixels[1, 0] = [18, 52, 14, 255]
        self.save('rgb', RT_RGB, pixels)
        inst, meta = self.save('inst', RT_INSTANCE, pixels)
        self.assertEqual(meta, RT_INSTANCE_FORMAT)
        self.assertEqual(inst.name, '0000000091.png')
        decoded = cv2.imread(str(inst), cv2.IMREAD_UNCHANGED)
        np.testing.assert_array_equal(decoded, pixels)
        self.assertEqual(instance_ids(decoded)[:, 0].tolist(), [65535, 0x1234])

        distances = np.array([[1e5, 2., 1.], [.12345678, 300., 400.]], dtype=np.float32)
        path, meta = self.save('range', RT_DISTANCE, distances)
        self.assertEqual(meta, RT_DISTANCE_FORMAT)
        self.assertEqual(path.name, '0000000091.zst')
        restored = read_distance(path, 2, 3)
        np.testing.assert_array_equal(restored, distances, strict=True)
        self.assertEqual(restored.tobytes(), distances.tobytes())
        for file in ('poses.csv', 'camera_info.csv'):
            self.assertEqual(len({(self.root / sensor / file).read_bytes()
                                  for sensor in ('rgb', 'inst', 'range')}), 1)

    def test_reject_invalid_metric_buffers_before_writing(self):
        for data in ([1.] * 5, [np.nan] * 6, [-1.] * 6, [100001.] * 6):
            with self.assertRaises(ValueError):
                self.save('range', RT_DISTANCE, np.array(data, np.float32))
            self.assertFalse(any((self.root / 'range').iterdir()))
