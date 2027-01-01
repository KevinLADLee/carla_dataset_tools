import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from plyfile import PlyData

from config.config_manager import ConfigManager, ConfigValidationError
from recorder.actor_factory import ActorFactory, SENSOR_WRITERS
from recorder.camera import RayTracedLensCamera
from recorder.index_manager import IndexManager
from recorder.v2x_sensor import CustomV2XSensor


class CarlaSensorTests(unittest.TestCase):
    def test_all_profiles_load_without_map_override_and_use_registered_writers(self):
        manager = ConfigManager()
        self.assertEqual(set(SENSOR_WRITERS), manager.VALID_SENSOR_TYPES)
        with patch.dict(os.environ):
            os.environ.pop('CARLA_MAP', None)
            for name in manager.list_profiles():
                with self.subTest(profile=name):
                    config = manager.load_profile(name)
                    for actor in config['actors']:
                        for sensor in actor['sensors']:
                            self.assertNotIn('attributes', sensor)
                            self.assertIn(sensor['type'], SENSOR_WRITERS)
            camera = manager.load_profile('full_sensors_test')['actors'][0]['sensors'][0]
            self.assertEqual((camera['image_size_x'], camera['image_size_y']), (1920, 1080))

    def test_sensors_with_repeated_names_are_indexed_by_parent(self):
        profile = ConfigManager().load_profile('v2x_test')
        sensors = IndexManager('example', profile).dataset_metadata['sensors']
        for actor in profile['actors']:
            for sensor in actor['sensors']:
                key = f"{actor['name']}/{sensor['name']}"
                self.assertEqual(sensors[key]['parent'], actor['name'])

    def test_duplicate_or_malformed_attributes_identify_sensor(self):
        manager = ConfigManager()
        for bad_attributes in ({'fov': 75}, ['fov']):
            sensor = dict(type='sensor.camera.rgb', name='front', spawn_point={}, fov=90,
                          attributes=bad_attributes)
            with self.subTest(attributes=bad_attributes), self.assertRaisesRegex(ConfigValidationError, 'front'):
                manager._validate_sensors([sensor], 0, 'profile.yaml')

    def test_unknown_attribute_names_the_sensor_and_field(self):
        factory = ActorFactory(Mock())
        factory.blueprint_lib.find.return_value.has_attribute.return_value = False
        with self.assertRaisesRegex(ValueError, 'my_lidar.*points_per_second'):
            factory.create_sensor_spawn_command(dict(type='sensor.lidar.hss_lidar', name='my_lidar',
                                                     spawn_point={}, points_per_second=10), 'ego')

    def test_rt_lens_quality_defaults_and_explicit_overrides(self):
        factory = ActorFactory(Mock())
        bp = factory.blueprint_lib.find.return_value
        camera = dict(type='sensor.camera.rt_lens', name='front', spawn_point={})
        factory.create_sensor_spawn_command(camera, 'ego')
        attrs = dict(c.args for c in bp.set_attribute.call_args_list)
        self.assertEqual(attrs, {'samples_per_pixel': '64', 'enable_denoiser': 'True',
                                 'post_process_profile': 'AutomotiveHDR'})
        self.assertNotIn('samples_per_pixel', camera)
        bp.reset_mock()
        factory.create_sensor_spawn_command(dict(camera, samples_per_pixel=8, enable_denoiser=False), 'ego')
        attrs = dict(c.args for c in bp.set_attribute.call_args_list)
        self.assertEqual((attrs['samples_per_pixel'], attrs['enable_denoiser']), ('8', 'False'))

    def test_ray_traced_lens_preserves_auto_calibration_and_square_pixel_default(self):
        camera = RayTracedLensCamera.__new__(RayTracedLensCamera)
        attrs = dict(image_size_x='640', image_size_y='480', camera_model='kannala_brandt',
                     fov='140', theta_max_deg='0', distortion_coeffs='0.1,0,0,0',
                     fx='0', fy='0', cx='0.5', cy='0.5', lut='')
        camera.carla_actor = SimpleNamespace(attributes=attrs)
        info = camera.get_camera_info()
        self.assertEqual(info['intrinsics_source'], 'fov')
        self.assertEqual(info['distortion_coeffs'], [0.1, 0, 0, 0])
        self.assertNotIn('fx', info)
        attrs['fx'] = '0.25'
        info = camera.get_camera_info()
        self.assertEqual((info['fx'], info['fy']), (160, 160))

    def test_custom_v2x_uses_native_byte_payload_and_checks_capacity(self):
        sensor = CustomV2XSensor.__new__(CustomV2XSensor)
        sensor.carla_actor = Mock()
        message = 'Roadside →'
        sensor.send_text(message)
        packet, = sensor.carla_actor.send.call_args.args
        self.assertEqual(packet.get_bytes(), message.encode('utf-8'))
        with self.assertRaisesRegex(ValueError, 'limit'):
            sensor.send_text('→' * packet.max_data_size())
        sensor.carla_actor.send.assert_called_once()

    def test_custom_v2x_writes_received_text_and_binary(self):
        actor = Mock(type_id='sensor.other.v2x_custom')
        messages = []
        for payload in (b'hello', b'\xff'):
            content = {'Header': {'Station ID': 3}, 'Message': {'Bytes': payload}}
            messages.append(Mock(power=-25.0, get=Mock(return_value={'Message': content})))
        event = type('Event', (list,), dict(frame=7, timestamp=1.2, get_message_count=list.__len__))(messages)
        with TemporaryDirectory() as output:
            sensor = CustomV2XSensor(1, 'v2x', output, Mock(), actor)
            with patch.object(sensor, 'save_custom_v2x_metadata'):
                result = sensor.save_to_disk_impl(output, event)
            data = json.loads((Path(output) / result['file']).read_text())
        self.assertEqual(data['message_count'], 2)
        self.assertEqual(data['messages'][0]['message'], 'hello')
        self.assertEqual(data['messages'][0]['header']['Station ID'], 3)
        self.assertEqual(data['messages'][1]['encoding'], 'base64')
        self.assertEqual(data['messages'][1]['message'], '/w==')

    def test_hss_converts_carla_y_and_preserves_intensity(self):
        writer = SENSOR_WRITERS['sensor.lidar.hss_lidar']
        lidar = writer.__new__(writer)
        lidar._first_frame = False
        raw = np.array([[1, 2, -3, 0.75], [4, -5, 6, 0.25]], dtype=np.float32)
        with TemporaryDirectory() as output:
            result = lidar.save_to_disk_impl(output, SimpleNamespace(frame=7, raw_data=raw.tobytes()))
            points = PlyData.read(Path(output) / result['file'])['vertex'].data
            self.assertEqual(result['points_count'], len(raw))
            self.assertEqual(points.dtype.names, ('x', 'y', 'z', 'intensity'))
            np.testing.assert_array_equal(np.column_stack([points[k] for k in points.dtype.names]),
                                          raw * [1, -1, 1, 1])
