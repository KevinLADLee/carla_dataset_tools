import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import carla
import cv2
import numpy as np

from recorder.camera import DepthCamera, InstanceSegmentationCamera, OpticalFlowCamera, SemanticSegmentationCamera
from recorder.dvs_camera import DVSCamera
from tests.sensor_acceptance_cameras import (
    DVS_DTYPE, PALETTE_RGB, depth_metres, instance_ids, validate_camera,
)


class CameraAcceptanceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name) / 'front'
        self.directory.mkdir()
        self.attrs = {'image_size_x': '3', 'image_size_y': '2', 'fov': '90'}

    def writer(self, camera_type, cls):
        # Use the real first-frame writer and metadata code, stubbing only the simulator pose.
        writer = cls.__new__(cls)
        writer.carla_actor = SimpleNamespace(attributes=self.attrs)
        writer.name = self.directory.name
        writer._first_frame = True
        writer.color_converter = None

        def save_meta(directory, additional_metadata):
            meta = {'sensor_type': camera_type, 'sensor_id': writer.name,
                    'carla_blueprint': {'attributes': self.attrs}}
            meta.update(additional_metadata)
            (Path(directory) / 'sensor_metadata.json').write_text(json.dumps(meta))

        writer.save_sensor_metadata = save_meta
        return writer

    def save(self, writer, array):
        packet = SimpleNamespace(frame=9, timestamp=0.05, width=3, height=2, raw_data=array.tobytes())
        info = writer.save_to_disk_impl(str(self.directory), packet)
        self.assertTrue(info['success'])
        row = {'frame': '9', 'timestamp': '0.05', 'front_file': info['file']}
        if 'raw_file' in info:
            row['front_raw_file'] = info['raw_file']
        return row

    def test_24bit_depth_and_instance_channels_survive_png(self):
        bgra = np.array([[[0, 0, 0, 255], [0, 0, 255, 255], [0, 255, 0, 255]],
                         [[255, 0, 0, 255], [255, 255, 255, 255], [1, 2, 3, 255]]], np.uint8)
        camera_type = 'sensor.camera.depth'
        row = self.save(self.writer(camera_type, DepthCamera), bgra)
        validate_camera(camera_type, self.directory, row, 'front')
        image = cv2.imread(str(self.directory / row['front_file']), -1)
        np.testing.assert_array_equal(image, bgra)
        np.testing.assert_allclose(depth_metres(image), np.array([[0, 255, 65280],
                                   [16711680, 16777215, 66051]]) * 1000 / 16777215)

        camera_type = 'sensor.camera.instance_segmentation'
        bgra[:, :, 2] = 14
        row = self.save(self.writer(camera_type, InstanceSegmentationCamera), bgra)
        validate_camera(camera_type, self.directory, row, 'front')
        image = cv2.imread(str(self.directory / row['front_file']), -1)
        np.testing.assert_array_equal(instance_ids(image), [[0, 0, 255], [65280, 65535, 258]])

    def test_semantic_keeps_raw_before_conversion_and_rejects_wrong_preview(self):
        camera_type = 'sensor.camera.semantic_segmentation'
        writer = self.writer(camera_type, SemanticSegmentationCamera)
        writer.color_converter = 1
        tags = np.array([[0, 1, 14], [7, 29, 0]], np.uint8)
        raw = np.zeros((2, 3, 4), np.uint8)
        raw[:, :, 2] = tags
        raw[:, :, 3] = 255
        preview = raw.copy()
        preview[:, :, 2::-1] = PALETTE_RGB[tags]
        packet = SimpleNamespace(frame=9, width=3, height=2, raw_data=raw.tobytes())
        packet.convert = Mock(side_effect=lambda _: setattr(packet, 'raw_data', preview.tobytes()))
        saved = writer.save_to_disk_impl(str(self.directory), packet)
        row = {'frame': '9', 'front_file': saved['file'], 'front_raw_file': saved['raw_file']}
        validate_camera(camera_type, self.directory, row, 'front')
        np.testing.assert_array_equal(cv2.imread(str(self.directory / saved['raw_file']), -1), raw)
        preview[0, 1, 0] = 0
        cv2.imwrite(str(self.directory / saved['file']), preview)
        with self.assertRaisesRegex(ValueError, 'palette'):
            validate_camera(camera_type, self.directory, row, 'front')

    def test_flow_keeps_float32_and_rejects_wrong_channel_packing(self):
        camera_type = 'sensor.camera.optical_flow'
        writer = self.writer(camera_type, OpticalFlowCamera)
        flow = np.array([[[-2, 2], [1.25, -0.11], [-1e-9, 1e-9]],
                         [[0, 0], [0.13, -1.16], [-0.1, 0.31]]], np.float32)
        row = self.save(writer, flow)
        validate_camera(camera_type, self.directory, row, 'front')
        np.testing.assert_array_equal(np.load(self.directory / row['front_raw_file']), flow)
        img = cv2.imread(str(self.directory / row['front_file']), -1)
        cv2.imwrite(str(self.directory / row['front_file']), img[:, :, ::-1].copy())
        with self.assertRaisesRegex(ValueError, 'packed flow'):
            validate_camera(camera_type, self.directory, row, 'front')

    def test_dvs_pose_and_calibration_use_optical_axes(self):
        native = carla.Transform(carla.Location(x=1.5, z=2.4))
        actor = Mock(type_id='sensor.camera.dvs', id=42, attributes=self.attrs)
        actor.get_transform.return_value = native
        parent = SimpleNamespace(name='ego', get_carla_transform=carla.Transform)
        writer = DVSCamera(1, 'front', str(self.directory.parent), parent, actor)
        writer.queue.put(SimpleNamespace(frame=9, timestamp=0.05, width=3, height=2, transform=native,
                                         raw_data=np.zeros(0, DVS_DTYPE).tobytes()))
        saved = writer.save_to_disk(9, 0.05)
        row = {'frame': '9', 'timestamp': '0.05', 'front_file': saved['file']}
        validate_camera(actor.type_id, self.directory, row, 'front')
        meta_path = self.directory / 'sensor_metadata.json'
        meta = json.loads(meta_path.read_text())
        self.assertEqual(meta['data_format'], 'npy')
        self.assertEqual(meta['pose_axes'], 'x_right_y_down_z_forward')
        with (self.directory / 'poses.csv').open() as stream:
            pose, = csv.DictReader(stream)
        for transform in (pose, meta['transform']['relative_to_parent']):
            values = [float(transform[key]) for key in ('x', 'y', 'z', 'roll', 'pitch', 'yaw')]
            np.testing.assert_allclose(values, (1.5, 0, 2.4, -90, 0, -90), atol=1e-6)
        self.assertAlmostEqual(meta['camera_info']['fx'], 1.5)
        meta['camera_info']['fx'] = 1.0
        meta_path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, 'fx differs'):
            validate_camera(actor.type_id, self.directory, row, 'front')

    def test_dvs_empty_packet_is_persisted_and_malformed_buffer_fails(self):
        camera_type = 'sensor.camera.dvs'
        writer = self.writer(camera_type, DVSCamera)
        row = self.save(writer, np.zeros(0, DVS_DTYPE))
        validate_camera(camera_type, self.directory, row, 'front')
        with self.assertRaises(ValueError):
            self.save(writer, np.zeros(12, np.uint8))

    def test_dvs_checks_event_times_and_pixel_coordinates(self):
        camera_type = 'sensor.camera.dvs'
        writer = self.writer(camera_type, DVSCamera)
        events = np.array([(0, 1, 1000000, 1), (2, 0, 2000000, 0)], dtype=DVS_DTYPE)
        row = self.save(writer, events)
        validate_camera(camera_type, self.directory, row, 'front')
        for key, value, issue in [('x', 3, 'outside'), ('t', 60000000, 'event time'), ('t', 10, 'order')]:
            with self.subTest(key=key, value=value):
                broken = events.copy()
                broken[key][-1] = value
                np.save(self.directory / row['front_file'], broken)
                with self.assertRaisesRegex(ValueError, issue):
                    validate_camera(camera_type, self.directory, row, 'front')
