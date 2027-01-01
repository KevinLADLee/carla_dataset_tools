"""Regression tests for non-image frame matching and CARLA 1.0 wire formats."""

import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from threading import Timer
from unittest.mock import Mock

import carla
import numpy as np
from plyfile import PlyData

from recorder.lidar import Lidar, SemanticLidar
from recorder.v2x_sensor import CustomV2XSensor, V2XSensor
from tests.sensor_acceptance_nonvisual import (
    CAM, CUSTOM, GNSS, HSS, IMU, LIDAR, RADAR, SEMANTIC, RADAR_FIELDS,
    validate_nonvisual, verify_static_radar,
)


class Event(list):
    def __init__(self, frame, packets):
        super().__init__(packets)
        self.frame = frame
        self.timestamp = frame / 10
        self.transform = carla.Transform()

    def get_message_count(self):
        return len(self)


def packet(kind, station, body):
    message = {'Header': {'Message ID': kind, 'Station ID': station, 'Protocol Version': 2}, 'Message': body}
    return Mock(power=-54., get=Mock(return_value={'Power': -54., 'Message': message}))


def cam(station):
    basic = {'Station Type': 'Passenger Car', 'Reference Position': {'Latitude': -16990, 'Longitude': 8300}}
    return packet('CAM', station, {'Generation Delta Time': 4876, 'CAM Parameters': {'Basic Container': basic}})


class NonvisualAcceptance(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.sensor = self.root / 'test'
        self.sensor.mkdir()

    def validate(self, kind, filename, frame=1, **extra):
        row = {'test_file': filename, 'timestamp': str(frame / 10), 'frame': str(frame), **extra}
        validate_nonvisual(kind, self.sensor, row, 'test')

    def receiver(self, cls, kind):
        receiver = cls(1, 'test', str(self.root), Mock(), Mock(type_id=kind))
        receiver._save_metadata = Mock()
        receiver.save_pose = Mock()
        receiver.get_transform = Mock()
        return receiver

    def test_cam_waits_for_in_flight_callback_before_publishing_silence(self):
        receiver = self.receiver(V2XSensor, CAM)
        sender = Timer(0.02, receiver.queue.put, args=[Event(1, [cam(7)])])
        sender.start()
        try:
            result = receiver.save_to_disk(1, 0.1)
        finally:
            sender.join()
        self.assertEqual(result['message_count'], 1)
        self.validate(CAM, result['file'])

    def test_cam_multiple_senders_future_empty_and_late_callback(self):
        receiver = self.receiver(V2XSensor, CAM)
        for frame, station in [(0, 6), (2, 7), (1, 8), (1, 9)]:
            receiver.queue.put(Event(frame, [cam(station)]))
        for frame, stations in [(1, [8, 9]), (2, [7]), (3, [])]:
            result = receiver.save_to_disk(frame, frame / 10)
            self.validate(CAM, result['file'], frame)
            payload = json.loads((self.sensor / result['file']).read_text())
            self.assertEqual(payload['observation'], 'callback' if stations else 'no_callback_before_save')
            self.assertEqual([msg['header']['Station ID'] for msg in payload['messages']], stations)
        receiver.queue.put(Event(3, [cam(10)]))
        with self.assertRaisesRegex(RuntimeError, 'late.*3'):
            receiver.save_to_disk(4, .4)
        self.assertFalse((self.sensor / '0000000004.json').exists())

    def test_cam_single_event_clock_count_and_nested_structure(self):
        receiver = self.receiver(V2XSensor, CAM)
        event = Event(1, [cam(123)])
        event.timestamp = .2
        with self.assertRaisesRegex(ValueError, 'clock'):
            receiver._save_events(self.sensor, 1, .1, [event])
        event.timestamp = .1
        event.get_message_count = lambda: 2
        with self.assertRaisesRegex(ValueError, 'count'):
            receiver.save_to_disk_impl(self.sensor, event)
        self.assertFalse((self.sensor / '0000000001.json').exists())
        event = Event(1, [cam(123)])
        result = receiver.save_to_disk_impl(self.sensor, event)
        path = self.sensor / result['file']
        self.validate(CAM, path.name)
        payload = json.loads(path.read_text())
        payload['messages'][0]['header'] = {}
        path.write_text(json.dumps(payload))
        with self.assertRaises(KeyError):
            self.validate(CAM, path.name)

    def test_custom_payload_round_trip_and_summary_consistency(self):
        receiver = self.receiver(CustomV2XSensor, CUSTOM)
        event = Event(1, [packet('CUSTOM', 5, {'Bytes': b'\xff\x00'}), packet('CUSTOM', 6, {'Bytes': b'abc'})])
        result = receiver.save_to_disk_impl(self.sensor, event)
        self.validate(CUSTOM, result['file'])
        path = self.sensor / result['file']
        payload = json.loads(path.read_text())
        self.assertEqual(payload['messages'][0]['message'], '/wA=')
        payload['messages'][0]['encoding'] = 'pickle'
        path.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, 'encoding'):
            self.validate(CUSTOM, path.name)
        payload['messages'][0]['encoding'] = 'base64'
        payload['messages'][1]['power'] = -20.
        path.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, 'summary'):
            self.validate(CUSTOM, path.name)

    def test_semantic_lidar_preserves_all_uint32_id_bits_and_checks_class(self):
        writer = SemanticLidar.__new__(SemanticLidar)
        writer._first_frame = False
        points = np.array([(1, 2, 3, .9, 2**32 - 1, 14)], dtype=[
            ('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('cos', '<f4'), ('idx', '<u4'), ('tag', '<u4')])
        result = writer.save_to_disk_impl(self.sensor, SimpleNamespace(frame=1, raw_data=points.tobytes()))
        path = self.sensor / result['file']
        self.validate(SEMANTIC, path.name, test_points_count='1')
        ply = PlyData.read(path, mmap=False)
        vertex = ply['vertex'].data
        self.assertEqual((int(vertex['obj_idx'][0]), float(vertex['y'][0])), (2**32 - 1, -2.))
        vertex['obj_tag'][0] = 77
        ply.write(path)
        with self.assertRaisesRegex(ValueError, 'semantic class'):
            self.validate(SEMANTIC, path.name, test_points_count='1')

    def test_lidar_count_and_hss_fan(self):
        metadata = {'carla_blueprint': {'attributes': {'range': '50', 'horizontal_fov': '120', 'upper_fov': '12.9', 'lower_fov': '-12.5'}}}
        (self.sensor / 'sensor_metadata.json').write_text(json.dumps(metadata))
        writer = Lidar.__new__(Lidar)
        writer._first_frame = False
        raw = np.array([[-2, 0, 0, .8]], dtype='<f4').tobytes()
        filename = writer.save_to_disk_impl(self.sensor, SimpleNamespace(frame=1, raw_data=raw))['file']
        self.validate(LIDAR, filename, test_points_count='1')
        with self.assertRaisesRegex(ValueError, 'points'):
            self.validate(LIDAR, filename, test_points_count='0')
        with self.assertRaisesRegex(ValueError, 'horizontal FOV'):
            self.validate(HSS, filename, test_points_count='1')

    def test_metadata_edit_with_same_size_and_mtime_is_detected(self):
        path = self.sensor / "0000000001.csv"
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(RADAR_FIELDS)
            writer.writerow([15, 0, 0, 15, 0, 0, 0])
        metadata = self.sensor / "sensor_metadata.json"
        metadata.write_text(json.dumps({"attributes": {"range": "20"}}))
        stat = metadata.stat()
        self.validate(RADAR, path.name)
        metadata.write_text(json.dumps({"attributes": {"range": "10"}}))
        os.utime(metadata, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "polar coordinates"):
            self.validate(RADAR, path.name)

    def test_radar_empty_and_mirrored_y(self):
        path = self.sensor / '0000000001.csv'
        (self.sensor / 'sensor_metadata.json').write_text(json.dumps({'attributes': {'range': '100'}}))
        with path.open('w', newline='') as stream:
            csv.writer(stream).writerow(RADAR_FIELDS)
        self.validate(RADAR, path.name)
        with path.open('a', newline='') as stream:
            csv.writer(stream).writerow([0, -5, 0, 5, -1, np.pi/2, 0])
        self.validate(RADAR, path.name)
        with path.open('a', newline='') as stream:
            csv.writer(stream).writerow([0, 5, 0, 5, -1, np.pi/2, 0])
        with self.assertRaisesRegex(ValueError, 'Cartesian'):
            self.validate(RADAR, path.name)

    def test_static_radar_needs_motion_and_detects_wrong_velocity_sign(self):
        path = self.sensor / '0000000002.csv'
        pose_path = self.sensor / 'poses.csv'
        header = 'frame,timestamp,x,y,z,roll,pitch,yaw\n1,0.1,0,0,0,0,0,90\n'
        pose_path.write_text(header + '2,0.2,0,0.1,0,0,0,90\n')
        columns = ','.join(RADAR_FIELDS) + '\n'
        path.write_text(columns)
        with self.assertRaisesRegex(ValueError, 'at least 10'):
            verify_static_radar(self.root, 'test')
        path.write_text(columns + '5,0,0,5,-1,0,0\n' * 10)
        metrics = verify_static_radar(self.root, 'test')
        self.assertEqual(metrics['informative_detections'], 10)
        self.assertEqual(metrics['fraction_within_tolerance'], 1.0)
        path.write_text(columns + '5,0,0,5,1,0,0\n' * 10)
        with self.assertRaisesRegex(ValueError, 'radial velocity'):
            verify_static_radar(self.root, 'test')
        pose_path.write_text(header + '2,0.2,0,0,0,0,0,90\n')
        with self.assertRaisesRegex(ValueError, 'at least 10'):
            verify_static_radar(self.root, 'test')

    def test_imu_gnss_frame_join_and_units(self):
        for kind, filename, header, good, bad in [
                (IMU, 'imu_data.csv', 'acc_x,acc_y,acc_z,gyro_x,gyro_y,gyro_z,compass', '0,0,9.81,0,0,0,1', '0,0,9.81,0,0,0,90'),
                (GNSS, 'gnss_data.csv', 'latitude,longitude,altitude', '52,13,28', '999,13,28')]:
            with self.subTest(kind=kind):
                path = self.sensor / filename
                header = f'frame,timestamp,{header}\n'
                path.write_text(header + f'1,0.1,{good}\n')
                self.validate(kind, filename)
                for rows in [f'1,0.2,{good}\n', f'1,0.1,{bad}\n', f'1,0.1,{good}\n1,0.1,{good}\n']:
                    path.write_text(header + rows)
                    with self.assertRaises(ValueError):
                        self.validate(kind, filename)
