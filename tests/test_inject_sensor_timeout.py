"""Exercise the A6 hook through the listener, camera writer and ordinary timeout."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import carla

from recorder.camera import RgbCamera
from recorder.sensor import Sensor
from tests.inject_sensor_timeout import main, missing_rgb


def camera(root, rig='ego_vehicle', name='rgb_front'):
    parent = SimpleNamespace(name=rig, get_carla_transform=carla.Transform)
    native = Mock(type_id='sensor.camera.rgb', id=3,
                  attributes={'image_size_x': '2', 'image_size_y': '2', 'fov': '90'})
    native.get_transform.return_value = carla.Transform()
    sensor = RgbCamera(1, name, str(root / rig), parent, native)
    return sensor, native.listen.call_args.args[0]


class TimeoutInjectionTests(unittest.TestCase):
    def test_only_fourth_and_later_scheduled_target_measurements_are_dropped(self):
        with tempfile.TemporaryDirectory() as temp, missing_rgb(.01):
            root = Path(temp)
            target, emit = camera(root)
            default_timeout = target.measurement_timeout
            target.begin_warmup()
            emit(SimpleNamespace(frame=99))
            self.assertEqual(target.warmup_frame(), 99)
            target.begin_sampling(100, 2)
            for frame in (100, 102, 104):
                emit(SimpleNamespace(frame=frame, timestamp=frame * .05, transform=carla.Transform(),
                                     raw_data=bytes(16), width=2, height=2))
                info = target.save_to_disk(frame, frame * .05)
                self.assertTrue((Path(target.save_dir) / info['file']).is_file())
            with self.assertLogs(level='WARNING') as logs:
                for frame in (106, 108):
                    emit(SimpleNamespace(frame=frame))
                    with self.assertRaisesRegex(TimeoutError, rf'rgb_front timeout waiting for frame {frame} .*0.01s'):
                        target.save_to_disk(frame, frame * .05)
            self.assertIn('A6 dropped ego_vehicle/rgb_front callback at frame 106', logs.output[0])
            self.assertEqual(target.measurement_timeout, default_timeout)
            self.assertEqual(len(list(Path(target.save_dir).glob('*.png'))), 3)
            for rig, name in [('other', 'rgb_front'), ('ego_vehicle', 'rgb_rear')]:
                other, send = camera(root, rig, name)
                other.begin_sampling(100, 2)
                send(SimpleNamespace(frame=106))
                self.assertEqual(other.next_measurement(0).frame, 106)
                self.assertEqual(other.measurement_timeout, default_timeout)

    def test_main_forwards_recorder_exit_status_and_restores_hooks(self):
        callback, writer = Sensor.data_callback, Sensor.save_to_disk
        with patch('data_recorder.main', return_value=1) as cli:
            self.assertEqual(main(), 1)
            cli.assert_called_once_with()
        self.assertIs(Sensor.data_callback, callback)
        self.assertIs(Sensor.save_to_disk, writer)
