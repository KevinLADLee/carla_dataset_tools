"""A6 fault injection. Use the ordinary recorder CLI with the Town12 capture YAML.

Drop ego_vehicle/rgb_front callbacks from the fourth scheduled group onward.
Expect the recorder to exit 1 and publish three groups. Retry with data_recorder.py.
"""
from contextlib import contextmanager
import logging
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_recorder
from recorder.sensor import Sensor


def _drop(sensor, frame):
    if (sensor is None or sensor._schedule is None or sensor.name != 'rgb_front'
            or sensor.sensor_type != 'sensor.camera.rgb' or getattr(sensor.parent, 'name', None) != 'ego_vehicle'):
        return False
    first, step = sensor._schedule
    return frame >= first + 3 * step


@contextmanager
def missing_rgb(timeout=1.0):
    callback = Sensor.data_callback
    save = Sensor.save_to_disk

    def receive(ref, measurement):
        if _drop(ref(), measurement.frame):
            logging.getLogger(__name__).warning(
                'A6 dropped ego_vehicle/rgb_front callback at frame %s', measurement.frame)
            return
        callback(ref, measurement)

    def write(sensor, frame_id, timestamp, debug=False):
        if _drop(sensor, frame_id):
            # The writer can begin waiting before CARLA delivers the callback.
            with patch.object(sensor, 'measurement_timeout', timeout):
                return save(sensor, frame_id, timestamp, debug)
        return save(sensor, frame_id, timestamp, debug)

    with patch.object(Sensor, 'data_callback', staticmethod(receive)), patch.object(Sensor, 'save_to_disk', write):
        yield


def main():
    with missing_rgb():
        return data_recorder.main()


if __name__ == '__main__':
    raise SystemExit(main())
