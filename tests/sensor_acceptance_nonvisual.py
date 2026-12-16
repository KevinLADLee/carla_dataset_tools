"""Decode CARLA 1.0 non-image observations and compare them with their frame index."""

import base64
import csv
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
from plyfile import PlyData

from core.semantic_palette import PALETTE_RGB


LIDAR = 'sensor.lidar.ray_cast'
HSS = 'sensor.lidar.hss_lidar'
SEMANTIC = 'sensor.lidar.ray_cast_semantic'
RADAR = 'sensor.other.radar'
IMU = 'sensor.other.imu'
GNSS = 'sensor.other.gnss'
CAM = 'sensor.other.v2x'
CUSTOM = 'sensor.other.v2x_custom'
NONVISUAL_TYPES = {LIDAR, HSS, SEMANTIC, RADAR, IMU, GNSS, CAM, CUSTOM}
RADAR_FIELDS = ['x', 'y', 'z', 'depth', 'velocity', 'azimuth', 'altitude']
IMU_FIELDS = ['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z', 'compass']
GNSS_FIELDS = ['latitude', 'longitude', 'altitude']
POWER_FIELDS = ['avg_power', 'min_power', 'max_power']


def _check(valid, message):
    if not valid:
        raise ValueError(message)


def _finite(value, field):
    number = float(value)
    _check(math.isfinite(number), f'non-finite {field}')
    return number


def _integer(value, low, high, name):
    _check(type(value) is int and low <= value <= high, f'invalid {name}: {value!r}')


def _clock(actual, expected):
    _check(math.isclose(float(actual), expected, rel_tol=0, abs_tol=1e-6),
           f'timestamp {actual} differs from index {expected}')


@lru_cache(maxsize=32)
def _table(path, fields, mtime, size):
    # Parse an aggregate table once when checking thousands of index rows.
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        _check(reader.fieldnames == list(fields), f'unexpected columns in {path.name}')
        result = {}
        for record in reader:
            _check(None not in record and None not in record.values(), f'bad CSV record in {path.name}')
            frame = int(record['frame'])
            _check(frame not in result, f'duplicate frame {frame} in {path.name}')
            result[frame] = record
        return result


def _aggregate(path, fields, frame, timestamp, record=None):
    columns = ('frame', 'timestamp', *fields)
    if record is None:
        stat = path.stat()
        records = _table(path, columns, stat.st_mtime_ns, stat.st_size)
        _check(frame in records, f'missing frame {frame} in {path.name}')
        record = records[frame]
    else:
        # RecordingReader stops at the published prefix, even with a torn CSV suffix.
        _check(tuple(record) == columns, f'unexpected columns in {path.name}')
        _check(int(record['frame']) == frame, f'wrong frame in {path.name}')
    _clock(record['timestamp'], timestamp)
    return record


@lru_cache(maxsize=32)
def _read_metadata(path, mtime, size):
    return json.loads(path.read_text(encoding='utf-8'))


def _lidar(sensor_type, path, expected_count, metadata):
    vertex = PlyData.read(path)['vertex'].data
    semantic = sensor_type == SEMANTIC
    fields = ('x', 'y', 'z', 'cos_angle', 'obj_idx', 'obj_tag') if semantic else ('x', 'y', 'z', 'intensity')
    _check(vertex.dtype.names == fields, f'invalid PLY fields {vertex.dtype.names}')
    _check(len(vertex) == expected_count, f'{len(vertex)} points != index {expected_count}')
    for field in fields[:4]:
        numbers = vertex[field]
        _check(numbers.dtype.kind == 'f' and numbers.itemsize == 4, f'{field} must be float32')
        _check(np.isfinite(numbers).all(), f'non-finite {field}')
    if semantic:
        _check((np.abs(vertex['cos_angle']) <= 1 + 1e-6).all(), 'cos_angle out of range')
        for field in ('obj_idx', 'obj_tag'):
            values = vertex[field]
            # Early 1.0 runs had no metadata and used signed IDs. Only lossless values are readable.
            allowed_kinds = 'u' if metadata else 'ui'
            _check(values.dtype.kind in allowed_kinds and values.itemsize == 4 and (values >= 0).all(),
                   f'{field} must preserve uint32 IDs')
        _check((vertex['obj_tag'] < len(PALETTE_RGB)).all(), 'unknown CARLA 1.0 semantic class')
    else:
        intensity = vertex['intensity']
        _check(((intensity >= -1e-6) & (intensity <= 1 + 1e-6)).all(), 'invalid lidar intensity')

    attrs = metadata.get('carla_blueprint', {}).get('attributes', {})
    if len(vertex) and 'range' in attrs and float(attrs.get('noise_stddev', 0)) == 0:
        xy = np.hypot(vertex['x'], vertex['y'])
        distance = np.hypot(xy, vertex['z'])
        _check((distance <= float(attrs['range']) + 0.02).all(), 'point outside configured range')
        if sensor_type == HSS:
            azimuth = np.degrees(np.arctan2(vertex['y'], vertex['x']))
            elevation = np.degrees(np.arctan2(vertex['z'], xy))
            _check((np.abs(azimuth) <= float(attrs['horizontal_fov']) / 2 + 0.01).all(), 'point outside HSS horizontal FOV')
            _check(((elevation >= float(attrs['lower_fov']) - 0.01) &
                    (elevation <= float(attrs['upper_fov']) + 0.01)).all(), 'point outside HSS vertical FOV')


def _radar(path, metadata, expected_count):
    maximum = float(metadata['attributes']['range']) + 0.02
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        _check(reader.fieldnames == RADAR_FIELDS, 'unexpected radar columns')
        count = 0
        for record in reader:
            _check(None not in record and None not in record.values(), 'wrong radar column count')
            x, y, z, depth, _, az, el = [_finite(record[k], k) for k in RADAR_FIELDS]
            _check(0 <= depth <= maximum and abs(az) <= math.pi and abs(el) <= math.pi / 2, 'invalid radar polar coordinates')
            planar = depth * math.cos(el)
            expected = (planar * math.cos(az), -planar * math.sin(az), depth * math.sin(el))
            _check(all(math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-4) for a, b in zip((x, y, z), expected)),
                   'radar Cartesian coordinates differ from recorded depth/angles')
            count += 1
        if expected_count is not None:
            _check(count == int(expected_count), 'radar detection count differs from index')


def verify_static_radar(rig_directory: Path, sensor_name: str):
    """Compare Doppler with radar pose differences in a consecutive-tick static-target rig."""
    from core.geometry import Rotation

    folder = Path(rig_directory) / sensor_name
    with (folder / 'poses.csv').open(encoding='utf-8', newline='') as stream:
        poses = list(csv.DictReader(stream))
    deltas = []
    informative = []
    for previous, current in zip(poses, poses[1:]):
        frame = int(current['frame'])
        dt = float(current['timestamp']) - float(previous['timestamp'])
        _check(frame == int(previous['frame']) + 1 and dt > 0, 'static radar comparison needs consecutive ticks')
        velocity = np.array([float(current[k]) - float(previous[k]) for k in ('x', 'y', 'z')]) / dt
        rotation = Rotation(**{k: float(current[k]) for k in ('roll', 'pitch', 'yaw')}).get_rotation_matrix()
        with (folder / f'{frame:010d}.csv').open(encoding='utf-8', newline='') as stream:
            reader = csv.DictReader(stream)
            _check(reader.fieldnames == RADAR_FIELDS, 'unexpected radar columns')
            samples = np.array([[float(row[k]) for k in ('x', 'y', 'z', 'velocity')] for row in reader])
        if not samples.size:
            continue
        _check(np.isfinite(samples).all(), 'non-finite radar detection')
        lengths = np.linalg.norm(samples[:, :3], axis=1)
        _check((lengths > 0).all(), 'zero radar direction in reference scene')
        directions = samples[:, :3] / lengths[:, None]
        # Coordinates on disk are right-handed. Compare in the sensor frame.
        projected = -(directions @ (rotation.T @ velocity))
        deltas.extend(abs(projected - samples[:, 3]))
        informative.extend(abs(projected) >= 0.005)

    errors = np.array(deltas)
    mask = np.array(informative, dtype=bool)
    _check(np.count_nonzero(mask) >= 10, 'need at least 10 radar returns with projected speed >= 0.005 m/s')
    accurate = errors <= 0.002
    _check(accurate.mean() >= 0.95 and accurate[mask].mean() >= 0.95,
           'static radar radial velocity differs from projected sensor motion')
    return {'detections': len(errors), 'informative_detections': int(mask.sum()),
            'fraction_within_tolerance': float(accurate.mean()), 'p95_error_mps': float(np.quantile(errors, 0.95))}


def _v2x(sensor_type, path, frame, timestamp, expected_count, aggregate=None):
    payload = json.loads(path.read_text(encoding='utf-8'))
    _check(type(payload['frame']) is int and payload['frame'] == frame, 'V2X frame mismatch')
    _clock(payload['timestamp'], timestamp)
    messages = payload['messages']
    _check(isinstance(messages, list), 'V2X messages must be a list')
    _integer(payload['message_count'], len(messages), len(messages), 'V2X count')
    if expected_count is not None:
        _check(int(expected_count) == len(messages), 'V2X message count differs from index')
    if 'observation' in payload:
        _check(payload['observation'] in {'callback', 'no_callback_before_save'}, 'invalid V2X observation')
        _check(payload['observation'] == 'callback' or not messages, 'missing callback with received messages')
    powers = []
    for packet in messages:
        powers.append(_finite(packet['power'], 'power'))
        header = packet['header']
        _integer(header['Station ID'], 0, 2**32 - 1, 'Station ID')
        _integer(header['Protocol Version'], 0, 255, 'Protocol Version')
        _check(header['Message ID'] == ('CAM' if sensor_type == CAM else 'CUSTOM'), 'incorrect V2X Message ID')
        body = packet['message']
        if sensor_type == CAM:
            _integer(body['Generation Delta Time'], 0, 65535, 'Generation Delta Time')
            basic = body['CAM Parameters']['Basic Container']
            _check(isinstance(basic['Station Type'], str) and bool(basic['Station Type']), 'missing CAM station type')
            position = basic['Reference Position']
            for key, limit in [('Latitude', 900000000), ('Longitude', 1800000000)]:
                _integer(position[key], -limit, limit + 1, key)  # The upper sentinel denotes unavailable.
        else:
            _check(isinstance(body, str), 'custom V2X message must be a string')
            encoding = packet.get('encoding', 'utf-8')
            _check(encoding in {'utf-8', 'base64'}, 'unknown V2X encoding')
            data = base64.b64decode(body, validate=True) if encoding == 'base64' else body.encode('utf-8')
            _check(len(data) <= 100, 'custom V2X payload exceeds CARLA 1.0 buffer')
    summary_file = 'v2x_summary.csv' if sensor_type == CAM else 'v2x_custom_summary.csv'
    summary = _aggregate(path.parent / summary_file, ['message_count', *POWER_FIELDS], frame, timestamp, aggregate)
    _check(int(summary['message_count']) == len(messages), 'V2X summary count mismatch')
    stats = (sum(powers) / len(powers), min(powers), max(powers)) if powers else (0., 0., 0.)
    for key, value in zip(POWER_FIELDS, stats):
        _check(math.isclose(_finite(summary[key], key), value, rel_tol=0, abs_tol=1e-5), f'V2X summary {key} mismatch')


def validate_nonvisual(sensor_type, sensor_dir: Path, row: dict, sensor_name: str, *, aggregate=None):
    """Raise on an invalid sensor observation, keyed by its parent actor's sensor_index row."""
    _check(sensor_type in NONVISUAL_TYPES, f'unsupported sensor {sensor_type}')
    frame = int(row['frame'])
    timestamp = _finite(row['timestamp'], 'timestamp')
    if sensor_type in {IMU, GNSS}:
        filename = 'imu_data.csv' if sensor_type == IMU else 'gnss_data.csv'
    else:
        extension = 'ply' if sensor_type in {LIDAR, HSS, SEMANTIC} else 'csv' if sensor_type == RADAR else 'json'
        filename = f'{frame:010d}.{extension}'
    _check(row[f'{sensor_name}_file'] == filename, f'expected indexed file {filename}')
    path = sensor_dir / filename
    if sensor_type in {LIDAR, HSS, SEMANTIC, RADAR}:
        metadata_path = sensor_dir / 'sensor_metadata.json'
        metadata = {}
        if metadata_path.exists() or sensor_type != SEMANTIC:
            stat = metadata_path.stat()
            metadata = _read_metadata(metadata_path, stat.st_mtime_ns, stat.st_size)
        if sensor_type == RADAR:
            _radar(path, metadata, row.get(f'{sensor_name}_detection_count'))
        else:
            _lidar(sensor_type, path, int(row[f'{sensor_name}_points_count']), metadata)
    elif sensor_type in {IMU, GNSS}:
        fields = IMU_FIELDS if sensor_type == IMU else GNSS_FIELDS
        record = _aggregate(path, fields, frame, timestamp, aggregate)
        values = {field: _finite(record[field], field) for field in fields}
        if sensor_type == IMU:
            _check(-1e-6 <= values['compass'] <= math.tau + 1e-6, 'compass outside [0, 2π]')
        else:
            _check(abs(values['latitude']) <= 90 and abs(values['longitude']) <= 180, 'GNSS outside geographic bounds')
    else:
        _v2x(sensor_type, path, frame, timestamp, row.get(f'{sensor_name}_message_count'), aggregate)
