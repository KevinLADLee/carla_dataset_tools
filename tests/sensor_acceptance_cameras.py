"""Offline CARLA 1.0 camera checks, applied to one indexed observation."""

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np


CAMERA_TYPES = {
    'sensor.camera.rgb', 'sensor.camera.depth', 'sensor.camera.rt_lens',
    'sensor.camera.semantic_segmentation', 'sensor.camera.instance_segmentation',
    'sensor.camera.optical_flow', 'sensor.camera.dvs',
}

# CARLA 1.0 Docs/ref_sensors.md, semantic segmentation labels 0 through 29.
PALETTE_RGB = np.array([
    (0, 0, 0), (128, 64, 128), (244, 35, 232), (70, 70, 70),
    (102, 102, 156), (190, 153, 153), (153, 153, 153), (250, 170, 30),
    (220, 220, 0), (107, 142, 35), (152, 251, 152), (70, 130, 180),
    (220, 20, 60), (255, 0, 0), (0, 0, 142), (0, 0, 70),
    (0, 60, 100), (0, 80, 100), (0, 0, 230), (119, 11, 32),
    (110, 190, 160), (170, 120, 50), (55, 90, 80), (45, 60, 150),
    (157, 234, 50), (81, 0, 81), (150, 100, 100), (230, 150, 140),
    (180, 165, 180), (180, 130, 70),
], dtype=np.uint8)

DVS_DTYPE = np.dtype([('x', '<u2'), ('y', '<u2'), ('t', '<i8'), ('pol', '?')])


def depth_metres(bgra):
    packed = (bgra[:, :, 2].astype(np.uint32) + 256 * bgra[:, :, 1].astype(np.uint32)
              + 65536 * bgra[:, :, 0].astype(np.uint32))
    return packed * (1000.0 / 16777215.0)


def instance_ids(bgra):
    return bgra[:, :, 1].astype(np.uint16) + (bgra[:, :, 0].astype(np.uint16) << 8)


def _indexed_path(directory, row, column, expected):
    if row.get(column) != expected:
        raise ValueError(f'{directory}: {column} must reference {expected}, got {row.get(column)!r}')
    return directory / expected


def _read_bgra(path, height, width):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.shape != (height, width, 4) or image.dtype != np.uint8:
        raise ValueError(f'{path}: expected {width} × {height} BGRA8 PNG')
    return image


def _check_intrinsics(directory, attrs, info, lens):
    with (directory / 'camera_info.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1:
        raise ValueError(f'{directory}: expected a single camera_info.csv calibration')
    row = rows[0]
    width, height = int(attrs['image_size_x']), int(attrs['image_size_y'])
    if (info['width'], info['height']) != (width, height):
        raise ValueError(f'{directory}: calibration size differs from blueprint')
    expected = {'width': width, 'height': height}
    if lens:
        coeffs = [float(c) for c in attrs['distortion_coeffs'].split(',') if c.strip()]
        if not (row['camera_model'] == info['camera_model'] == attrs['camera_model']
                and info['distortion_coeffs'] == json.loads(row['distortion_coeffs']) == coeffs
                and np.isfinite(coeffs).all()):
            raise ValueError(f'{directory}: inconsistent lens model/distortion coefficients')
        if info['camera_model'] == 'kannala_brandt' and coeffs and len(coeffs) != 4:
            raise ValueError(f'{directory}: expected four Kannala–Brandt coefficients')
        for field in ('fx', 'fy', 'cx', 'cy'):
            expected[field + '_normalized'] = float(attrs[field])
        expected['fov'] = float(attrs['fov'])
        if float(attrs['fx']) > 0:
            if info['intrinsics_source'] != 'explicit':
                raise ValueError(f'{directory}: calibration must use the explicit lens intrinsics')
            fx = float(attrs['fx']) * width
            expected.update(fx=fx, fy=float(attrs['fy']) * height if float(attrs['fy']) > 0 else fx,
                            cx=float(attrs['cx']) * width, cy=float(attrs['cy']) * height)
        elif info['intrinsics_source'] != 'fov':
            raise ValueError(f'{directory}: expected automatic calibration from fov')
    else:
        focal = width / (2 * math.tan(math.radians(float(attrs['fov'])) / 2))
        expected.update(fx=focal, fy=focal, cx=width / 2, cy=height / 2)
    for key, value in expected.items():
        if not (math.isfinite(value) and math.isclose(float(row[key]), value, rel_tol=1e-6)
                and math.isclose(float(info[key]), value, rel_tol=1e-6)):
            raise ValueError(f'{directory}: {key} differs between CSV, JSON and blueprint')


def _check_dvs(path, width, height, timestamp):
    events = np.load(path, allow_pickle=False)
    if events.ndim != 1 or events.dtype != DVS_DTYPE:
        raise ValueError(f'{path}: expected a one-dimensional, packed 13-byte DVS event stream')
    if (events['x'] >= width).any() or (events['y'] >= height).any():
        raise ValueError(f'{path}: event outside image')
    t = events['t']
    tolerance = max(1e-6, float(np.spacing(np.float32(timestamp))))
    if (t < 0).any() or (t[1:] < t[:-1]).any() or (t.size and t[-1] * 1e-9 > timestamp + tolerance):
        raise ValueError(f'{path}: invalid event order or event time after measurement')
    if (events['pol'].view(np.uint8) > 1).any():
        raise ValueError(f'{path}: invalid event polarity')
    return len(events)


def validate_camera(sensor_type, sensor_dir: Path, row: dict, sensor_name: str):
    """Raise on missing, undecodable or inconsistent data; uniform/empty scenes can be valid."""
    if sensor_type not in CAMERA_TYPES:
        raise ValueError(f'{sensor_type}: no camera acceptance rules')
    directory = Path(sensor_dir)
    frame = int(row['frame'])
    stem = f'{frame:010d}'
    is_dvs = sensor_type == 'sensor.camera.dvs'
    extension = 'npy' if is_dvs else 'png'
    primary = _indexed_path(directory, row, sensor_name + '_file', f'{stem}.{extension}')
    sidecar = None
    if sensor_type in ('sensor.camera.semantic_segmentation', 'sensor.camera.optical_flow'):
        suffix = 'npy' if sensor_type == 'sensor.camera.optical_flow' else 'png'
        sidecar = _indexed_path(directory, row, sensor_name + '_raw_file', f'raw/{stem}.{suffix}')
    meta = json.loads((directory / 'sensor_metadata.json').read_text())
    if meta['sensor_type'] != sensor_type or meta['sensor_id'] != directory.name:
        raise ValueError(f'{directory}: camera type or identity mismatch')
    attrs = meta['carla_blueprint']['attributes']
    width, height = int(attrs['image_size_x']), int(attrs['image_size_y'])
    if min(width, height) < 1:
        raise ValueError(f'{directory}: invalid blueprint dimensions')
    if is_dvs:
        if meta['image_size'] != [width, height]:
            raise ValueError(f'{directory}: DVS dimensions differ between blueprint and metadata')
        count = _check_dvs(primary, width, height, float(row['timestamp']))
        if sensor_name + '_event_count' in row and int(row[sensor_name + '_event_count']) != count:
            raise ValueError(f'{primary}: event count differs from index')
        return

    _check_intrinsics(directory, attrs, meta['camera_info'], sensor_type == 'sensor.camera.rt_lens')
    image = _read_bgra(primary, height, width)
    if sensor_type == 'sensor.camera.depth':
        depth = depth_metres(image)
        if depth.min() < 0 or depth.max() > 1000:
            raise ValueError(f'{primary}: depth outside 0–1000 m')
    elif sensor_type == 'sensor.camera.instance_segmentation':
        if image[:, :, 2].max() >= len(PALETTE_RGB):
            raise ValueError(f'{primary}: unknown semantic tag in instance image')
        instance_ids(image)
    elif sensor_type == 'sensor.camera.semantic_segmentation':
        tags = _read_bgra(sidecar, height, width)[:, :, 2]
        if tags.max() >= len(PALETTE_RGB) or not np.array_equal(image[:, :, 2::-1], PALETTE_RGB[tags]):
            raise ValueError(f'{primary}: palette image does not match its raw class tags')
    elif sensor_type == 'sensor.camera.optical_flow':
        flow = np.load(sidecar, allow_pickle=False)
        if flow.shape != (height, width, 2) or flow.dtype != np.float32 or not np.isfinite(flow).all():
            raise ValueError(f'{sidecar}: expected finite H × W × 2 float32 flow')
        if (np.abs(flow) > 2).any():
            raise ValueError(f'{sidecar}: flow outside documented normalized range [-2, 2]')
        # Compare decoded PNG values against the source floats at one quantization step.
        high = image[:, :, ::2].astype(np.uint16)
        packed = (high << 8) | image[:, :, 1::2]
        decoded = packed.astype(np.float32) * (4.0 / 65535.0) - 2.0
        if np.abs(decoded - flow).max() > 4.0 / 65535.0 + 5e-7:
            raise ValueError(f'{primary}: packed flow differs from raw NPY')
