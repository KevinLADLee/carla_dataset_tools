"""Offline CARLA 1.0 camera checks, applied to one indexed observation."""

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from config.sensor_catalog import (
    RAW_TYPES, RT_DISTANCE, RT_DISTANCE_FORMAT, RT_DISTANCE_NPY_FORMAT,
    RT_INSTANCE, RT_INSTANCE_FORMAT, RT_RGB, RT_TYPES,
)
from core.instances import instance_ids
from core.rt_distance import read_distance as read_distance, read_indexed_distance
from core.semantic_palette import PALETTE_RGB


CAMERA_TYPES = {
    *RT_TYPES, 'sensor.camera.rgb', 'sensor.camera.depth',
    'sensor.camera.semantic_segmentation', 'sensor.camera.instance_segmentation',
    'sensor.camera.optical_flow', 'sensor.camera.dvs',
}

DVS_DTYPE = np.dtype([('x', '<u2'), ('y', '<u2'), ('t', '<i8'), ('pol', '?')])


def depth_metres(bgra):
    packed = (bgra[:, :, 2].astype(np.uint32) + 256 * bgra[:, :, 1].astype(np.uint32)
              + 65536 * bgra[:, :, 0].astype(np.uint32))
    return packed * (1000.0 / 16777215.0)


def _indexed_path(directory, row, column, expected):
    if row.get(column) != expected:
        raise ValueError(f'{directory}: {column} must reference {expected}, got {row.get(column)!r}')
    return directory / expected


def read_bgra(path, height, width):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.shape != (height, width, 4) or image.dtype != np.uint8:
        raise ValueError(f'{path}: expected {width} × {height} BGRA8 PNG')
    return image


def read_instance(path, height, width):
    """Decode R semantic classes and the engine's 16-bit B:G keys."""
    raw = read_bgra(path, height, width)
    tags = raw[:, :, 2]
    if tags.max() >= len(PALETTE_RGB):
        raise ValueError(f'{path}: unknown semantic tag in instance image')
    return tags, instance_ids(raw)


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
        if not (row['lut'] == info['lut'] == attrs['lut']
                and row['intrinsics_source'] == info['intrinsics_source']):
            raise ValueError(f'{directory}: inconsistent lens LUT or intrinsics source')
        expected['theta_max_deg'] = float(attrs['theta_max_deg'])
        for field in ('fx', 'fy', 'cx', 'cy'):
            expected[field + '_normalized'] = float(attrs[field])
        expected['fov'] = float(attrs['fov'])
        if float(attrs['fx']) > 0:
            if info['intrinsics_source'] != 'explicit':
                raise ValueError(f'{directory}: calibration must use the explicit lens intrinsics')
            fx = float(attrs['fx']) * width
            expected.update(fx=fx, fy=float(attrs['fy']) * height if float(attrs['fy']) > 0 else fx,
                            cx=float(attrs['cx']) * width, cy=float(attrs['cy']) * height)
        elif info['intrinsics_source'] != 'fov' or any(k in info or k in row for k in ('fx', 'fy', 'cx', 'cy')):
            raise ValueError(f'{directory}: expected automatic calibration from fov')
    else:
        focal = width / (2 * math.tan(math.radians(float(attrs['fov'])) / 2))
        expected.update(fx=focal, fy=focal, cx=width / 2, cy=height / 2)
    for key, value in expected.items():
        if not (math.isfinite(value) and math.isclose(float(row[key]), value, rel_tol=1e-6)
                and math.isclose(float(info[key]), value, rel_tol=1e-6)):
            raise ValueError(f'{directory}: {key} differs between CSV, JSON and blueprint')


def check_rt_calibration(directory, metadata):
    """Check an RT camera independently, including archives without a matching triplet."""
    kind = metadata['sensor_type']
    attrs = metadata['carla_blueprint']['attributes']
    _check_intrinsics(directory, attrs, metadata['camera_info'], lens=True)
    # Early 1.0 RGB archives already used optical axes but did not name them.
    if kind != RT_RGB or 'pose_axes' in metadata:
        if metadata.get('pose_axes') != 'x_right_y_down_z_forward':
            raise ValueError(f'{directory}: expected optical pose axes')
    if kind != RT_RGB:
        formats = (RT_DISTANCE_FORMAT, RT_DISTANCE_NPY_FORMAT) if kind == RT_DISTANCE else (RT_INSTANCE_FORMAT,)
        if metadata.get('data_format') not in formats:
            raise ValueError(f'{directory}: inconsistent RT data format')
        if int(attrs['samples_per_pixel']) != 1 or str(attrs['enable_denoiser']).lower() != 'false':
            raise ValueError(f'{directory}: geometry requires a single sample without denoising')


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
    meta = json.loads((directory / 'sensor_metadata.json').read_text())
    if meta['sensor_type'] != sensor_type or meta['sensor_id'] != directory.name:
        raise ValueError(f'{directory}: camera type or identity mismatch')
    if sensor_type in RT_TYPES:
        check_rt_calibration(directory, meta)
    extension = 'npy' if is_dvs else 'png'
    if sensor_type == RT_DISTANCE:
        extension = meta['data_format']['file_format']
    primary = _indexed_path(directory, row, sensor_name + '_file', f'{stem}.{extension}')
    sidecar = None
    if sensor_type in RAW_TYPES:
        suffix = 'npy' if sensor_type == 'sensor.camera.optical_flow' else 'png'
        sidecar = _indexed_path(directory, row, sensor_name + '_raw_file', f'raw/{stem}.{suffix}')
    attrs = meta['carla_blueprint']['attributes']
    width, height = int(attrs['image_size_x']), int(attrs['image_size_y'])
    if min(width, height) < 1:
        raise ValueError(f'{directory}: invalid blueprint dimensions')
    if is_dvs:
        if meta['image_size'] != [width, height]:
            raise ValueError(f'{directory}: DVS dimensions differ between blueprint and metadata')
        # Early 1.0 recordings contain only body-frame poses and no DVS calibration.
        if 'pose_axes' in meta or 'camera_info' in meta or (directory / 'camera_info.csv').exists():
            if meta.get('pose_axes') != 'x_right_y_down_z_forward' or 'camera_info' not in meta:
                raise ValueError(f'{directory}: incomplete DVS optical calibration')
            _check_intrinsics(directory, attrs, meta['camera_info'], lens=False)
        count = _check_dvs(primary, width, height, float(row['timestamp']))
        if sensor_name + '_event_count' in row and int(row[sensor_name + '_event_count']) != count:
            raise ValueError(f'{primary}: event count differs from index')
        return

    if sensor_type not in RT_TYPES:
        _check_intrinsics(directory, attrs, meta['camera_info'], lens=False)
    if sensor_type == RT_DISTANCE:
        read_indexed_distance(primary, height, width, row.get(sensor_name + '_raw_sha256'))
        return
    if sensor_type in (RT_INSTANCE, 'sensor.camera.instance_segmentation'):
        read_instance(primary, height, width)
        return
    image = read_bgra(primary, height, width)
    if sensor_type == 'sensor.camera.depth':
        depth = depth_metres(image)
        if depth.min() < 0 or depth.max() > 1000:
            raise ValueError(f'{primary}: depth outside 0–1000 m')
    elif sensor_type == 'sensor.camera.semantic_segmentation':
        tags = read_bgra(sidecar, height, width)[:, :, 2]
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
