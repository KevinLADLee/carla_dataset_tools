"""Static Doppler reference test and imports used by controlled sensor scenes."""
import csv
from pathlib import Path

import numpy as np

from core.verification.checks import check as _check
from core.verification.nonvisual import (
    CAM, CUSTOM, GNSS, HSS, IMU, LIDAR, NONVISUAL_TYPES, RADAR, RADAR_FIELDS, SEMANTIC,
    _v2x, validate_nonvisual,
)

__all__ = [
    'CAM', 'CUSTOM', 'GNSS', 'HSS', 'IMU', 'LIDAR', 'NONVISUAL_TYPES', 'RADAR', 'RADAR_FIELDS',
    'SEMANTIC', '_v2x', 'validate_nonvisual', 'verify_static_radar',
]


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
