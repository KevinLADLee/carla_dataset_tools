"""Read aligned CARLA 1.0 ray-traced RGB, distance and instance observations."""
from dataclasses import dataclass
from itertools import combinations
import math

import cv2
import numpy as np

from config.sensor_catalog import RT_DISTANCE, RT_DISTANCE_FORMAT, RT_INSTANCE, RT_INSTANCE_FORMAT, RT_RGB
from core.geometry import Rotation
from core.recording_reader import RecordingReader
from core.rt_distance import read_indexed_distance
from core.verification.cameras import check_rt_calibration, read_bgra, read_instance


@dataclass(frozen=True)
class RTLensFrame:
    """RGB uint8, float32 Euclidean ray distance, uint8 tags and episode-local uint16 keys."""
    frame: int
    timestamp: float
    pose: dict
    rgb: np.ndarray
    distance_m: np.ndarray
    semantic: np.ndarray
    instance: np.ndarray
    max_translation_m: float
    max_rotation_error: float

    @property
    def valid(self):
        """Distance ray hit mask. Preserve the sentinel in distance_m."""
        return self.distance_m != RT_DISTANCE_FORMAT['miss_value']

    @property
    def sky(self):
        """Independent no-hit mask from the instance camera."""
        return ((self.semantic == RT_INSTANCE_FORMAT['miss_class'])
                & (self.instance == RT_INSTANCE_FORMAT['miss_instance']))


def _check_poses(poses, label):
    xyz = np.array([[float(p[k]) for k in 'xyz'] for p in poses])
    axes = np.stack([Rotation(**{k: float(p[k]) for k in ('roll', 'pitch', 'yaw')}).get_rotation_matrix()
                     for p in poses])
    translation = max(math.dist(a, b) for a, b in combinations(xyz, 2))
    rotation = float(np.max(np.ptp(axes, axis=0)))
    if not (np.isfinite(xyz).all() and translation <= .001 and rotation <= 1e-4):
        raise ValueError(f'{label}: RT lens pose mismatch ({translation} m, rotation error {rotation})')
    return translation, rotation


class RTLens:
    """Bind a named optical triplet once, then read it from each synchronized observation map.

    lens = RTLens(run, 'ego', 'rgb', 'distance', 'instance')
    for frame in run.frames('ego', lens.names):
        data = lens.read(frame.observations)
    """

    def __init__(self, run: RecordingReader, actor: str, rgb: str, distance: str, instance: str):
        self.names = rgb, distance, instance
        self._root = run.root / actor
        self._label = f'{actor}/{rgb}'
        mounts = []
        for name, kind in zip(self.names, (RT_RGB, RT_DISTANCE, RT_INSTANCE), strict=True):
            if run.sensors[actor].get(name) != kind:
                raise ValueError(f'{actor}/{name}: expected {kind}')
            meta = run.calibration(actor, name)
            check_rt_calibration(self._root / name, meta)
            if kind == RT_DISTANCE:
                self._extensions = ('png', meta['data_format']['file_format'], 'png')
            info = meta['camera_info']
            if name == rgb:
                self.camera_info = info
            elif info != self.camera_info:
                raise ValueError(f'{actor}/{name}: RT lens intrinsics differ from {self._label}')
            mounts.append(meta['transform']['relative_to_parent'])
        _check_poses(mounts, f'{self._label} mount')

    def read(self, observations) -> RTLensFrame:
        """Read one actor's observations from RecordingReader.frames() or frame_groups()."""
        triple = [observations[name] for name in self.names]
        poses = [obs.pose for obs in triple]
        frame = int(poses[0]['frame'])
        stamp = float(poses[0]['timestamp'])
        for name, obs, ext in zip(self.names, triple, self._extensions, strict=True):
            if (int(obs.pose['frame']) != frame or
                    not math.isclose(float(obs.pose['timestamp']), stamp, abs_tol=1e-6, rel_tol=0)
                    or obs.path != self._root / name / f'{frame:010d}.{ext}'):
                raise ValueError(f'{self._label} at frame {frame}: misaligned {name} clock or file')
        translation, rotation = _check_poses(poses, f'{self._label} at frame {frame}')
        height, width = self.camera_info['height'], self.camera_info['width']
        rgb = cv2.cvtColor(read_bgra(triple[0].path, height, width), cv2.COLOR_BGRA2RGB)
        distance = read_indexed_distance(triple[1].path, height, width, triple[1].raw_sha256)
        tags, ids = read_instance(triple[2].path, height, width)
        return RTLensFrame(frame, stamp, poses[0], rgb, distance, tags, ids, translation, rotation)
