#!/usr/bin/python3
import csv
import json
import math
import os.path

import cv2
import numpy as np
from pathlib import Path
from plyfile import PlyData

from core.geometry import Transform, Location, Rotation
from core.recording_index import LabelFrames, indexed, at_frame, indexed_file
from label_tools.recordings import pose_transform


def pinhole_matrix(directory):
    directory = Path(directory)
    meta = json.loads((directory / 'sensor_metadata.json').read_text())
    with (directory / 'camera_info.csv').open(newline='') as stream:
        calibration, = csv.DictReader(stream)
    info = meta['camera_info']
    model = info.get('camera_model', 'pinhole' if meta['sensor_type'] == 'sensor.camera.rgb' else 'unknown')
    csv_model = calibration.get('camera_model', model)
    if model != 'pinhole' or csv_model != model:
        raise ValueError(f'{directory.name}: KITTI requires pinhole RGB, got {model} (CSV: {csv_model})')
    if meta['sensor_type'] not in ('sensor.camera.rgb', 'sensor.camera.rt_lens'):
        raise ValueError(f"{directory.name}: KITTI requires an RGB observation, got {meta['sensor_type']}")
    values = [float(calibration[k]) for k in ('fx', 'fy', 'cx', 'cy')]
    if not all(math.isfinite(v) and math.isclose(v, float(info[k]), rel_tol=1e-6, abs_tol=1e-6)
               for k, v in zip(('fx', 'fy', 'cx', 'cy'), values)) or min(values[:2]) <= 0:
        raise ValueError(f'{directory.name}: invalid or inconsistent pinhole intrinsics')
    fx, fy, cx, cy = values
    return np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])


def _sensor_rows(path, kind):
    directory = Path(path).resolve()
    name = directory.name
    matrix = pinhole_matrix(directory) if kind == 'camera' else None
    reader = LabelFrames(directory.parent.parent, directory.parent.name, [name])
    rows = []
    for frame in reader.clock:
        obs = reader.read(frame)
        row = {'frame': frame, 'timestamp': obs['timestamp'], kind + '_rawdata_path': str(obs['files'][name]),
               kind + '_pose': pose_transform(obs['poses'][name])}
        if matrix is not None:
            row['camera_matrix'] = matrix
        rows.append(row)
    return rows


def load_lidar_data(path):
    return _sensor_rows(path, 'lidar')


def load_camera_data(path):
    return _sensor_rows(path, 'camera')


def get_frame_from_fullpath(path: str) -> int:
    return int(os.path.splitext(os.path.split(path)[-1])[0])


def load_object_labels(path: str):
    directory = Path(path).resolve()
    objects = indexed(directory / 'objects_index.csv')
    rows = []
    for frame, row in indexed(directory.parent / 'master_index.csv').items():
        timestamp = float(row['timestamp'])
        obj = at_frame(objects, frame, timestamp, 'world objects')
        file = indexed_file(directory, obj.get('pkl_file'), frame, 'world objects')
        rows.append(dict(frame=frame, timestamp=timestamp, object_labels_path=str(file)))
    return rows


def load_vehicle_pose(path: str) -> list:
    """Load vehicle poses from CSV, return as a list of dictionaries."""
    vehicle_status_list = []

    with open("{}/vehicle_status.csv".format(path), 'r') as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            pose = Transform(
                Location(float(row['x']), float(row['y']), float(row['z'])),
                Rotation(roll=float(row['roll']), yaw=float(row['yaw']), pitch=float(row['pitch']))
            )
            vehicle_status_list.append({
                'frame': int(row['frame']),
                'timestamp': float(row['timestamp']),
                'vehicle_pose': pose
            })

    return vehicle_status_list


def read_pointcloud(path: str) -> np.array:
    """Read point cloud data from PLY file.

    Args:
        path: Path to .ply file

    Returns:
        Numpy array with point cloud data.
        For regular lidar: (N, 4) with columns [x, y, z, intensity]
        For semantic lidar: structured array with fields [x, y, z, CosAngle, ObjIdx, ObjTag]
    """
    ply_data = PlyData.read(path)
    vertex = ply_data['vertex']
    vertex_props = [prop.name for prop in vertex.properties]

    if 'intensity' in vertex_props:
        # Regular LiDAR format
        pointcloud = np.column_stack([
            vertex['x'],
            vertex['y'],
            vertex['z'],
            vertex['intensity']
        ]).astype(np.float32)
    elif 'cos_angle' in vertex_props:
        # Semantic LiDAR format
        n_points = len(vertex)
        dtype = [
            ('x', np.float32),
            ('y', np.float32),
            ('z', np.float32),
            ('CosAngle', np.float32),
            ('ObjIdx', np.uint32),
            ('ObjTag', np.uint32)
        ]
        pointcloud = np.zeros(n_points, dtype=dtype)
        pointcloud['x'] = vertex['x']
        pointcloud['y'] = vertex['y']
        pointcloud['z'] = vertex['z']
        pointcloud['CosAngle'] = vertex['cos_angle']
        pointcloud['ObjIdx'] = vertex['obj_idx']
        pointcloud['ObjTag'] = vertex['obj_tag']
    else:
        raise ValueError(f"Unknown PLY format. Properties: {vertex_props}")

    return pointcloud


def read_image(path: str) -> np.array:
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    return image