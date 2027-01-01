import csv
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData

from core.recording_index import at_frame, indexed, indexed_file
from label_tools.recordings import RGB_TYPES, camera_model, observations, pose_transform


def pinhole_matrix(directory):
    directory = Path(directory)
    meta = json.loads((directory / "sensor_metadata.json").read_text())
    with (directory / "camera_info.csv").open(newline="") as stream:
        (calibration,) = csv.DictReader(stream)
    info = meta["camera_info"]
    model = camera_model(info, meta["sensor_type"])
    csv_model = calibration.get("camera_model", model)
    if model != "pinhole" or csv_model != model:
        raise ValueError(
            f"{directory.name}: KITTI requires pinhole RGB, got {model} (CSV: {csv_model})"
        )
    if meta["sensor_type"] not in RGB_TYPES:
        raise ValueError(
            f"{directory.name}: KITTI requires an RGB observation, got {meta['sensor_type']}"
        )
    fields = ("fx", "fy", "cx", "cy")
    values = [float(calibration[k]) for k in fields]
    matches = all(
        math.isfinite(v) and math.isclose(v, float(info[k]), rel_tol=1e-6, abs_tol=1e-6)
        for k, v in zip(fields, values)
    )
    if not matches or min(values[:2]) <= 0:
        raise ValueError(
            f"{directory.name}: invalid or inconsistent pinhole intrinsics"
        )
    fx, fy, cx, cy = values
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


def sensor_rows(root, actor, sources, matrix=None, *, world=False):
    """Build identical KITTI per-sensor columns for standalone and paired exports."""
    # Preserve field order for consumers that use the dictionaries as table rows.
    rows = []
    for obs in observations(root, actor, sources.values(), world=world):
        row = dict(frame=obs["frame"], timestamp=obs["timestamp"])
        if world:
            row["object_labels_path"] = str(obs["object_labels_path"])
            row["camera_matrix"] = matrix
        for kind, name in sources.items():
            row[f"{kind}_rawdata_path"] = str(obs["files"][name])
            row[f"{kind}_pose"] = pose_transform(obs["poses"][name])
        if not world and matrix is not None:
            row["camera_matrix"] = matrix
        rows.append(row)
    return rows


def _sensor_rows(path, kind):
    directory = Path(path).resolve()
    rig = directory.parent
    matrix = pinhole_matrix(directory) if kind == "camera" else None
    return sensor_rows(rig.parent, rig.name, {kind: directory.name}, matrix)


def load_lidar_data(path):
    return _sensor_rows(path, "lidar")


def load_camera_data(path):
    return _sensor_rows(path, "camera")


def get_frame_from_fullpath(path: str) -> int:
    return int(os.path.splitext(os.path.basename(path))[0])


def load_object_labels(path: str):
    directory = Path(path).resolve()
    objects = indexed(directory / "objects_index.csv")
    rows = []
    for frame, row in indexed(directory.parent / "master_index.csv").items():
        timestamp = float(row["timestamp"])
        obj = at_frame(objects, frame, timestamp, "world objects")
        file = indexed_file(directory, obj.get("pkl_file"), frame, "world objects")
        rows.append(
            dict(frame=frame, timestamp=timestamp, object_labels_path=str(file))
        )
    return rows


def load_vehicle_pose(path: str) -> list:
    """Load vehicle poses from CSV, return as a list of dictionaries."""
    with (Path(path) / "vehicle_status.csv").open() as stream:
        return [
            dict(
                frame=int(row["frame"]),
                timestamp=float(row["timestamp"]),
                vehicle_pose=pose_transform(row),
            )
            for row in csv.DictReader(stream)
        ]


def read_pointcloud(path: str, *, allow_xyz=False) -> np.array:
    """Return float32 XYZI for regular LiDAR or named fields for semantic LiDAR."""
    vertex = PlyData.read(path)["vertex"]
    fields = [prop.name for prop in vertex.properties]
    if "intensity" in fields or "cos_angle" not in fields:
        keys = ["x", "y", "z"]
        if "intensity" in fields:
            keys.append("intensity")
        elif not allow_xyz:
            raise ValueError(f"Unknown PLY format. Properties: {fields}")
        return np.column_stack([vertex[k] for k in keys]).astype(np.float32)
    dtype = np.dtype(
        [(name, np.float32) for name in ("x", "y", "z", "CosAngle")]
        + [("ObjIdx", np.uint32), ("ObjTag", np.uint32)]
    )
    points = np.empty(len(vertex), dtype=dtype)
    for key, source in zip(
        dtype.names, ("x", "y", "z", "cos_angle", "obj_idx", "obj_tag"), strict=True
    ):
        points[key] = vertex[source]
    return points


def read_image(path: str) -> np.array:
    return cv2.imread(path, cv2.IMREAD_UNCHANGED)
