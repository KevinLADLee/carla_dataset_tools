#!/usr/bin/python3
import csv
import os
import sys
import time
from enum import Enum
from functools import cache
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import open3d as o3d

sys.path.append(Path(__file__).parent.parent.as_posix())
from core.semantic_palette import PALETTE_RGB, UNKNOWN_RGB
from core.verification.nonvisual import RADAR_FIELDS
from label_tools.kitti_object.kitti_object_data_loader import read_pointcloud
from param import ROOT_PATH
from tools._kitti_view import KITTI_COLORS, parse_label
from tools._view_cli import example_parser, trace_error

INTENSITY_MIN = 0.01
INTENSITY_SCALE = -0.004 * 100
LABEL_COLORS = PALETTE_RGB / 255.0  # Open3D uses RGB floats in [0, 1].


@cache
def intensity_colormap():
    """OpenCV returns BGR bytes. Open3D expects normalized RGB values."""
    ramp = np.arange(256, dtype=np.uint8).reshape(-1, 1)
    bgr = cv2.applyColorMap(ramp, cv2.COLORMAP_INFERNO)
    return np.linspace(0.0, 1.0, len(ramp)), bgr[:, 0, ::-1] / 255.0


class PointcloudType(Enum):
    LIDAR = 0
    SEMANTIC_LIDAR = 1
    RADAR = 2
    KITTI = 3


def load_radar_csv(path) -> np.ndarray:
    """Read sensor-local XYZ without re-projecting the recorded polar angles."""
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        if next(rows, None) != RADAR_FIELDS:
            raise ValueError(f"Unexpected radar CSV header in {path}")
        values = np.asarray(list(rows), dtype=np.float64)
    if not len(values):
        return np.empty((0, 3), dtype=np.float64)
    if values.shape[1] != len(RADAR_FIELDS):
        raise ValueError(f"Unexpected radar column count in {path}")
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite radar observation in {path}")
    return values[:, :3]


def load_kitti_bin(bin_path: str) -> np.ndarray:
    """Return float32 (x, y, z, intensity) rows."""
    try:
        return np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
    except Exception as e:
        raise RuntimeError(f"Failed to load KITTI bin file {bin_path}: {e}")


def load_ply_lidar(ply_path: str) -> np.ndarray:
    """Load xyz with optional intensity, or a structured semantic point cloud."""
    try:
        return read_pointcloud(ply_path, allow_xyz=True)
    except Exception as e:
        raise RuntimeError(f"Failed to load PLY file {ply_path}: {e}")


def load_kitti_calib(calib_path: str) -> dict:
    """Load KITTI projection, rectification and LiDAR-to-camera matrices."""
    rows = _kitti_rows(calib_path, "calibration", _matrix)
    return {k: v for k, v in rows if v is not None}


def _matrix(parts):
    key, values = parts[0].rstrip(":"), list(map(float, parts[1:]))
    if key == "Tr_velo_to_cam" or key.startswith("P"):
        return key, np.array(values).reshape(3, 4)
    if key == "R0_rect":
        return key, np.array(values).reshape(3, 3)
    return key, None


def _kitti_rows(path, name, parse, minimum=2):
    """The 3D viewer tolerates missing annotations and skips incomplete lines."""
    if not os.path.exists(path):
        return []
    try:
        with open(path) as stream:
            rows = map(str.split, stream)
            return [parse(fields) for fields in rows if len(fields) >= minimum]
    except Exception as e:
        print(f"Warning: Failed to parse {name} file {path}: {e}")
        return []


def load_kitti_label(label_path: str) -> list:
    return _kitti_rows(label_path, "label", parse_label, 15)


def create_3d_bbox(
    label: dict, calib: Optional[dict] = None
) -> o3d.geometry.OrientedBoundingBox:
    """Transform a box and its axes from the rectified camera frame into LiDAR coordinates."""
    (height, width, length), (x, y, z) = label["dimensions"], label["location"]
    center = np.array([x, y - height / 2, z])  # KITTI Y points down.
    c, s = np.cos(label["rotation_y"]), np.sin(label["rotation_y"])
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    if calib and "Tr_velo_to_cam" in calib:
        transform = np.eye(4)
        transform[:3] = calib.get("R0_rect", np.eye(3)) @ calib["Tr_velo_to_cam"]
        inverse = np.linalg.inv(transform)
        center = (inverse @ np.append(center, 1.0))[:3]
        rotation = inverse[:3, :3] @ rotation
    else:
        print("Warning: No calibration data, bbox might be in wrong coordinate system")
    bbox = o3d.geometry.OrientedBoundingBox(
        center, rotation, np.array([length, height, width])
    )
    bbox.color = KITTI_COLORS.get(label["type"], (1.0, 1.0, 0.0))
    return bbox


class LidarVisualizer:
    def __init__(self, pointcloud_type: PointcloudType, source: str):
        self.pointcloud_type, self.source = pointcloud_type, source
        self.pcd = o3d.geometry.PointCloud()

    def _load_frame(self, path):
        reader = {".ply": load_ply_lidar, ".bin": load_kitti_bin}.get(path.suffix)
        if self.pointcloud_type == PointcloudType.RADAR:
            reader = load_radar_csv
        if not reader:
            raise ValueError(f"Unsupported point cloud file: {path}")
        if not self.numpy_to_o3d(reader(str(path))):
            raise ValueError(f"Cannot display {path} as {self.pointcloud_type.name}")

    def visualize(self):
        """Visualize point cloud data with optional 3D bounding boxes."""
        source = Path(self.source)
        kitti = self.pointcloud_type == PointcloudType.KITTI
        if source.is_file():
            try:
                self._load_frame(source)
                boxes = self._load_kitti_labels_for_file(self.source) if kitti else []
                o3d.visualization.draw_geometries([self.pcd, *boxes])
            except Exception as e:
                print(f"Error loading file {self.source}: {e}")
                raise
            return
        if self.pointcloud_type == PointcloudType.RADAR:
            # Exclude poses.csv and other tables. Packet names are frame numbers.
            packets = (p for p in source.glob("*.csv") if p.stem.isdecimal())
            files = sorted(packets, key=lambda p: int(p.stem))
        else:
            files = sorted(source.glob("*.bin" if kitti else "*.ply"))
        if not files:
            raise ValueError(f"No point cloud files found in {self.source}")
        vis = o3d.visualization.Visualizer()
        if not vis.create_window(window_name="Carla Lidar"):
            raise RuntimeError("Cannot open the Open3D window")
        options = vis.get_render_option()
        options.point_size = 1
        options.show_coordinate_frame = True
        self.add_open3d_axis(vis)
        print(f"Found {len(files)} files to visualize")
        boxes = []
        added = False
        try:
            for file in files:
                self._load_frame(file)
                if not added and self.pcd.has_points():
                    vis.add_geometry(self.pcd)
                    added = True
                if added:
                    vis.update_geometry(self.pcd)
                if kitti:
                    for box in boxes:
                        vis.remove_geometry(box, reset_bounding_box=False)
                    # Remove these boxes when the next frame arrives, even if it is empty.
                    boxes = self._load_kitti_labels_for_file(file)
                    for box in boxes:
                        vis.add_geometry(box, reset_bounding_box=False)
                if not vis.poll_events():
                    break
                vis.update_renderer()
                time.sleep(0.1)
        finally:
            vis.destroy_window()

    def _load_kitti_labels_for_file(self, point_cloud_path: str) -> list:
        path = Path(point_cloud_path)
        label_path, calib_path = (
            path.parent.parent / d / f"{path.stem}.txt" for d in ("label_2", "calib")
        )
        if not label_path.exists():
            return []
        calib = load_kitti_calib(str(calib_path)) if calib_path.exists() else None
        if calib == {}:
            print(f"Warning: Failed to load calibration from {calib_path}")
        boxes = []
        for label in load_kitti_label(str(label_path)):
            if label["type"] == "DontCare":
                continue
            try:
                boxes.append(create_3d_bbox(label, calib))
            except Exception as e:
                print(f"Warning: Failed to create bbox for {label['type']}: {e}")
        return boxes

    def numpy_to_o3d(self, numpy_cloud):
        """Update the displayed cloud in place. Return whether conversion succeeded."""
        if numpy_cloud is None:
            return False
        if len(numpy_cloud) == 0:
            # A valid zero-return packet must not display the previous frame.
            self.pcd.clear()
            return True
        try:
            cloud = numpy_cloud
            if self.pointcloud_type in (PointcloudType.LIDAR, PointcloudType.KITTI):
                points = cloud[:, :3]
                intensity = np.maximum(cloud[:, -1], INTENSITY_MIN)
                scale, palette = intensity_colormap()
                decay = np.log(np.exp(INTENSITY_SCALE))
                levels = np.clip(1.0 - np.log(intensity) / decay, 0.0, 1.0)
                colors = np.column_stack(
                    [np.interp(levels, scale, c) for c in palette.T]
                )
            elif self.pointcloud_type == PointcloudType.SEMANTIC_LIDAR:
                points = np.column_stack([cloud[k] for k in "xyz"])
                labels = cloud["ObjTag"]
                known = (labels >= 0) & (labels < len(LABEL_COLORS))
                colors = np.full((len(labels), 3), np.asarray(UNKNOWN_RGB) / 255.0)
                colors[known] = LABEL_COLORS[labels[known]]
            elif self.pointcloud_type == PointcloudType.RADAR:
                points, colors = cloud[:, :3], None
            else:
                print(f"Unknown pointcloud type: {self.pointcloud_type}")
                return False
            self.pcd.points = o3d.utility.Vector3dVector(points)
            if colors is not None:
                self.pcd.colors = o3d.utility.Vector3dVector(colors)
            return True
        except Exception as e:
            print(f"Error converting numpy cloud to Open3D: {e}")
            return False

    def add_open3d_axis(self, vis):
        axis = o3d.geometry.LineSet()
        axis.points = o3d.utility.Vector3dVector(np.vstack([np.zeros(3), np.eye(3)]))
        axis.lines = o3d.utility.Vector2iVector(np.array([[0, 1], [0, 2], [0, 3]]))
        axis.colors = o3d.utility.Vector3dVector(np.eye(3))
        vis.add_geometry(axis)


def main():
    argparser = example_parser(
        "Visualize LiDAR point clouds with optional 3D bounding boxes",
        "python tools/viz_lidar.py",
        (
            "Visualize raw CARLA lidar data (single file)",
            "--type lidar --source raw_data/record_XXX/ego_vehicle/lidar/0000000001.ply",
        ),
        (
            "Visualize radar frames (or pass a single numbered CSV)",
            "--type radar --source raw_data/record_XXX/ego/radar",
        ),
        (
            "Visualize KITTI format with 3D bboxes (single file)",
            "--type kitti --source dataset/record_XXX/vehicle/kitti_object/training/velodyne/000001.bin",
        ),
        (
            "Visualize KITTI format directory (animation with bboxes)",
            "--type kitti --source dataset/record_XXX/vehicle/kitti_object/training/velodyne",
        ),
    )
    types = {item.name.lower(): item for item in PointcloudType}
    argparser.add_argument(
        "--type",
        default="lidar",
        choices=types,
        help="Type of point cloud: lidar (raw CARLA), semantic_lidar, radar, or kitti (with 3D labels)",
    )
    argparser.add_argument(
        "--source",
        required=True,
        help="File (.ply/.bin/radar .csv) or folder containing point clouds to visualize",
    )
    args = argparser.parse_args()
    source = args.source
    if not os.path.exists(source):
        source = os.path.join(ROOT_PATH, args.source)
    if not os.path.exists(source):
        print(f"Error: File or folder not found: {args.source}")
        sys.exit(1)
    print(f"Point cloud type: {args.type}\nReading data from: {source}")
    try:
        LidarVisualizer(types[args.type], source).visualize()
    except KeyboardInterrupt:
        print("\nVisualization interrupted by user")
    except Exception as e:
        sys.exit(trace_error(f"Error during visualization: {e}"))


if __name__ == "__main__":
    main()
