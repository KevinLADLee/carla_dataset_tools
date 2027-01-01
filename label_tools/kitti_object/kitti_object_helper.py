from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import transforms3d.euler

from core.geometry import Location, Transform
from core.types import ObjectLabel


class Param:
    POINTS_MIN = 20
    RANGE_MIN = 1.0
    RANGE_MAX = 150.0


def transform_lidar_point_to_cam(point, lidar_trans: Transform, cam_trans: Transform):
    return (
        cam_trans.get_inverse_matrix()
        @ lidar_trans.get_matrix()
        @ np.append(point, 1.0)
    )


def project_point_to_image(point_in_cam, cam_mat: np.array):
    """Project a homogeneous camera point to integer pixels, excluding nonpositive depths."""
    if point_in_cam[2] <= 0:
        return None
    return (cam_mat @ (point_in_cam[:3] / point_in_cam[2]))[:2].astype(int)


def transform_o3d_bbox(
    o3d_bbox: o3d.geometry.OrientedBoundingBox, transform_mat: np.array
):
    o3d_bbox.rotate(transform_mat[0:3, 0:3], np.array([0, 0, 0]))
    o3d_bbox.translate(transform_mat[0:3, 3])
    return o3d_bbox


def bbox_to_o3d_bbox_in_target_coordinate(
    label: ObjectLabel, target_transform: Transform
):
    label_in_target = (
        target_transform.get_inverse_matrix() @ label.transform.get_matrix()
    )
    o3d_bbox = transform_o3d_bbox(label.bounding_box.to_open3d(), label_in_target)
    o3d_bbox.color = np.array([1.0, 0, 0])
    return o3d_bbox


def o3d_bbox_rotation_to_rpy(o3d_bbox: o3d.geometry.OrientedBoundingBox):
    return transforms3d.euler.mat2euler(o3d_bbox.R)


def cal_truncated(image_length, image_width, bbox_2d: list) -> float:
    """Fraction of the projected box outside the image. Degenerate boxes count as fully truncated."""
    x0, y0, x1, y1 = (bbox_2d[i] for i in range(4))
    area = (x1 - x0) * (y1 - y0)
    if area <= 0:
        return 1.0
    visible = (min(x1, image_width) - max(x0, 0)) * (min(y1, image_length) - max(y0, 0))
    return 1.0 - min(max(visible / area, 0.0), 1.0)


def cal_occlusion(
    pcd: o3d.geometry.PointCloud, bbox_3d: o3d.geometry.OrientedBoundingBox
):
    count = len(bbox_3d.get_point_indices_within_bounding_box(pcd.points))
    if count < Param.POINTS_MIN:
        return -1
    score = count + bbox_3d.center[0]
    if score < 125:
        return 2
    if score < 250:
        return 1
    return 0 if count > Param.POINTS_MIN else 2


def is_valid_distance(source_location: Location, target_location: Location):
    dist = np.linalg.norm(source_location.get_vector() - target_location.get_vector())
    return bool(Param.RANGE_MIN < dist < Param.RANGE_MAX)


def _output(output_dir, subdir, filename):
    directory = Path(f"{output_dir}/{subdir}")
    directory.mkdir(parents=True, exist_ok=True)
    return Path(f"{directory}/{filename}")


def write_pointcloud(output_dir: str, frame_id: str, lidar_data: np.array):
    lidar_data.tofile(_output(output_dir, "velodyne", f"{frame_id}.bin"))


def write_image(output_dir: str, frame_id: str, image: np.array):
    path = _output(output_dir, "image_2", f"{frame_id}.png")
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Failed to save KITTI image: {path}")


def write_label(output_dir, frame_id, kitti_labels):
    with _output(output_dir, "label_2", f"{frame_id}.txt").open("w") as file:
        file.writelines(kitti_labels)


def write_calib(
    output_dir,
    frame_id,
    lidar_trans: Transform,
    cam_trans: Transform,
    camera_mat: np.array,
):
    """Project Velodyne points as P_cam @ R0_rect @ Tr_velo_to_cam in KITTI row-major order."""
    projection = np.column_stack((camera_mat, np.zeros(3))).reshape(12)
    transform = cam_trans.get_inverse_matrix() @ lidar_trans.get_matrix()
    velo_to_cam = transform[:3].reshape(12).tolist()
    with _output(output_dir, "calib", f"{frame_id}.txt").open("w") as file:
        for i in range(4):
            print(f"P{i}:", *projection, end=" \n", file=file)
        print("R0_rect:", *np.eye(3).flat, end=" \n", file=file)
        print("Tr_velo_to_cam:", *velo_to_cam, end=" \n", file=file)


def generate_kitti_labels(
    label_type: str,
    truncated: float,
    occlusion: float,
    alpha: float,
    bbox_2d: list,
    bbox_3d: o3d.geometry.OrientedBoundingBox,
    rotation_y: float,
):
    # KITTI stores the bottom center. Optical Y points down.
    length, width, height = bbox_3d.extent
    x, y, z = bbox_3d.center
    fields = (label_type, truncated, occlusion, alpha)
    bounds = tuple(bbox_2d[i] for i in range(4))
    dimensions = height, width, length
    center = x, y + height / 2.0, z
    row = (*fields, *bounds, *dimensions, *center, rotation_y)
    return " ".join(map(format, row)) + " \n"
