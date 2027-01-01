#!/usr/bin/python3
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import open3d as o3d

sys.path.append(Path(__file__).parent.parent.as_posix())
from core.recording_index import inside, select_sensor, sensor_catalog
from core.types import WorldLabels
from label_tools import recordings
from label_tools.kitti_object.kitti_object_data_loader import (
    pinhole_matrix,
    read_image,
    read_pointcloud,
    sensor_rows,
)
from label_tools.kitti_object.kitti_object_helper import (
    bbox_to_o3d_bbox_in_target_coordinate,
    cal_occlusion,
    cal_truncated,
    generate_kitti_labels,
    is_valid_distance,
    project_point_to_image,
    write_calib,
    write_image,
    write_label,
    write_pointcloud,
)
from label_tools.kitti_object.kitti_object_helper import (
    transform_lidar_point_to_cam as transform_lidar_point_to_cam,
)
from param import DATASET_PATH

KITTI_RGB = recordings.RGB_TYPES
KITTI_LIDAR = {"sensor.lidar.ray_cast", "sensor.lidar.hss_lidar"}


def gather_rawdata_to_dataframe(
    record_name, vehicle_name, lidar_path=None, camera_path=None
):
    root = recordings.recording_path(record_name)
    rig = inside(root, vehicle_name)
    sensors = sensor_catalog(root).get(vehicle_name, {})
    choices = sensors
    if camera_path is None:
        models = {
            name: recordings.camera_model(
                recordings.sensor_metadata(rig, name)["camera_info"], kind
            )
            for name, kind in sensors.items()
            if kind in KITTI_RGB
        }
        choices = {name: sensors[name] for name in models if models[name] == "pinhole"}
        if not choices:
            raise ValueError(
                f"{vehicle_name}: KITTI requires pinhole RGB, available models: {models}"
            )
        if "image_2" in choices:
            camera_path = "image_2"
    camera = select_sensor(choices, camera_path, KITTI_RGB, "KITTI pinhole RGB")
    matrix = pinhole_matrix(inside(rig, camera))
    if lidar_path is None and sensors.get("velodyne") in KITTI_LIDAR:
        lidar_path = "velodyne"
    lidar = select_sensor(sensors, lidar_path, KITTI_LIDAR, "KITTI intensity LiDAR")
    return sensor_rows(
        root, vehicle_name, dict(camera=camera, lidar=lidar), matrix, world=True
    )


def generate_image_sets(path_to_kitti_object: str):
    root = Path(path_to_kitti_object)
    calibration = sorted((root / "training/calib").glob("*.txt"))
    names = "".join(f"{p.stem}\n" for p in calibration if not p.name.startswith("."))
    directory = root / "ImageSets"
    directory.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        (directory / f"{split}.txt").write_text(names)


def _project_box(box, lidar_to_camera, intrinsics, width, height):
    """Keep KITTI boxes with four projections and at least two visible corners."""
    points = (lidar_to_camera @ np.append(p, 1.0) for p in box.get_box_points())
    pixels = [
        xy for p in points if (xy := project_point_to_image(p, intrinsics)) is not None
    ]
    if (
        len(pixels) < 4
        or sum(0 <= x < width and 0 <= y < height for x, y in pixels) < 2
    ):
        return None
    x0, y0 = np.min(pixels, axis=0)
    x1, y1 = np.max(pixels, axis=0)
    # The visible corners guarantee intersection with the image.
    if x1 <= x0 or y1 - y0 < 25 or (x1 - x0) * (y1 - y0) < 100:
        return None
    return [x0, y0, x1, y1]


class KittiObjectLabelTool:
    def __init__(self, record_name, vehicle_name, rawdata_list: list, output_dir=None):
        self.record_name, self.vehicle_name = record_name, vehicle_name
        self.rawdata_list, self.output_dir = rawdata_list, output_dir
        self.range_min, self.range_max, self.points_min = 1.0, 150.0, 10

    @property
    def _destination(self):
        key = (
            f"{self.record_name}/{self.vehicle_name}"
            if self.output_dir == ""
            else self.output_dir
        )
        return f"{DATASET_PATH}/{key}/kitti_object"

    def process(self):
        start = time.time()
        with Pool() as pool:
            pool.starmap(self.process_frame, enumerate(self.rawdata_list))
        generate_image_sets(self._destination)
        print("Cost: {:0<3f}s".format(time.time() - start))

    def process_frame(self, index, frame):
        index = f"{index:0>6d}"
        frame_id = frame["frame"]
        if not isinstance(frame_id, (int, np.integer)):
            raise ValueError(f"Invalid frame ID: {frame_id!r}")
        lidar, camera = frame["lidar_pose"], frame["camera_pose"]
        intrinsics = np.asarray(frame["camera_matrix"])
        image = read_image(frame["camera_rawdata_path"])
        points = read_pointcloud(frame["lidar_rawdata_path"])
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points[:, :3]))
        with open(frame["object_labels_path"], "rb") as pkl_file:
            objects_labels = WorldLabels(pkl_file).load()
        if any(
            obj.frame != frame_id
            or not math.isclose(
                obj.timestamp, frame["timestamp"], rel_tol=0, abs_tol=1e-6
            )
            for obj in objects_labels
        ):
            raise ValueError(f"Stale world objects at frame {frame_id}")
        lidar_to_camera = camera.get_inverse_matrix() @ lidar.get_matrix()
        height, width = image.shape[:2]
        labels = []
        for label in objects_labels:
            if not is_valid_distance(lidar.location, label.transform.location):
                continue
            box = bbox_to_o3d_bbox_in_target_coordinate(label, lidar)
            occlusion = cal_occlusion(cloud, box)
            if occlusion < 0:
                continue
            rect = _project_box(box, lidar_to_camera, intrinsics, width, height)
            if rect is None:
                continue
            box = bbox_to_o3d_bbox_in_target_coordinate(label, camera)
            x, _, z = box.center
            if z <= 0:
                continue
            # The box's own rotation contributes to the optical length axis.
            forward = box.R[:, 0]
            yaw = math.atan2(-forward[2], forward[0])
            angle = yaw - math.atan2(x, z)
            alpha = math.atan2(math.sin(angle), math.cos(angle))
            kind = label.label_type
            name = "Car" if kind == "vehicle" else "Pedestrian" if kind else "DontCare"
            truncated = cal_truncated(height, width, rect)
            line = generate_kitti_labels(
                name, truncated, occlusion, alpha, rect, box, yaw
            )
            labels.append(line)
        training = f"{self._destination}/training"
        write_calib(training, index, lidar, camera, intrinsics)
        write_label(training, index, labels)
        write_image(training, index, image)
        write_pointcloud(training, index, points)


def main():
    argparser = recordings.export_parser(__doc__)
    argparser.add_argument(
        "--lidar", "-l", help="Lidar name. e.g. sensor.lidar.ray_cast_4"
    )
    argparser.add_argument(
        "--camera", "-c", help="Camera name. e.g. sensor.camera.rgb_2"
    )
    argparser.add_argument(
        "--output_dir", "-o", default="", help="Output dir in dataset folder"
    )
    args = argparser.parse_args()
    try:
        rigs = list(
            recordings.export_rigs(
                args.record, args.vehicle, KITTI_RGB, paired_types=KITTI_LIDAR
            )
        )
        if args.output_dir and len(rigs) != 1:
            raise ValueError("--output_dir requires a single recording and rig")
        for run, actor in rigs:
            rawdata = gather_rawdata_to_dataframe(run, actor, args.lidar, args.camera)
            print(f"Process {run} - {actor}")
            KittiObjectLabelTool(
                recordings.output_key(run), actor, rawdata, args.output_dir
            ).process()
    except (ValueError, OSError, KeyError) as exc:
        argparser.exit(1, f"KITTI export failed: {exc}\n")


if __name__ == "__main__":
    main()
