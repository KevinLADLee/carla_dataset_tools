#!/usr/bin/python3
import argparse
import math
import glob
import os
import json
import sys
import time
from multiprocessing.pool import Pool as ThreadPool
from pathlib import Path

import numpy as np
import open3d as o3d

sys.path.append(Path(__file__).parent.parent.as_posix())
from param import DATASET_PATH
from core.geometry import Transform
from core.types import WorldLabels
from core.recording_index import LabelFrames, inside, select_sensor, sensor_catalog
from label_tools.recordings import export_rigs, output_key, pose_transform, recording_path
from label_tools.kitti_object.kitti_object_data_loader import pinhole_matrix, read_image, read_pointcloud
from label_tools.kitti_object.kitti_object_helper import (
    bbox_to_o3d_bbox_in_target_coordinate, cal_occlusion, cal_truncated, generate_kitti_labels, is_valid_distance,
    project_point_to_image, transform_lidar_point_to_cam, write_calib, write_image, write_label, write_pointcloud,
)


KITTI_RGB = {'sensor.camera.rgb', 'sensor.camera.rt_lens'}
KITTI_LIDAR = {'sensor.lidar.ray_cast', 'sensor.lidar.hss_lidar'}


def gather_rawdata_to_dataframe(record_name, vehicle_name, lidar_path=None, camera_path=None):
    root = recording_path(record_name)
    rig = inside(root, vehicle_name)
    sensors = sensor_catalog(root).get(vehicle_name, {})
    if camera_path is None:
        lenses = {}
        for name, kind in sensors.items():
            if kind in KITTI_RGB:
                meta = json.loads((inside(rig, name) / 'sensor_metadata.json').read_text())
                default = 'pinhole' if kind == 'sensor.camera.rgb' else 'unknown'
                lenses[name] = meta['camera_info'].get('camera_model', default)
        choices = {name: sensors[name] for name, model in lenses.items() if model == 'pinhole'}
        if not choices:
            raise ValueError(f'{vehicle_name}: KITTI requires pinhole RGB, available models: {lenses}')
        camera = select_sensor(choices, 'image_2' if 'image_2' in choices else None, KITTI_RGB, 'KITTI pinhole RGB')
    else:
        camera = select_sensor(sensors, camera_path, KITTI_RGB, 'KITTI pinhole RGB')
    matrix = pinhole_matrix(inside(rig, camera))
    if lidar_path is None and sensors.get('velodyne') in KITTI_LIDAR:
        lidar_path = 'velodyne'
    lidar = select_sensor(sensors, lidar_path, KITTI_LIDAR, 'KITTI intensity LiDAR')
    reader = LabelFrames(root, vehicle_name, [camera, lidar], world=True)
    rows = []
    for frame in reader.clock:
        row = reader.read(frame)
        rows.append(dict(frame=frame, timestamp=row['timestamp'], object_labels_path=str(row['object_labels_path']),
                         camera_matrix=matrix, camera_rawdata_path=str(row['files'][camera]),
                         camera_pose=pose_transform(row['poses'][camera]), lidar_rawdata_path=str(row['files'][lidar]),
                         lidar_pose=pose_transform(row['poses'][lidar])))
    return rows


def generate_image_sets(path_to_kitti_object: str):
    calib_data_list = sorted(glob.glob(f"{path_to_kitti_object}/training/calib/*.txt"))
    image_sets = []
    for item in calib_data_list:
        frame_id = os.path.splitext(os.path.split(item)[-1])[0]
        image_sets.append(f"{frame_id}\n")
    image_sets_dir = f"{path_to_kitti_object}/ImageSets"
    os.makedirs(image_sets_dir, exist_ok=True)
    with open(f"{image_sets_dir}/train.txt", 'w') as file:
        file.writelines(image_sets)
    with open(f"{image_sets_dir}/val.txt", 'w') as file:
        file.writelines(image_sets)


class KittiObjectLabelTool:
    def __init__(self, record_name, vehicle_name, rawdata_list: list, output_dir=None):
        self.record_name = record_name
        self.vehicle_name = vehicle_name
        self.rawdata_list = rawdata_list
        self.range_max = 150.0
        self.range_min = 1.0
        self.points_min = 10
        self.output_dir = output_dir

    def process(self):
        debug = False
        if not debug:
            start = time.time()
            thread_pool = ThreadPool()
            thread_pool.starmap(self.process_frame, enumerate(self.rawdata_list))
            thread_pool.close()
            thread_pool.join()

            if self.output_dir == '':
                output_dir = f"{DATASET_PATH}/{self.record_name}/{self.vehicle_name}/kitti_object"
            else:
                output_dir = f"{DATASET_PATH}/{self.output_dir}/kitti_object"
            generate_image_sets(output_dir)
            print("Cost: {:0<3f}s".format(time.time() - start))
        else:
            start = time.time()
            for index, frame in enumerate(self.rawdata_list):
                self.process_frame(index, frame)
            if self.output_dir == '':
                output_dir = f"{DATASET_PATH}/{self.record_name}/{self.vehicle_name}/kitti_object"
            else:
                output_dir = f"{DATASET_PATH}/{self.output_dir}/kitti_object"
            generate_image_sets(output_dir)
            print("Cost: {:0<3f}s".format(time.time()-start))

    def process_frame(self, index, frame):
        index = "{:0>6d}".format(index)
        frame_id = "{:0>6d}".format(frame['frame'])
        lidar_trans: Transform = frame['lidar_pose']
        cam_trans: Transform = frame['camera_pose']
        cam_mat = np.asarray(frame['camera_matrix'])

        image = read_image(frame['camera_rawdata_path'])

        pointcloud_raw = read_pointcloud(frame['lidar_rawdata_path'])
        o3d_pcd = o3d.geometry.PointCloud()
        o3d_pcd.points = o3d.utility.Vector3dVector(pointcloud_raw[:, 0:3])

        # Load object labels from pickle data
        with open(frame['object_labels_path'], 'rb') as pkl_file:
            objects_labels = WorldLabels(pkl_file).load()
        if any(obj.frame != frame['frame'] or not math.isclose(obj.timestamp, frame['timestamp'], rel_tol=0,
                                                               abs_tol=1e-6) for obj in objects_labels):
            raise ValueError(f"Stale world objects at frame {frame['frame']}")

        # Transform matrix to transform object from lidar to camera coordinate
        T_lc = np.matmul(cam_trans.get_inverse_matrix(), lidar_trans.get_matrix())

        bbox_list_3d = []
        bbox_list_2d = []
        kitti_labels = []
        for label in objects_labels:
            # Kitti Object - Type
            if label.label_type == 'vehicle':
                label_type = 'Car'
            elif label.label_type:
                label_type = 'Pedestrian'
            else:
                label_type = 'DontCare'

            if not is_valid_distance(lidar_trans.location, label.transform.location):
                continue

            # Convert object label to open3d bbox type in lidar coordinate
            o3d_bbox = bbox_to_o3d_bbox_in_target_coordinate(label, lidar_trans)

            # Check lidar points in bbox
            occlusion = cal_occlusion(o3d_pcd, o3d_bbox)
            if occlusion < 0:
                continue

            # Get image dimensions
            img_height, img_width = image.shape[0], image.shape[1]

            # Transform bbox vertices to camera coordinate and project to 2D
            vertex_points = np.asarray(o3d_bbox.get_box_points())
            valid_projections = []
            visible_vertices = 0

            for p in vertex_points:
                p_c = transform_lidar_point_to_cam(p, lidar_trans, cam_trans)

                # Check depth: skip points behind camera
                if p_c[2] <= 0:
                    continue

                # Project to image (may return None)
                p_uv = project_point_to_image(p_c, cam_mat)
                if p_uv is None:
                    continue

                valid_projections.append(p_uv)

                # Check if projection is within image bounds
                if 0 <= p_uv[0] < img_width and 0 <= p_uv[1] < img_height:
                    visible_vertices += 1

            # Filter 1: At least 2 vertices must be visible in image
            if visible_vertices < 2:
                continue

            # Filter 2: At least 4 valid projections required for valid bbox
            if len(valid_projections) < 4:
                continue

            # Calculate 2D bbox from valid projections
            bbox_points_2d_x = [p[0] for p in valid_projections]
            bbox_points_2d_y = [p[1] for p in valid_projections]

            x_min = min(bbox_points_2d_x)
            x_max = max(bbox_points_2d_x)
            y_min = min(bbox_points_2d_y)
            y_max = max(bbox_points_2d_y)

            # Validate bbox dimensions
            bbox_width = x_max - x_min
            bbox_height = y_max - y_min
            bbox_area = bbox_width * bbox_height

            # Filter 3: Bbox must have valid dimensions
            if bbox_width <= 0 or bbox_height <= 0:
                continue

            # Filter 4: Minimum height requirement (KITTI standard: 25 pixels)
            if bbox_height < 25:
                continue

            # Filter 5: Minimum area requirement
            if bbox_area < 100:
                continue

            # Filter 6: Bbox must be at least partially within image bounds
            if x_max < 0 or x_min >= img_width or y_max < 0 or y_min >= img_height:
                continue

            bbox_2d = [x_min, y_min, x_max, y_max]

            # Calculate truncation
            truncated = cal_truncated(img_height, img_width, bbox_2d)

            # Transform bbox to camera coordinate for final checks
            o3d_bbox_cam = bbox_to_o3d_bbox_in_target_coordinate(label, cam_trans)

            # Filter 7: Object must be in front of camera (using z-axis in camera coordinate)
            if o3d_bbox_cam.center[2] <= 0:
                continue

            # KITTI's local length axis is (cos(ry), 0, -sin(ry)) in optical coordinates.
            # The box may have its own rotation relative to the CARLA actor.
            forward = o3d_bbox_cam.R[:, 0]
            rotation_y = math.atan2(-forward[2], forward[0])
            x, _, z = o3d_bbox_cam.center
            alpha = rotation_y - math.atan2(x, z)
            alpha = math.atan2(math.sin(alpha), math.cos(alpha))

            kitti_label = generate_kitti_labels(label_type, truncated, occlusion, alpha,
                                                bbox_2d, o3d_bbox_cam, rotation_y)

            kitti_labels.append(kitti_label)
            bbox_list_3d.append(o3d_bbox_cam)
            bbox_list_2d.append(bbox_2d)

        # Preview each frame label result
        # if index < 35:
        #     return
        # o3d_pcd.rotate(T_lc[0:3, 0:3], np.array([0, 0, 0]))
        # o3d_pcd.translate(T_lc[0:3, 3])
        # cam_coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10.0)
        # preview_obj = [o3d_pcd, cam_coord]
        # if len(bbox_list_3d) <= 0:
        #     return
        # for bbox3d in bbox_list_3d:
        #     center = np.asarray(bbox3d.center)
        #     box_coord = o3d.geometry.TriangleMesh.create_coordinate_frame(origin=center)
        #     box_coord.rotate(bbox3d.R)
        #     preview_obj.append(box_coord)
        #     preview_obj.append(bbox3d)
        # print(frame_id)
        # o3d.visualization.draw_geometries(preview_obj)

        # Output dataset in kitti format
        if self.output_dir == '':
            output_dir = f"{DATASET_PATH}/{self.record_name}/{self.vehicle_name}/kitti_object/training"
        else:
            output_dir = f"{DATASET_PATH}/{self.output_dir}/kitti_object/training"
        write_calib(output_dir, index, lidar_trans, cam_trans, cam_mat)
        write_label(output_dir, index, kitti_labels)
        write_image(output_dir, index, image)
        write_pointcloud(output_dir, index, pointcloud_raw)


def main():
    argparser = argparse.ArgumentParser(description=__doc__)
    argparser.add_argument(
        '--record', '-r',
        required=True,
        help='Rawdata Record ID. e.g. record_2022_0113_1337'
    )
    argparser.add_argument(
        '--vehicle', '-v',
        default='all',
        help='Vehicle name. e.g. `vehicle.tesla.model3_1`. Default to all vehicles. '
    )
    argparser.add_argument(
        '--lidar', '-l',
        default=None,
        help='Lidar name. e.g. sensor.lidar.ray_cast_4'
    )
    argparser.add_argument(
        '--camera', '-c',
        default=None,
        help='Camera name. e.g. sensor.camera.rgb_2'
    )
    argparser.add_argument(
        '--output_dir', '-o',
        default='',
        help='Output dir in dataset folder'
    )

    args = argparser.parse_args()

    try:
        rigs = list(export_rigs(args.record, args.vehicle, KITTI_RGB, paired_types=KITTI_LIDAR))
        if args.output_dir and len(rigs) != 1:
            raise ValueError('--output_dir requires a single recording and rig')
        for run, actor in rigs:
            rawdata = gather_rawdata_to_dataframe(run, actor, args.lidar, args.camera)
            print(f'Process {run} - {actor}')
            KittiObjectLabelTool(output_key(run), actor, rawdata, args.output_dir).process()
    except (ValueError, OSError, KeyError) as exc:
        argparser.exit(1, f'KITTI export failed: {exc}\n')


if __name__ == '__main__':
    main()
