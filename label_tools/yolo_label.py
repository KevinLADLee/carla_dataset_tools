#!/usr/bin/python3
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
from pathlib import Path
from multiprocessing import Pool as ProcessPool

sys.path.append(Path(__file__).resolve().parent.parent.as_posix())  # repo path
from param import DATASET_PATH
from label_tools.yolov5.yolov5_helper import (
    LABEL_LIST, TL_LIGHT_LABEL, YoloConfig, check_color, get_filename_from_fullpath, write_image, write_label, write_yaml,
)

from core.recording_index import LabelFrames, inside, select_sensor, sensor_catalog
from label_tools.recordings import export_rigs, output_key, pose_transform, recording_path

RGB_TYPES = {'sensor.camera.rgb', 'sensor.camera.rt_lens'}
SEMANTIC_TYPES = {'sensor.camera.semantic_segmentation'}


def gather_yolo_data(record_name, vehicle_name, rgb_camera_name=None, semantic_camera_name=None):
    """Pair calibrated RGB and semantic palette observations on the committed world clock."""
    root = recording_path(record_name)
    sensors = sensor_catalog(root).get(vehicle_name, {})
    if SEMANTIC_TYPES.isdisjoint(sensors.values()):
        raise ValueError(f'{vehicle_name}: YOLO requires a pixel-aligned semantic palette camera. '
                         'Instance reference images require separate projection and decoding.')
    rig = inside(root, vehicle_name)
    if semantic_camera_name is None and 'image_2_semantic' in sensors:
        semantic_camera_name = 'image_2_semantic'
    semantic = select_sensor(sensors, semantic_camera_name, SEMANTIC_TYPES, 'Semantic camera')
    seg_meta = json.loads((inside(rig, semantic) / 'sensor_metadata.json').read_text())
    choices = {}
    for name, kind in sensors.items():
        if kind in RGB_TYPES and (rgb_camera_name is None or rgb_camera_name == name):
            camera = json.loads((inside(rig, name) / 'sensor_metadata.json').read_text())
            if pixel_aligned(camera, seg_meta):
                choices[name] = kind
    if not choices:
        raise ValueError(f'{rgb_camera_name or "RGB cameras"}/{semantic}: incompatible projection or mount '
                         'for pixel-aligned YOLO labels')
    if rgb_camera_name is None and 'image_2' in choices:
        rgb_camera_name = 'image_2'
    rgb = select_sensor(choices, rgb_camera_name, RGB_TYPES, 'Pixel-aligned RGB camera')
    reader = LabelFrames(root, vehicle_name, [rgb, semantic])
    pairs = []
    for frame in reader.clock:
        row = reader.read(frame)
        pairs.append(dict(frame=frame, timestamp=row['timestamp'], rgb_image_path=str(row['files'][rgb]),
                          semantic_image_path=str(row['files'][semantic]), record_name=output_key(root),
                          vehicle_name=vehicle_name))
    return pairs


def pixel_aligned(rgb, semantic):
    first, second = (cam['camera_info'] for cam in (rgb, semantic))
    fields = ('width', 'height', 'fx', 'fy', 'cx', 'cy')
    default_model = 'unknown' if rgb['sensor_type'] == 'sensor.camera.rt_lens' else 'pinhole'
    if first.get('camera_model', default_model) != 'pinhole' or second.get('camera_model', 'pinhole') != 'pinhole':
        return False
    if not np.allclose([first[k] for k in fields], [second[k] for k in fields], rtol=0, atol=1e-6):
        return False
    # Compare rigid transforms as matrices so equivalent Euler representations match.
    poses = [pose_transform(cam['transform']['relative_to_parent']).get_matrix() for cam in (rgb, semantic)]
    return np.allclose(*poses, atol=1e-4, rtol=0)


class YoloLabelTool:
    def __init__(self):
        self.rec_pixels_min = 150
        self.color_pixels_min = 30
        self.debug = False

    def process(self, rawdata_list: list):
        if not rawdata_list:
            raise ValueError("No indexed RGB/semantic frames to export")
        start = time.time()
        with ProcessPool(processes=min(os.cpu_count() or 1, len(rawdata_list))) as pool:
            pool.starmap(self.process_frame, enumerate(rawdata_list))
        first = rawdata_list[0]
        write_yaml(f"{DATASET_PATH}/{first['record_name']}/{first['vehicle_name']}/yolo")
        print("cost: {:0<3f}s".format(time.time() - start))

        # start = time.time()
        # for index, frame in enumerate(rawdata_list):
        #     self.process_frame(index, frame)
        # print("cost: {:0<3f}s".format(time.time() - start))

    def process_frame(self, index, frame):
        rgb_img_path = frame['rgb_image_path']
        seg_img_path = frame['semantic_image_path']

        output_dir = f"{DATASET_PATH}/{frame['record_name']}/{frame['vehicle_name']}/yolo"
        frame_id = get_filename_from_fullpath(rgb_img_path)

        image_rgb = cv2.imread(rgb_img_path, cv2.IMREAD_COLOR)
        image_seg = cv2.imread(seg_img_path, cv2.IMREAD_UNCHANGED)
        if image_rgb is None or image_seg is None or image_rgb.shape[:2] != image_seg.shape[:2]:
            raise ValueError(f"Unreadable or differently sized cameras at frame {frame['frame']}: "
                             f"{rgb_img_path}, {seg_img_path}")
        image_seg = cv2.cvtColor(image_seg, cv2.COLOR_BGRA2RGB)
        height, width, _ = image_rgb.shape

        labels_all = []
        for label_info in LABEL_LIST:
            color = label_info['color']
            base_class = label_info['coco_names_index']
            mask = cv2.inRange(image_seg, color, color)
            count, components, stats, _ = cv2.connectedComponentsWithStats(mask)
            for component in range(1, count):
                x, y, w, h = map(int, stats[component, :4])
                if w * h < YoloConfig.rectangle_pixels_min or y + h >= height or x + w >= width:
                    continue
                class_id = base_class
                if base_class == TL_LIGHT_LABEL['DEFAULT']:
                    roi = np.s_[y:y + h, x:x + w]
                    class_id = check_color(image_rgb[roi], components[roi] == component)
                labels_all.append(f"{class_id} {(x + w / 2) / width} {(y + h / 2) / height} "
                                  f"{w / width} {h / height}")

        if len(labels_all) > 0:

            # print("Label output path: {}".format(self.label_out_path))
            write_image(output_dir, frame_id, image_rgb)
            write_label(output_dir, frame_id, labels_all)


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
        '--rgb_camera', '-c',
        default=None,
        help='Camera name. e.g. image_2'
    )
    argparser.add_argument(
        '--semantic_camera', '-s',
        default=None,
        help='Camera name. e.g. image_2_semantic'
    )

    args = argparser.parse_args()

    yolo_label_tool = YoloLabelTool()
    try:
        for run, actor in export_rigs(args.record, args.vehicle, RGB_TYPES, paired_types=SEMANTIC_TYPES):
            rawdata = gather_yolo_data(run, actor, args.rgb_camera, args.semantic_camera)
            print(f'Process {run} - {actor}')
            yolo_label_tool.process(rawdata)
    except (ValueError, OSError, KeyError) as exc:
        argparser.exit(1, f'YOLO export failed: {exc}\n')


if __name__ == '__main__':
    main()

