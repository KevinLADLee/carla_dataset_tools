#!/usr/bin/python3
import os
import sys
import time
from multiprocessing import Pool as ProcessPool
from pathlib import Path

import cv2
import numpy as np

sys.path.append(Path(__file__).resolve().parent.parent.as_posix())  # repo path
from core.recording_index import inside, select_sensor, sensor_catalog
from label_tools import recordings
from label_tools.yolov5.yolov5_helper import (
    LABEL_LIST,
    TL_LIGHT_LABEL,
    YoloConfig,
    check_color,
    get_filename_from_fullpath,
    write_image,
    write_label,
    write_yaml,
)
from param import DATASET_PATH

RGB_TYPES = recordings.RGB_TYPES
SEMANTIC_TYPES = {"sensor.camera.semantic_segmentation"}


def gather_yolo_data(
    record_name, vehicle_name, rgb_camera_name=None, semantic_camera_name=None
):
    """Pair calibrated RGB and semantic palette observations on the committed world clock."""
    root = recordings.recording_path(record_name)
    sensors = sensor_catalog(root).get(vehicle_name, {})
    if SEMANTIC_TYPES.isdisjoint(sensors.values()):
        raise ValueError(
            f"{vehicle_name}: YOLO requires a pixel-aligned semantic palette camera. "
            "Instance reference images require separate projection and decoding."
        )
    rig = inside(root, vehicle_name)
    if semantic_camera_name is None and "image_2_semantic" in sensors:
        semantic_camera_name = "image_2_semantic"
    semantic = select_sensor(
        sensors, semantic_camera_name, SEMANTIC_TYPES, "Semantic camera"
    )
    seg_meta = recordings.sensor_metadata(rig, semantic)
    choices = {
        name: kind
        for name, kind in sensors.items()
        if kind in RGB_TYPES
        and rgb_camera_name in (None, name)
        and pixel_aligned(recordings.sensor_metadata(rig, name), seg_meta)
    }
    if not choices:
        raise ValueError(
            f"{rgb_camera_name or 'RGB cameras'}/{semantic}: incompatible projection or mount "
            "for pixel-aligned YOLO labels"
        )
    if rgb_camera_name is None and "image_2" in choices:
        rgb_camera_name = "image_2"
    rgb = select_sensor(choices, rgb_camera_name, RGB_TYPES, "Pixel-aligned RGB camera")
    key = recordings.output_key(root)
    return [
        dict(
            frame=row["frame"],
            timestamp=row["timestamp"],
            rgb_image_path=str(row["files"][rgb]),
            semantic_image_path=str(row["files"][semantic]),
            record_name=key,
            vehicle_name=vehicle_name,
        )
        for row in recordings.observations(root, vehicle_name, [rgb, semantic])
    ]


def pixel_aligned(rgb, semantic):
    first, second = (cam["camera_info"] for cam in (rgb, semantic))
    fields = ("width", "height", "fx", "fy", "cx", "cy")
    default = "unknown" if rgb["sensor_type"] == "sensor.camera.rt_lens" else "pinhole"
    if (
        first.get("camera_model", default) != "pinhole"
        or second.get("camera_model", "pinhole") != "pinhole"
    ):
        return False
    if not np.allclose(
        [first[k] for k in fields], [second[k] for k in fields], rtol=0, atol=1e-6
    ):
        return False
    # Compare rigid transforms as matrices so equivalent Euler representations match.
    poses = [
        recordings.pose_transform(cam["transform"]["relative_to_parent"]).get_matrix()
        for cam in (rgb, semantic)
    ]
    return np.allclose(*poses, atol=1e-4, rtol=0)


class YoloLabelTool:
    def __init__(self):
        self.rec_pixels_min, self.color_pixels_min = 150, 30
        self.debug = False

    def process(self, rawdata_list: list):
        if not rawdata_list:
            raise ValueError("No indexed RGB/semantic frames to export")
        start = time.time()
        with ProcessPool(processes=min(os.cpu_count() or 1, len(rawdata_list))) as pool:
            pool.starmap(self.process_frame, enumerate(rawdata_list))
        write_yaml(self._destination(rawdata_list[0]))
        print("cost: {:0<3f}s".format(time.time() - start))

    @staticmethod
    def _destination(frame):
        return f"{DATASET_PATH}/{frame['record_name']}/{frame['vehicle_name']}/yolo"

    def process_frame(self, index, frame):
        rgb_img_path = frame["rgb_image_path"]
        seg_img_path = frame["semantic_image_path"]
        output_dir = self._destination(frame)
        frame_id = get_filename_from_fullpath(rgb_img_path)
        image_rgb = cv2.imread(rgb_img_path, cv2.IMREAD_COLOR)
        image_seg = cv2.imread(seg_img_path, cv2.IMREAD_UNCHANGED)
        if (
            image_rgb is None
            or image_seg is None
            or image_rgb.shape[:2] != image_seg.shape[:2]
        ):
            raise ValueError(
                f"Unreadable or differently sized cameras at frame {frame['frame']}: "
                f"{rgb_img_path}, {seg_img_path}"
            )
        image_seg = cv2.cvtColor(image_seg, cv2.COLOR_BGRA2RGB)
        height, width, _ = image_rgb.shape
        labels_all = []
        for label_info in LABEL_LIST:
            color, base_class = label_info["color"], label_info["coco_names_index"]
            mask = cv2.inRange(image_seg, color, color)
            _, components, stats, _ = cv2.connectedComponentsWithStats(mask)
            # Row zero describes the background, not a labeled component.
            for component, rect in enumerate(stats[1:, :4], 1):
                x, y, w, h = map(int, rect)
                if (
                    w * h < YoloConfig.rectangle_pixels_min
                    or y + h >= height
                    or x + w >= width
                ):
                    continue
                class_id = base_class
                if base_class == TL_LIGHT_LABEL["DEFAULT"]:
                    roi = np.s_[y : y + h, x : x + w]
                    class_id = check_color(image_rgb[roi], components[roi] == component)
                labels_all.append(
                    f"{class_id} {(x + w / 2) / width} {(y + h / 2) / height} "
                    f"{w / width} {h / height}"
                )
        if labels_all:
            write_image(output_dir, frame_id, image_rgb)
            write_label(output_dir, frame_id, labels_all)


def main():
    argparser = recordings.export_parser(__doc__)
    argparser.add_argument("--rgb_camera", "-c", help="Camera name. e.g. image_2")
    argparser.add_argument(
        "--semantic_camera", "-s", help="Camera name. e.g. image_2_semantic"
    )
    args = argparser.parse_args()
    yolo_label_tool = YoloLabelTool()
    try:
        for run, actor in recordings.export_rigs(
            args.record, args.vehicle, RGB_TYPES, paired_types=SEMANTIC_TYPES
        ):
            rawdata = gather_yolo_data(
                run, actor, args.rgb_camera, args.semantic_camera
            )
            print(f"Process {run} - {actor}")
            yolo_label_tool.process(rawdata)
    except (ValueError, OSError, KeyError) as exc:
        argparser.exit(1, f"YOLO export failed: {exc}\n")


if __name__ == "__main__":
    main()
