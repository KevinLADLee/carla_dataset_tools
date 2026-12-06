#!/usr/bin/python3
import argparse
import os
import time

import cv2
import glob
import sys
from pathlib import Path
import numpy as np
import yaml

from core.semantic_palette import CARLA_LABELS, TAG_BY_NAME


class YoloConfig:
    rectangle_pixels_min = 150
    color_pixels_min = 30


# Sensor tag IDs and downstream YOLO class indices are separate namespaces.
LABEL_LIST = [
    {'raw_value': tag, 'color': CARLA_LABELS[tag]['color'], 'coco_names_index': yolo_id}
    for tag, yolo_id in ((TAG_BY_NAME['TrafficLight'], 9), (TAG_BY_NAME['TrafficSigns'], 80))
]

TL_LIGHT_LABEL = {'DEFAULT': 9,
                  'RED': 82,
                  'GREEN': 81}

# The public color list is ordered signs first, then lights.
LABEL_COLORS = np.array([CARLA_LABELS[TAG_BY_NAME[name]]['color'] for name in ('TrafficSigns', 'TrafficLight')])

COCO_NAMES = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
              'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
              'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella',
              'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
              'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
              'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana',
              'apple',
              'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
              'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
              'cell phone',
              'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors',
              'teddy bear',
              'hair drier', 'toothbrush', 'traffic sign', 'traffic light green', 'traffic light red']


def check_color(img, mask=None):
    """Classify illuminated pixels within one BGR traffic-light component."""
    hue, saturation, value = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    lit = (saturation >= 50) & (value >= 100)
    if mask is not None:
        lit &= mask
    # Small LED arrays can render as separated dots. Count their colored pixels
    # without blurring them together with the dark housing.
    red = np.count_nonzero(lit & ((hue <= 12) | (hue >= 170)))
    yellow = np.count_nonzero(lit & (hue > 12) & (hue < 40))
    green = np.count_nonzero(lit & (hue >= 40) & (hue <= 95))
    if red > YoloConfig.color_pixels_min and red > 1.5 * max(green, yellow):
        return TL_LIGHT_LABEL['RED']
    if green > YoloConfig.color_pixels_min and green > 1.5 * max(red, yellow):
        return TL_LIGHT_LABEL['GREEN']
    return TL_LIGHT_LABEL['DEFAULT']


def write_yaml(output_path):
    os.makedirs(output_path, exist_ok=True)
    dict_file = {
        'path': 'yolo_dataset',
        'train': 'images/train',
        'val': 'images/train',
        'test': '',
        'nc': len(COCO_NAMES),
        'names': COCO_NAMES
    }
    with open(f"{output_path}/yolov5_carla.yaml", 'w') as file:
        yaml.dump(dict_file, file)


def write_image(output_path: str, frame_id: str, image_rgb: np.array):
    image_dir = f"{output_path}/yolo_dataset/images/train"
    os.makedirs(image_dir, exist_ok=True)
    cv2.imwrite(f"{image_dir}/{frame_id}.jpg", image_rgb)


def write_label(output_path: str, frame_id: str, labels: list):
    label_dir = f"{output_path}/yolo_dataset/labels/train"
    os.makedirs(label_dir, exist_ok=True)
    with open(f"{label_dir}/{frame_id}.txt", "w") as f:
        for label in labels:
            f.write(label)
            f.write('\n')


def get_filename_from_fullpath(fullpath: str) -> str:
    filename = os.path.splitext(os.path.basename(fullpath))[0]
    return filename


def check_id(rgb_img_path, seg_img_path):
    img_name = get_filename_from_fullpath(rgb_img_path)
    seg_name = get_filename_from_fullpath(seg_img_path)
    if img_name != seg_name:
        print("Img name error: {} {}".format(img_name, seg_name))
        return False
    else:
        return True
