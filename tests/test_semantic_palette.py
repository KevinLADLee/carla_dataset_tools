import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import carla
import cv2
import numpy as np

from core.semantic_palette import CARLA_LABELS, PALETTE_RGB, UNKNOWN_RGB
from label_tools.yolov5.yolov5_helper import LABEL_LIST
from tools.capture_map_bev import MapBEVCapture
from tools.cast_ray_interactive_test import RayCastTester
from tools.viz_instance_segmentation import extract_instances, get_label_info
from tools.viz_lidar import LidarVisualizer, PointcloudType


class SemanticPaletteTests(unittest.TestCase):
    def test_release_table_and_python_enum(self):
        # SHA-256 of the 90 RGB bytes in tag order in CARLA 1.0's CityScapesPalette.h.
        self.assertEqual(hashlib.sha256(PALETTE_RGB.tobytes()).hexdigest(),
                         'e6069348977764886aaba567444019b179015d2f9b4e200af7bab241b837a28b')
        classes = {int(value): name for name, value in carla.CityObjectLabel.names.items() if name != 'Any'}
        self.assertEqual({tag: info['name'] for tag, info in CARLA_LABELS.items()}, classes)

    def test_ray_and_instance_colors(self):
        tester = RayCastTester.__new__(RayCastTester)
        for tag, rgb in enumerate(map(tuple, PALETTE_RGB.tolist())):
            label = carla.CityObjectLabel.values[tag]
            for value in (label, str(label)):
                color = tester.get_color_for_label(value)
                self.assertEqual((color.r, color.g, color.b), rgb)
            self.assertEqual(get_label_info(tag)['color'], rgb)
        wildcard = tester.get_color_for_label(carla.CityObjectLabel.Any)
        self.assertEqual((wildcard.r, wildcard.g, wildcard.b), UNKNOWN_RGB)
        self.assertNotIn(255, CARLA_LABELS)
        mask = np.array([[[0, 1, 29, 255]]], dtype=np.uint8)
        self.assertFalse(extract_instances(mask))
        rock, = extract_instances(mask, filter_background=False)
        self.assertEqual(rock['tag_info']['name'], 'Rock')
        self.assertEqual(rock['tag_info']['color'], (180, 130, 70))

    def test_lidar_intensity_colors_use_open3d_rgb_order(self):
        points = np.array([[1, 2, 3, 0], [4, 5, 6, 1]], dtype=np.float32)
        for kind in (PointcloudType.LIDAR, PointcloudType.KITTI):
            with self.subTest(kind=kind):
                viewer = LidarVisualizer(kind, '')
                self.assertTrue(viewer.numpy_to_o3d(points))
                np.testing.assert_array_equal(np.asarray(viewer.pcd.points), points[:, :3])
                rgb = np.rint(np.asarray(viewer.pcd.colors) * 255)
                np.testing.assert_array_equal(rgb, [[0, 0, 4], [252, 255, 164]])

    def test_lidar_full_width_tags_and_yolo_mapping(self):
        tags = list(range(30)) + [30, 255, 256]
        points = np.zeros(len(tags), dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('ObjTag', 'u4')])
        points['ObjTag'] = tags
        viewer = LidarVisualizer(PointcloudType.SEMANTIC_LIDAR, '')
        self.assertTrue(viewer.numpy_to_o3d(points))
        colors = np.rint(np.asarray(viewer.pcd.colors) * 255).astype(np.uint8)
        np.testing.assert_array_equal(colors[:30], PALETTE_RGB)
        np.testing.assert_array_equal(colors[30:], [UNKNOWN_RGB] * 3)
        self.assertEqual([(x['raw_value'], x['color'], x['coco_names_index']) for x in LABEL_LIST],
                         [(7, (250, 170, 30), 9), (8, (220, 220, 0), 80)])

    def test_semantic_bev_keeps_source_classes_including_tile_edges(self):
        roads, people = ((128, 64, 128, 255), (60, 20, 220, 255))  # BGRA
        stitcher = MapBEVCapture.__new__(MapBEVCapture)
        with TemporaryDirectory() as tmp:
            files = []
            for i, color in enumerate((roads, people)):
                path = str(Path(tmp) / f'{i}.png')
                self.assertTrue(cv2.imwrite(path, np.full((4, 4, 4), color, dtype=np.uint8)))
                files.append(path)
            image = stitcher.stitch_images(files, [(2, 2), (2, 4)], (0, 4, 0, 7), 4, 2, 4, 0.5, categorical=True)
        np.testing.assert_array_equal(image[1, :6], [roads] * 3 + [people] * 3)
        np.testing.assert_array_equal(image[0, :6], [roads] * 4 + [people] * 2)  # Equal edge weights.
        self.assertFalse(image[:, 6].any())  # No covering tile.
