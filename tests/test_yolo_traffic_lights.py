from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from label_tools.yolo_label import YoloLabelTool
from label_tools.yolov5.yolov5_helper import TL_LIGHT_LABEL, check_color
from tests.validate_yolo_traffic_lights import check_middle_lamp


class TrafficLightTests(TestCase):
    def test_stale_yellow_image_on_first_off_frame_fails_even_when_both_classes_are_nine(self):
        samples = []
        for i in range(24):
            yellow = i < 12
            row = dict(frame=i, phase_frame=i % 12 + 1, state='Yellow' if yellow else 'Off', exported=9)
            image = np.full((8, 8), 190 if yellow or i == 12 else 34, np.uint8)
            samples.append((row, image, np.ones_like(image, dtype=bool)))
        check_middle_lamp(samples)
        self.assertEqual([r['frame'] for r, _, _ in samples if not r['middle_lamp_ok']], [12])

    def test_each_component_gets_its_own_state_in_both_scan_orders(self):
        connected_components = cv2.connectedComponentsWithStats

        def reversed_components(image):
            count, labels, stats, centers = connected_components(image)
            order = [0, *range(count - 1, 0, -1)]
            return count, np.asarray(order)[labels], stats[order], centers[order]

        with TemporaryDirectory() as tmp, patch('label_tools.yolo_label.DATASET_PATH', tmp):
            path = Path(tmp)
            for order in [('RED', 'GREEN'), ('GREEN', 'RED')]:
                rgb = np.zeros((120, 160, 3), np.uint8)
                seg = np.zeros((120, 160, 4), np.uint8)
                seg[..., 3] = 255
                for y, state in zip((10, 65), order):
                    seg[y:y + 40, 20:50, :3] = (30, 170, 250)
                    # A hole large enough to be a separate contour must not generate a box
                    # or let an unrelated colored object vote for the state of this light.
                    seg[y + 10:y + 30, 25:45, :3] = 0
                    rgb[y + 10:y + 30, 25:45] = (0, 255, 0) if state == 'RED' else (0, 0, 255)
                    rgb[y + 2:y + 8, 22:45] = (0, 0, 255) if state == 'RED' else (0, 255, 0)
                seg[40:60, 100:125, :3] = (0, 220, 220)  # Traffic sign
                cv2.imwrite(str(path / '0000000001.png'), rgb)
                cv2.imwrite(str(path / 'semantic.png'), seg)
                frame = dict(rgb_image_path=str(path / '0000000001.png'), semantic_image_path=str(path / 'semantic.png'),
                             record_name='run', vehicle_name='rig', frame=1)
                for traversal in (connected_components, reversed_components):
                    with patch('label_tools.yolo_label.cv2.connectedComponentsWithStats', traversal):
                        YoloLabelTool().process_frame(0, frame)
                    txt = path / 'run/rig/yolo/yolo_dataset/labels/train/0000000001.txt'
                    rows = [line.split() for line in txt.read_text().splitlines()]
                    boxes = {tuple(round(float(v) * scale, 5) for v, scale in zip(row[1:], (160, 120, 160, 120))):
                             int(row[0]) for row in rows}
                    self.assertEqual(len(rows), 3)
                    self.assertEqual(boxes, {(35, 30, 30, 40): TL_LIGHT_LABEL[order[0]],
                                             (35, 85, 30, 40): TL_LIGHT_LABEL[order[1]], (112.5, 50, 25, 20): 80})

    def test_yellow_dark_tied_and_sparse_evidence_use_generic_class(self):
        for color in [(0, 255, 255), (0, 0, 0), (240, 240, 240)]:
            self.assertEqual(check_color(np.full((20, 20, 3), color, np.uint8)), 9)
        mixed = np.zeros((20, 20, 3), np.uint8)
        mixed[:10] = (0, 255, 0)
        mixed[10:] = (0, 0, 255)
        self.assertEqual(check_color(mixed), 9)
        dots = np.zeros_like(mixed)
        dots[::2, ::2] = (0, 0, 230)
        self.assertEqual(check_color(dots), 82)
        self.assertEqual(check_color(dots[:6]), 9)
