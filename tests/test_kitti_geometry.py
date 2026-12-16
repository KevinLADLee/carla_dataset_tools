import math
import pickle
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from core.geometry import BoundingBox, Location, Rotation, Transform, Vector3d
from core.types import ObjectLabel
from label_tools.kitti_object.kitti_object_helper import write_image, write_label
from label_tools.kitti_objects_label import KittiObjectLabelTool
from tools.viz_lidar import create_3d_bbox, load_kitti_calib, load_kitti_label


class KittiGeometryTests(unittest.TestCase):
    def test_empty_frame_replaces_prior_labels_with_empty_file(self):
        with TemporaryDirectory() as tmp:
            write_label(tmp, '000042', ['previous label\n'])
            labels = []
            write_label(tmp, '000042', labels)
            self.assertEqual((Path(tmp) / 'label_2/000042.txt').read_bytes(), b'')
            self.assertEqual(labels, [])

    def test_failed_png_write_reports_frame_path(self):
        with TemporaryDirectory() as tmp, patch('cv2.imwrite', return_value=False):
            with self.assertRaisesRegex(OSError, r'image_2/000042\.png'):
                write_image(tmp, '000042', np.zeros((2, 2, 3), dtype=np.uint8))

    def test_export_and_reconstruct_off_axis_box_with_local_yaw(self):
        # The actor and its bounding box contribute separate rotations in CARLA.
        target = ObjectLabel(42, 2.1, 'vehicle', 7,
                             Transform(Location(20, -4, -.75), Rotation(yaw=8)),
                             BoundingBox(Location(0, 0, 0), Vector3d(2.3, 1, .75), Rotation(yaw=20)))
        camera = Transform(Location(1, 0, 0), Rotation(yaw=-90, roll=-90))
        lidar = Transform(Location(0, 0, 0), Rotation())
        xyz = np.tile([20, -4, -.75, 1], (30, 1)).astype(np.float32)
        image = np.zeros((600, 800, 3), dtype=np.uint8)
        with TemporaryDirectory() as tmp:
            objects = Path(tmp) / 'objects.pkl'
            objects.write_bytes(pickle.dumps([target]))
            row = dict(frame=42, timestamp=2.1, camera_pose=camera, lidar_pose=lidar,
                       camera_matrix=[[400, 0, 400], [0, 400, 300], [0, 0, 1]],
                       camera_rawdata_path='rgb.png', lidar_rawdata_path='lidar.ply', object_labels_path=objects)
            with patch('label_tools.kitti_objects_label.DATASET_PATH', tmp), \
                    patch('label_tools.kitti_objects_label.read_image', return_value=image), \
                    patch('label_tools.kitti_objects_label.read_pointcloud', return_value=xyz):
                KittiObjectLabelTool('run', 'ego', [row], output_dir='test').process_frame(0, row)
            training = Path(tmp) / 'test/kitti_object/training'
            label, = load_kitti_label(training / 'label_2/000000.txt')
            calibration = load_kitti_calib(training / 'calib/000000.txt')
        np.testing.assert_allclose(label['location'], [4, 1.5, 19])
        self.assertAlmostEqual(label['rotation_y'], math.radians(-118))
        self.assertAlmostEqual(label['alpha'], math.radians(-118) - math.atan2(4, 19))
        box = create_3d_bbox(label, calibration)
        np.testing.assert_allclose(box.center, [20, -4, -.75], atol=1e-6)
        corners = (np.asarray(box.get_box_points()) - box.center) @ Rotation(yaw=28).get_rotation_matrix()
        np.testing.assert_allclose(np.abs(corners), np.tile([2.3, 1, .75], (8, 1)), atol=1e-6)

    def test_rectified_camera_axes_and_translation_are_both_inverted(self):
        label = dict(type='Car', dimensions=[2, 3, 5], location=[2, 4, 10], rotation_y=0)
        calib = {'R0_rect': Rotation(yaw=90).get_rotation_matrix(),
                 'Tr_velo_to_cam': np.column_stack([np.eye(3), [1, 2, 3]])}
        box = create_3d_bbox(label, calib)
        np.testing.assert_allclose(box.center, [2, -4, 7])
        np.testing.assert_allclose(box.get_axis_aligned_bounding_box().get_extent(), [2, 5, 3])
