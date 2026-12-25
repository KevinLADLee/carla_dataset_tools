import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2

import numpy as np

from core.recording_index import LabelFrames, discover_recordings
from label_tools.kitti_objects_label import KITTI_LIDAR, KITTI_RGB, gather_rawdata_to_dataframe
from label_tools.recordings import export_rigs
from label_tools.yolo_label import SEMANTIC_TYPES, YoloLabelTool, gather_yolo_data
from tools.preview_recording import latest
from tools.viz_instance_segmentation import extract_instances


def save_csv(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows(rows)


class LabelReaderTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.run = self.base / 'route' / 'record_demo'
        self.rig = self.run / 'ego_vehicle'
        self.rig.mkdir(parents=True)
        self.names = {'rgb': 'sensor.camera.rgb', 'sem': 'sensor.camera.semantic_segmentation',
                      'hss': 'sensor.lidar.hss_lidar'}
        self.manifest = {'status': 'complete', 'frame_step': 2, 'complete_frame_groups': 3,
                         'sensors': {n: dict(parent='ego_vehicle', type=t) for n, t in self.names.items()}}
        (self.run / 'dataset_info.json').write_text(json.dumps(self.manifest))
        self.clock = [dict(frame=f, timestamp=f / 20) for f in (42, 44, 46)]
        save_csv(self.run / 'master_index.csv', self.clock)
        extrinsic = dict.fromkeys(('x', 'y', 'z', 'pitch', 'roll', 'yaw'), 0)
        self.intrinsic = dict(width=20, height=10, fx=10, fy=10, cx=10, cy=5)
        self.index = [dict(row) for row in self.clock]
        for name, kind in self.names.items():
            sensor = self.rig / name
            sensor.mkdir()
            for row in self.index:
                file = f"{row['frame']:010d}." + ('ply' if name == 'hss' else 'png')
                row[name + '_file'] = file
                (sensor / file).touch()
            save_csv(sensor / 'poses.csv', [dict(row, **extrinsic) for row in self.clock][::-1])
            save_csv(sensor / 'camera_info.csv', [self.intrinsic])
            (sensor / 'sensor_metadata.json').write_text(json.dumps(dict(sensor_type=kind, camera_info=self.intrinsic,
                                                                          transform=dict(relative_to_parent=extrinsic))))
        save_csv(self.rig / 'sensor_index.csv', self.index[::-1])
        world = self.run / 'others.world_0'
        world.mkdir()
        objects = [dict(r, pkl_file=f"{r['frame']:010d}.pkl") for r in self.clock]
        save_csv(world / 'objects_index.csv', objects)
        for row in objects:
            (world / row['pkl_file']).touch()

    def reader(self):
        return LabelFrames(self.run, 'ego_vehicle', self.names, world=True)

    def test_automatic_export_requires_the_second_sensor_on_the_same_rig(self):
        self.manifest['sensors'].update({
            'roadside/rgb': dict(parent='roadside', type=self.names['rgb']),
            'other/rgb': dict(parent='other', type=self.names['rgb']),
            'other/laser': dict(parent='other', type=self.names['hss']),
        })
        (self.run / 'dataset_info.json').write_text(json.dumps(self.manifest))
        for types, expected in [(KITTI_LIDAR, ['ego_vehicle', 'other']), (SEMANTIC_TYPES, ['ego_vehicle'])]:
            with self.subTest(types=types), patch('sys.stderr'):
                selected = export_rigs(self.run, 'all', KITTI_RGB, paired_types=types)
                self.assertEqual([name for _, name in selected], expected)
                with self.assertRaisesRegex(ValueError, 'roadside.*missing required sensor'):
                    list(export_rigs(self.run, 'roadside', KITTI_RGB, paired_types=types))
        del self.manifest['sensors']['sem']
        (self.run / 'dataset_info.json').write_text(json.dumps(self.manifest))
        with patch('sys.stderr'), self.assertRaisesRegex(ValueError, 'no suitable rig'):
            list(export_rigs(self.run, 'all', KITTI_RGB, paired_types=SEMANTIC_TYPES))

    def test_absolute_frame_and_clock_for_both_exporters(self):
        for rows in (gather_yolo_data(self.run, 'ego_vehicle'), gather_rawdata_to_dataframe(self.run, 'ego_vehicle')):
            self.assertEqual([(r['frame'], r['timestamp']) for r in rows], [(42, 2.1), (44, 2.2), (46, 2.3)])
            for row in rows:
                for field in ('rgb_image_path', 'semantic_image_path', 'camera_rawdata_path', 'lidar_rawdata_path',
                              'object_labels_path'):
                    if field in row:
                        self.assertEqual(int(Path(row[field]).stem), row['frame'])

    def test_export_yolo_positive_frame_from_committed_pair(self):
        row = gather_yolo_data(self.run, 'ego_vehicle')[1]
        bgr = np.zeros((10, 20, 3), np.uint8)
        cv2.imwrite(row['rgb_image_path'], bgr)
        bgr[:9, 1:19] = (0, 220, 220)  # CARLA traffic sign palette in BGR.
        cv2.imwrite(row['semantic_image_path'], bgr)
        with patch('label_tools.yolo_label.DATASET_PATH', str(self.base / 'output')):
            YoloLabelTool().process_frame(0, row)
        label, = (self.base / 'output').rglob('*.txt')
        self.assertEqual(int(label.stem), 44)
        self.assertEqual(label.read_text().split(), ['80', '0.5', '0.45', '0.9', '0.9'])

    def test_missing_file_isolated_to_frame(self):
        (self.rig / 'sem' / self.index[1]['sem_file']).unlink()
        reader = self.reader()
        self.assertEqual(reader.read(42)['frame'], 42)
        with self.assertRaisesRegex(ValueError, 'sem at frame 44: missing'):
            reader.read(44)
        self.assertEqual(reader.read(46)['files']['sem'].stem, '0000000046')
        with self.assertRaisesRegex(ValueError, 'sem at frame 44'):
            gather_yolo_data(self.run, 'ego_vehicle')

    def test_wrong_filename_is_rejected_even_if_file_exists(self):
        self.index[1]['hss_file'] = self.index[2]['hss_file']
        save_csv(self.rig / 'sensor_index.csv', self.index)
        with self.assertRaisesRegex(ValueError, 'hss at frame 44'):
            gather_rawdata_to_dataframe(self.run, 'ego_vehicle')
        self.assertEqual(self.reader().read(46)['files']['hss'].stem, '0000000046')

    def test_pose_and_world_timestamp_and_index_gap(self):
        path = self.rig / 'sem/poses.csv'
        save_csv(path, [self.clock[0], dict(self.clock[1], timestamp=2.21), self.clock[2]])
        with self.assertRaisesRegex(ValueError, 'sem at frame 44'):
            self.reader().read(44)
        save_csv(path, self.clock)
        world = self.run / 'others.world_0/objects_index.csv'
        save_csv(world, [dict(row, pkl_file=f"{row['frame']:010d}.pkl", timestamp=2.21)
                         if row['frame'] == 44 else dict(row, pkl_file=f"{row['frame']:010d}.pkl") for row in self.clock])
        with self.assertRaisesRegex(ValueError, 'world objects at frame 44'):
            self.reader().read(44)
        save_csv(self.rig / 'sensor_index.csv', [self.index[0], self.index[2]])
        with self.assertRaisesRegex(ValueError, 'sensor index .*frame 44'):
            self.reader().read(44)
        self.assertEqual(self.reader().read(46)['timestamp'], 2.3)

    def test_duplicate_or_missing_master_frame(self):
        save_csv(self.run / 'master_index.csv', [self.clock[0], self.clock[0]])
        with self.assertRaisesRegex(ValueError, 'Duplicate frame 42'):
            self.reader()
        save_csv(self.run / 'master_index.csv', [self.clock[0], self.clock[2]])
        with self.assertRaisesRegex(ValueError, 'expected frame 44'):
            self.reader()

    def test_reject_projection_mismatch_and_nonpinhole_model(self):
        meta = self.rig / 'rgb/sensor_metadata.json'
        desc = json.loads(meta.read_text())
        desc['camera_info']['camera_model'] = 'kannala_brandt'
        meta.write_text(json.dumps(desc))
        with self.assertRaisesRegex(ValueError, 'KITTI requires pinhole RGB.*kannala_brandt'):
            gather_rawdata_to_dataframe(self.run, 'ego_vehicle')
        with self.assertRaisesRegex(ValueError, 'incompatible projection'):
            gather_yolo_data(self.run, 'ego_vehicle')
        desc['camera_info'].pop('camera_model')
        desc['transform']['relative_to_parent']['yaw'] = 90
        meta.write_text(json.dumps(desc))
        with self.assertRaisesRegex(ValueError, 'projection or mount'):
            gather_yolo_data(self.run, 'ego_vehicle')

    def test_completed_batch_selects_production_run(self):
        for where in ['preflight/route/record_short', 'route/record_old', 'route/record_failed']:
            other = self.base / where
            other.mkdir(parents=True)
            (other / 'dataset_info.json').write_text(json.dumps(dict(status='failed' if 'failed' in where else 'complete')))
            (other / 'master_index.csv').touch()
        (self.base / 'batch_acceptance.json').write_text(json.dumps(
            dict(status='passed', segments=[dict(recording='route/record_demo')])))
        self.assertEqual(discover_recordings(self.base), [self.run])
        self.assertEqual(latest(self.base), self.run)

    def test_indexed_instance_mask_uses_world_frame(self):
        self.manifest['sensors']['sem']['type'] = 'sensor.camera.instance_segmentation'
        (self.run / 'dataset_info.json').write_text(json.dumps(self.manifest))
        pixels = np.array([[[8, 113, 12, 255]]], np.uint8)
        cv2.imwrite(str(self.rig / 'sem/0000000044.png'), pixels)
        reader = self.reader()
        tags, codes = reader.instance_mask(44, 'sem')
        self.assertEqual(tags.item(), 12)
        self.assertEqual(codes.item(), 2161)
        with self.assertRaisesRegex(ValueError, 'unreadable instance mask'):
            reader.instance_mask(46, 'sem')
        with self.assertRaisesRegex(ValueError, 'instance segmentation'):
            reader.instance_mask(44, 'rgb')

    def test_single_pixel_and_semantic_tag_disambiguation(self):
        mask = np.array([[[8, 113, 12, 255], [8, 113, 14, 255], [8, 113, 14, 255]]], np.uint8)
        all_labels = extract_instances(mask)
        self.assertEqual([(m['tag_id'], m['instance_id'], m['pixel_count']) for m in all_labels],
                         [(12, 2161, 1), (14, 2161, 2)])
        self.assertEqual(all_labels[0]['bbox']['width'], 1)
        self.assertEqual([m['tag_id'] for m in extract_instances(mask, min_pixels=2)], [14])
