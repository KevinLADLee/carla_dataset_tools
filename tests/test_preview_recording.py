"""A miniature offline recording exercises frame pairing and actual video publication."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from config.sensor_catalog import RT_DISTANCE, RT_DISTANCE_FORMAT
from core.rt_distance import write_distance
from tools.preview_recording import Recording, layout, render


class PreviewTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rig = self.root / 'stand'
        camera = self.rig / 'front'
        camera.mkdir(parents=True)
        self.manifest = {'status': 'partial', 'map': 'Town01_Opt', 'frame_step': 2, 'frame_rate': 20,
                         'actors': {'stand': {'type': 'infrastructure'}},
                         'sensors': {'stand/front': {'type': 'sensor.camera.rgb', 'parent': 'stand'}}}
        (self.root / 'dataset_info.json').write_text(json.dumps(self.manifest))
        with (self.root / 'master_index.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerows([['frame', 'timestamp'], [21, 2.0], [23, 2.1], [25, 2.2]])
        with (self.rig / 'sensor_index.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['frame', 'timestamp', 'front_file'])
            for n, frame in enumerate((21, 23, 25)):
                filename = f'{frame:010}.png'
                self.assertTrue(cv2.imwrite(str(camera / filename), np.full((24, 32, 3), n * 110, np.uint8)))
                w.writerow([frame, 2.0 + n * .1, filename])

    def test_partial_recording_includes_last_frame_at_preview_rate(self):
        run = Recording(self.root)
        dest = self.root / 'preview.mp4'
        duration = render(run, dest, .125, False)
        self.assertEqual(duration, .125)
        video = cv2.VideoCapture(str(dest))
        try:
            self.assertEqual(int(video.get(cv2.CAP_PROP_FRAME_COUNT)), 3)
            images = [video.read()[1] for _ in range(3)]
            self.assertEqual(images[0].shape, (810, 1440, 3))
            self.assertLess(images[0][350, 700].max(), 10)
            self.assertGreater(images[-1][350, 700].min(), 207)
        finally:
            video.release()

    def test_cross_frame_reference_leaves_previous_video_intact(self):
        path = self.rig / 'sensor_index.csv'
        path.write_text(path.read_text().replace('0000000023.png', '0000000021.png'))
        output = self.root / 'preview.mp4'
        output.write_bytes(b'previous export')
        with self.assertRaisesRegex(ValueError, 'front, frame 23.*different frame'):
            render(Recording(self.root), output, 1, True)
        self.assertEqual(output.read_bytes(), b'previous export')

    def test_index_clock_mismatch_and_unknown_stream(self):
        with self.assertRaisesRegex(ValueError, 'Unknown sensor'):
            Recording(self.root, primary='missing')
        path = self.rig / 'sensor_index.csv'
        path.write_text(path.read_text().replace('23,2.1', '23,2.3'))
        with self.assertRaisesRegex(ValueError, 'misaligned.*frame 23'):
            Recording(self.root).read(1)

    def test_compressed_distance_preview_checks_digest_and_masks_sky(self):
        self.manifest['sensors'] = {'stand/distance': dict(type=RT_DISTANCE, parent='stand')}
        (self.root / 'dataset_info.json').write_text(json.dumps(self.manifest))
        folder = self.rig / 'distance'
        folder.mkdir()
        metadata = dict(camera_info=dict(height=1, width=3), data_format=RT_DISTANCE_FORMAT)
        (folder / 'sensor_metadata.json').write_text(json.dumps(metadata))
        distances = np.array([[5., 120., 100000.]], np.float32)
        digest = write_distance(folder / '0000000021.zst', distances)
        index = self.rig / 'sensor_index.csv'
        index.write_text('frame,timestamp,distance_file,distance_raw_sha256\n'
                         f'21,2.0,0000000021.zst,{digest}\n')
        images, _ = Recording(self.root).read(0)
        expected = layout.distance_rgb(distances)
        expected[0, 2] = layout.BG
        np.testing.assert_array_equal(images[0], expected)
        index.write_text(index.read_text().replace(digest, '0' * 64))
        with self.assertRaisesRegex(ValueError, 'distance, frame 21.*SHA-256'):
            Recording(self.root).read(0)

    def test_rt_distance_and_instance_use_full_ids_and_mask_sky(self):
        for name in ('distance', 'instance'):
            self.manifest['sensors'][name] = {'type': f'sensor.camera.rt_lens_{name}', 'parent': 'stand'}
            folder = self.rig / name
            folder.mkdir()
            (folder / 'sensor_metadata.json').write_text(json.dumps({'camera_info': {'height': 1, 'width': 3}}))
        (self.root / 'dataset_info.json').write_text(json.dumps(self.manifest))
        (self.rig / 'sensor_index.csv').write_text('frame,timestamp,distance_file,instance_file\n'
                                                   '21,2.0,0000000021.npy,0000000021.png\n')
        path = self.rig / 'distance/0000000021.npy'
        np.save(path, np.array([[5, 120, 100000]], np.float32))
        pixels = np.array([[[1, 8, 14, 255], [2, 8, 14, 255], [255, 255, 11, 255]]], np.uint8)
        self.assertTrue(cv2.imwrite(str(self.rig / 'instance/0000000021.png'), pixels))
        run = Recording(self.root, primary='distance', secondary='instance')
        values, _ = run.read(0)
        for image in values:
            self.assertEqual(image.shape, (1, 3, 3))
            self.assertEqual(image.dtype, np.uint8)
            self.assertEqual(len(np.unique(image[0], axis=0)), 3)
            np.testing.assert_array_equal(image[0, 2], layout.BG)
        np.save(path, np.zeros((1, 3), np.float64))
        with self.assertRaisesRegex(ValueError, 'distance, frame 21.*float32'):
            run.read(0)
