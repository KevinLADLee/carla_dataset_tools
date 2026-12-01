"""A miniature offline recording exercises frame pairing and actual video publication."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from tools.preview_recording import Recording, render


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
