import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import carla
import cv2
import numpy as np

from tools.capture_map_bev import MapBEVCapture, SynchronizedCameraGroup, main


class MapCaptureTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.world = Mock()
        self.world.tick.return_value = 42
        self.world.get_snapshot.return_value = SimpleNamespace(
            frame=42, timestamp=SimpleNamespace(elapsed_seconds=2.1))
        self.group = SynchronizedCameraGroup(self.world, carla.Location(), carla.Rotation(), 1, 90)

    @staticmethod
    def image(frame=42, timestamp=2.1, x=0):
        return SimpleNamespace(frame=frame, timestamp=timestamp, height=1, width=1,
                               transform=carla.Transform(carla.Location(x=x)),
                               raw_data=bytes([frame] * 4), convert=Mock())

    def test_all_three_images_must_belong_to_requested_tick(self):
        self.group.rgb_queue.put(self.image(41, 2.05, x=10))
        for stream in (self.group.rgb_queue, self.group.depth_queue, self.group.semantic_queue):
            stream.put(self.image())
        files = self.group.capture_images(self.root)
        self.assertEqual([cv2.imread(p, -1)[0, 0, 0] for p in files], [42, 42, 42])
        self.assertEqual(self.group.last_tile, dict(frame=42, timestamp=2.1, x=0, y=0, z=0))

    def test_reject_future_frame_different_clock_or_previous_camera_position(self):
        for bad, reason in [(self.image(43), 'expected frame'), (self.image(timestamp=2.15), 'timestamp'),
                            (self.image(x=10), 'position')]:
            with self.subTest(reason):
                self.group.rgb_queue.put(self.image())
                self.group.depth_queue.put(self.image())
                self.group.semantic_queue.put(bad)
                with self.assertRaisesRegex(RuntimeError, reason):
                    self.group.capture_images(self.root)
                self.assertFalse(list(self.root.iterdir()))

    def test_failed_tile_stops_grid_and_cleans_cameras(self):
        capture = MapBEVCapture.__new__(MapBEVCapture)
        capture.world = self.world
        tiles = self.root / 'tiles'
        tiles.mkdir()
        with patch('tools.capture_map_bev.tempfile.mkdtemp', return_value=str(tiles)), \
                patch('tools.capture_map_bev.SynchronizedCameraGroup') as group:
            group.return_value.capture_images.side_effect = TimeoutError('missing image')
            with self.assertRaisesRegex(TimeoutError, 'missing image'):
                capture.capture_at_grid_positions([(10, 20), (30, 40)], 100, 90, 320)
            group.return_value.destroy.assert_called_once()
            self.assertFalse(tiles.exists())

    def test_cli_preserves_packed_depth_and_restores_synchronous_settings(self):
        # Adjacent RGB depth codes on opposite sides of a byte carry.
        tiles = self.root / 'tiles'
        tiles.mkdir()
        paths = []
        codes = [(1, 255, 255, 255), (2, 0, 0, 255)]
        for i, code in enumerate(codes):
            path = str(tiles / f'{i}.png')
            self.assertTrue(cv2.imwrite(path, np.full((100, 100, 4), code, dtype=np.uint8)))
            paths.append(path)
        data = dict(temp_dir=str(tiles), tiles=[dict(frame=42), dict(frame=44)],
                    rgb_paths=paths, depth_paths=paths, semantic_paths=paths)
        output = self.root / 'bev'
        original = carla.WorldSettings(synchronous_mode=True, no_rendering_mode=True, fixed_delta_seconds=.1)
        self.world.get_settings.side_effect = [original, carla.WorldSettings()]
        self.world.get_map.return_value.name = 'Carla/Maps/Town02_Opt'
        args = ['capture_map_bev.py', '--output', str(output), '--resolution', '100', '--overlap', '0.5']
        grid = ([(50, 50), (50, 100)], 100, 50)
        with patch.object(sys, 'argv', args), patch('tools.capture_map_bev.carla.Client') as client, \
                patch.object(MapBEVCapture, 'calculate_map_bounds', return_value=(0, 100, 0, 150)), \
                patch.object(MapBEVCapture, 'generate_camera_grid', return_value=grid), \
                patch.object(MapBEVCapture, 'capture_at_grid_positions', return_value=data):
            client.return_value.get_world.return_value = self.world
            self.assertEqual(main(), 0)
        depth = cv2.imread(str(output / 'Town02_Opt_depth.png'), -1)
        semantic = cv2.imread(str(output / 'Town02_Opt_semantic.png'), -1)
        np.testing.assert_array_equal(depth, semantic)
        np.testing.assert_array_equal(np.unique(depth.reshape(-1, 4), axis=0), codes)
        self.assertTrue((cv2.imread(str(output / 'Town02_Opt_rgb.png'), -1)[:, :, 3] == 255).all())
        self.assertEqual(json.loads((output / 'metadata.json').read_text())['grid_info']['tiles'], data['tiles'])
        applied = self.world.apply_settings.call_args_list
        self.assertFalse(applied[0].args[0].no_rendering_mode)
        self.assertIs(applied[-1].args[0], original)
