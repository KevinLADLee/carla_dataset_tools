"""Exercise viewer data paths without creating a display or connecting to CARLA."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools import debug_info, viz_dvs_camera, viz_map
from tools.viz_lidar import LidarVisualizer, PointcloudType, load_radar_csv


class SensorViewerTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_instance_image_rejects_bad_input_and_failed_output_but_keeps_empty_frames(self):
        from tools import viz_instance_segmentation as instances

        path = self.root / 'mask.png'
        with redirect_stdout(StringIO()):
            with self.assertRaises(FileNotFoundError):
                instances.analyze_instance_image(path, show_plot=False)
            path.write_bytes(b'broken')
            with self.assertRaises(ValueError):
                instances.analyze_instance_image(path, show_plot=False)
            instances.cv.imwrite(str(path), np.zeros((16, 16, 4), np.uint8))
            instances.analyze_instance_image(str(path), self.root, show_plot=False)
            self.assertTrue((self.root / 'mask_annotated.png').is_file())
            self.assertIn('Number of instances detected: 0', (self.root / 'mask_report.txt').read_text())
            with patch.object(instances.cv, 'imwrite', return_value=False), self.assertRaises(OSError):
                instances.analyze_instance_image(str(path), self.root, show_plot=False)

    def test_radar_csv_single_and_directory_clear_empty_packets(self):
        header = 'x,y,z,depth,velocity,azimuth,altitude\n'
        first = self.root / '9.csv'
        first.write_text(header + '3,-4,0,5,1,0.927295218,0\n')
        (self.root / '10.csv').write_text(header)
        (self.root / 'poses.csv').write_text('frame,timestamp,x,y,z\n')
        viewer = LidarVisualizer(PointcloudType.RADAR, str(first))
        with patch('tools.viz_lidar.o3d.visualization.draw_geometries') as draw:
            viewer.visualize()
            draw.assert_called_once()
        np.testing.assert_array_equal(np.asarray(viewer.pcd.points), [[3, -4, 0]])
        viewer = LidarVisualizer(PointcloudType.RADAR, str(self.root))
        with patch('tools.viz_lidar.o3d.visualization.Visualizer') as window, patch('tools.viz_lidar.time.sleep'):
            updates = []
            window.return_value.update_geometry.side_effect = lambda cloud: updates.append(len(cloud.points))
            viewer.visualize()
            self.assertEqual(updates, [1, 0])
            window.return_value.destroy_window.assert_called_once()

    def test_kitti_animation_removes_previous_boxes_even_on_an_empty_frame(self):
        for name in ("000001.bin", "000002.bin"):
            np.array([[1, 2, 3, 0.5]], dtype=np.float32).tofile(self.root / name)
        viewer = LidarVisualizer(PointcloudType.KITTI, str(self.root))
        box = Mock()
        with patch('tools.viz_lidar.o3d.visualization.Visualizer') as window, \
                patch.object(viewer, '_load_kitti_labels_for_file', side_effect=[[box], []]), \
                patch('tools.viz_lidar.time.sleep'):
            viewer.visualize()
        window.return_value.remove_geometry.assert_called_once_with(box, reset_bounding_box=False)

    def test_radar_rejects_wrong_tables_and_corrupt_rows(self):
        viewer = LidarVisualizer(PointcloudType.RADAR, str(self.root))
        with self.assertRaisesRegex(ValueError, 'No point cloud'):
            viewer.visualize()
        path = self.root / '9.csv'
        for contents in ('frame,x,y,z\n', 'x,y,z,depth,velocity,azimuth,altitude\n0,0,0\n',
                         'x,y,z,depth,velocity,azimuth,altitude\n0,nan,0,0,0,0,0\n'):
            path.write_text(contents)
            with self.assertRaises(ValueError):
                load_radar_csv(path)

    def test_dvs_stats_single_and_directory_with_no_plotting_dependency(self):
        (self.root / 'sensor_metadata.json').write_text('{"image_size": [3, 2]}')
        events = np.array([(2, 1, 100, True)], dtype=[('x', '<u2'), ('y', '<u2'), ('t', '<i8'), ('pol', '?')])
        path = self.root / '9.npy'
        np.save(path, events)
        np.save(self.root / '10.npy', events[:0])
        image = viz_dvs_camera.DVSVisualizer(str(path)).render_events(events)
        self.assertEqual(image.shape, (2, 3, 3))
        np.testing.assert_array_equal(image[1, 2], [0, 0, 255])
        for source, count in ((path, 1), (self.root, 2)):
            with patch.dict('sys.modules', {'matplotlib': None}), redirect_stdout(StringIO()) as output, \
                    patch('sys.argv', ['viz_dvs_camera', str(source), '--stats']):
                viz_dvs_camera.main()
                self.assertIn(f'Total files: {count}', output.getvalue())
                self.assertIn('Positive events: 1', output.getvalue())
        path.write_bytes(b'broken')
        with patch('sys.argv', ['viz_dvs_camera', str(self.root), '--stats']), \
                redirect_stderr(StringIO()), redirect_stdout(StringIO()), self.assertRaises(SystemExit) as result:
            viz_dvs_camera.main()
        self.assertNotEqual(result.exception.code, 0)

    def test_dvs_stats_reject_non_events(self):
        path = self.root / '9.npy'
        for invalid in (np.zeros((4, 5)), np.array([[3, 4, 5, 2]])):
            np.save(path, invalid)
            with self.assertRaisesRegex(ValueError, 'DVS'):
                viz_dvs_camera.DVSVisualizer(str(path)).load_npy_file(path)

    def test_observer_interrupt_leaves_world_untouched(self):
        with patch('tools.debug_info.carla.Client') as client, patch('tools.debug_info.show_spawn_points'), \
                patch('sys.argv', ['debug_info', '--port', '3760']):
            spectator = client.return_value.get_world.return_value.get_spectator.return_value
            spectator.get_transform.side_effect = KeyboardInterrupt
            debug_info.main()
            client.assert_called_once_with('127.0.0.1', 3760)
            client.return_value.reload_world.assert_not_called()

    def test_map_switch_is_explicit(self):
        plotting = Mock()
        plotting.pyplot.subplots.return_value = (Mock(), Mock())
        with patch.dict('sys.modules', {'matplotlib': plotting, 'matplotlib.pyplot': plotting.pyplot}), \
                patch('tools.viz_map.carla.Client') as client:
            current = client.return_value.get_world.return_value
            current.get_map.return_value.name = '/Game/Maps/Town10HD'
            for request in (None, 'Town10HD', 'Town02_Opt'):
                viz_map.MapVisualization(Mock(host='localhost', port=3760, map=request))
            client.return_value.load_world.assert_called_once_with('Town02_Opt')
