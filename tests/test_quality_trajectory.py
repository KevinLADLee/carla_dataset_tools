"""Contracts for natural-occlusion analysis on an offline machine."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests import validate_occlusion_recording
from tools.quality import trajectory


class QualityTrajectoryTests(unittest.TestCase):
    def test_offline_import_without_test_tree_simulator_or_preview(self):
        script = """
import sys
sys.path.insert(0, sys.argv[1])
for module in ('tests', 'carla', 'open3d', 'recorder', 'data_recorder',
               'tools.preview_recording', 'tools._preview_layout', 'imageio_ffmpeg'):
    sys.modules[module] = None
from tools.quality.trajectory import analyze, audit
"""
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run([sys.executable, '-I', '-c', script, root], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIs(validate_occlusion_recording.audit, trajectory.audit)
        self.assertIs(validate_occlusion_recording.analyze, trajectory.analyze)

    def test_qa_preserves_manifest_camera_order_and_requires_surround_validation(self):
        names = ['fisheye_' + suffix for suffix in ('front', 'fl', 'rl', 'rear', 'rr', 'fr')]
        manifest = dict(map='Town10HD_Opt', actors={'van': {}, 'ego_vehicle': {}},
                        sensors={'van/rgb': dict(parent='van', type='sensor.camera.rgb')})
        for name in names:
            manifest['sensors']['ego_vehicle/' + name] = dict(
                parent='ego_vehicle', type='sensor.camera.rt_lens', camera_model='kannala_brandt')
        run = SimpleNamespace(root=Path.cwd(), manifest=manifest,
                              actor_metadata=lambda actor: dict(footprint_xy_m={'x_max': 2}),
                              calibration=lambda actor, name: {'sensor_id': name})
        with patch.object(trajectory, 'SurroundIPM') as calibration:
            ego, lenses = trajectory._surround_rig(run)
            self.assertEqual(ego, 'ego_vehicle')
            self.assertEqual([lens.metadata['sensor_id'] for lens in lenses], names)
            calibration.assert_called_once_with(lenses, {'x_max': 2})
            calibration.side_effect = ValueError('invalid calibration')
            with self.assertRaisesRegex(ValueError, 'invalid calibration'):
                trajectory._surround_rig(run)
            del manifest['sensors']['ego_vehicle/fisheye_fr']
            with self.assertRaisesRegex(ValueError, 'six Town10HD fisheyes'):
                trajectory._surround_rig(run)

    def test_hss_preserves_raw_point_order_and_rejects_a_different_frame(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = '0000000034.ply'
            (root / name).write_text('ply\nformat ascii 1.0\nelement vertex 2\n'
                                     'property float x\nproperty float y\nproperty float z\n'
                                     'end_header\n9 8 -7\n1 2 3\n')
            entry = dict(hss_lidar_file=name)
            self.assertEqual(trajectory.hss_xyz(root, entry, 34).tolist(), [[9, 8, -7], [1, 2, 3]])
            with self.assertRaisesRegex(ValueError, 'frame 35'):
                trajectory.hss_xyz(root, entry, 35)

    def test_bad_capture_stops_before_trajectory_analysis_or_publication(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            error = dict(passed=False, error='frame 29: sensor clock mismatch')
            with patch.object(trajectory, 'verify_recording', return_value=error) as verify:
                with self.assertRaisesRegex(ValueError, 'frame 29: sensor clock mismatch'):
                    trajectory.audit(root)
            verify.assert_called_once_with(root)
            self.assertEqual(list(root.iterdir()), [])

    def test_report_contains_frame_evidence_even_if_no_occlusion_occurs(self):
        result = dict(checks=dict(occlusion_and_joint_reappearance=False), events=[], frames=[dict(frame=29)])
        with TemporaryDirectory() as tmp, patch.object(trajectory, 'analyze', return_value=result):
            self.assertEqual(trajectory.audit(tmp), result)
            self.assertEqual(json.loads((Path(tmp) / 'occlusion_acceptance.json').read_bytes()), result)

    def test_clock_comparison_checks_whole_table_and_microsecond_bound(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'poses.csv'
            path.write_text('frame,timestamp\n28,1.40\n29,1.45\n')
            self.assertEqual(len(trajectory.aligned_rows(path, [28, 29], [1.4, 1.4500005])), 2)
            for frames, times in (([28, 30], [1.4, 1.45]), ([28, 29], [1.4, 1.450002]), ([28, 29], [1.4])):
                with self.subTest(frames=frames, times=times), self.assertRaises(ValueError):
                    trajectory.aligned_rows(path, frames, times)
