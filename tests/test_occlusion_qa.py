"""The QA tool is opt-in and distinguishes tracks from independent first-frame evidence."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from tools import occlusion_qa
from tools.quality import reappearance, trajectory
from tools.town10hd_batch import capture


class OcclusionQualityTests(unittest.TestCase):
    def test_invalid_selection_fails_before_loading_recorder(self):
        with TemporaryDirectory() as tmp, patch('tools.quality.capture.QualityRecorder') as recorder:
            output = io.StringIO()
            with redirect_stdout(output):
                code = occlusion_qa.main(['record', '--output-root', tmp, '--visibility-probes',
                                          'ego_vehicle/fisheye_front', 'delivery_van'])
            self.assertNotEqual(code, 0)
            self.assertIn('Unknown instance camera', json.loads(output.getvalue())['error'])
            recorder.assert_not_called()
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_record_forwards_exact_yaml_and_six_camera_selection(self):
        with TemporaryDirectory() as tmp, patch('tools.quality.capture.QualityRecorder') as recorder:
            recorder.return_value.record.return_value = Path(tmp)
            with redirect_stdout(io.StringIO()), patch('core.logger.configure_global_logging'):
                self.assertEqual(occlusion_qa.main(['record', '--output-root', tmp]), 0)
            groups = recorder.call_args.args[1]
            self.assertEqual(len(groups), 6)
            self.assertTrue(all(len(group) == 9 for group in groups))
            request, = recorder.return_value.record.call_args.args
            self.assertNotIn('occlusion', request.config)
            self.assertEqual(request.source_bytes, occlusion_qa.FLOW.read_bytes())
            self.assertEqual(request.config_source, 'file')

    def test_tracks_only_never_claims_first_frame_identity(self):
        tracks = dict(checks={'clock': True}, samples=480, decoded={}, max_clock_offset_s=0.,
                      instance_ids={'walker': 4, 'other': 5}, events=[{}])
        geometry = dict(both_types=True, misses=[], cases=2, instance_ids={'walker': 4, 'van': 6},
                        unbound_targets=[])
        with (patch.object(occlusion_qa.ConfigManager, 'load_recording',
                           return_value={'recording': {'frame_total': 480}}),
              patch.object(trajectory, 'audit', return_value=tracks),
              patch.object(reappearance, 'audit', return_value=geometry) as audit):
            report = occlusion_qa.audit(Path('run'), tracks_only=True)
            self.assertTrue(report['passed'])
            self.assertIsNone(report['first_frame_identity'])
            audit.assert_not_called()
            self.assertTrue(occlusion_qa.audit(Path('run'))['passed'])
            for fault in (dict(both_types=False), dict(misses=[{'frame': 11}]), dict(instance_ids={'walker': 8}),
                          dict(unbound_targets=['other'])):
                audit.return_value = geometry | fault
                self.assertFalse(occlusion_qa.audit(Path('run'))['passed'])
            with self.assertRaisesRegex(ValueError, 'Expected 2400'):
                occlusion_qa.audit(Path('run'), expected_frames=2400)

    def test_town_batch_only_uses_the_qa_entry_for_explicit_probes(self):
        with (TemporaryDirectory() as tmp,
              patch('tools.town10hd_batch.complete_run', side_effect=[None, Path(tmp), None, Path(tmp)]),
              patch('tools.town10hd_batch.subprocess.run', return_value=Mock(returncode=0)) as launch):
            for groups in (None, [['ego_vehicle/instance_front', 'parked_target']]):
                capture(Path(tmp), b'input', 'digest', 'localhost', 3690, {'mode': 'capture'}, groups)
                command = launch.call_args.args[0]
                if groups:
                    self.assertEqual(Path(command[1]).name, 'occlusion_qa.py')
                    self.assertEqual(command[2], 'record')
                    self.assertEqual(command[-3:], ['--visibility-probes', *groups[0]])
                else:
                    self.assertEqual(Path(command[1]).name, 'data_recorder.py')
                    self.assertNotIn('--visibility-probes', command)
