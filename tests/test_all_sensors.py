"""Offline guards for the short all-sensor acceptance run."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from config.config_manager import ConfigManager
from core.rt_lens import RTLensFrame
from tests import smoke_all_sensors as smoke


class AllSensorsTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        request = ConfigManager().load_request(smoke.CONFIG)
        self.types = {f"{actor['name']}/{sensor['name']}": sensor['type']
                      for actor in request.config['actors'] for sensor in actor['sensors']}
        self.frames = request.config['recording']['frame_total']
        self.digest = request.sha256

    def test_fixture_covers_every_registered_blueprint(self):
        _, streams = smoke.preflight()
        self.assertEqual(streams, self.types)
        self.assertEqual({kind for key, kind in streams.items() if key.startswith('ego/')},
                         ConfigManager.VALID_SENSOR_TYPES)

    def test_rt_fixture_shares_calibration_but_keeps_geometry_unfiltered(self):
        request, _ = smoke.preflight()
        ego = next(a for a in request.config['actors'] if a['name'] == 'ego')
        sensors = {s['type']: s for s in ego['sensors']}
        rgb = sensors[smoke.RT_RGB]
        self.assertEqual((rgb['samples_per_pixel'], rgb['enable_denoiser']), (64, True))
        for kind in (smoke.RT_DISTANCE, smoke.RT_INSTANCE):
            sensor = sensors[kind]
            self.assertEqual((sensor['samples_per_pixel'], sensor['enable_denoiser']), (1, False))
            self.assertNotIn('post_process_profile', sensor)
            for field in ('spawn_point', 'camera_model', 'image_size_x', 'image_size_y', 'fov',
                          'theta_max_deg', 'fx', 'fy', 'cx', 'cy', 'distortion_coeffs', 'sensor_tick'):
                self.assertEqual(sensor[field], rgb[field], (kind, field))

    def test_rt_signals_need_varied_hits_and_matching_sky(self):
        frame = RTLensFrame(
            frame=12, timestamp=1., pose={}, rgb=np.array([[[1, 2, 3], [50, 40, 30]]], np.uint8),
            distance_m=np.array([[5., 15.]], np.float32), semantic=np.array([[14, 1]], np.uint8),
            instance=np.array([[37, 39]], np.uint16), max_translation_m=0., max_rotation_error=0.)
        stats = dict(frames=0, pixels=0, sky_mismatches=0, min_sky_agreement=1.,
                     max_translation_m=0., max_rotation_error=0.)
        self.assertEqual(smoke.rt_signals(frame, stats), dict.fromkeys(smoke.RT_TYPES, 1))
        frame.semantic[0, 1], frame.instance[0, 1] = 11, 65535
        with self.assertRaisesRegex(ValueError, 'frame 12'):
            smoke.rt_signals(frame, stats)
        frame.distance_m[0, 1] = 100000.
        self.assertEqual(smoke.rt_signals(frame, stats), dict.fromkeys(smoke.RT_TYPES, 0))

    def test_uncovered_new_blueprint_fails_preflight(self):
        new_type = 'sensor.other.future'
        with patch.object(ConfigManager, 'VALID_SENSOR_TYPES', ConfigManager.VALID_SENSOR_TYPES | {new_type}):
            report = smoke.evaluate(self.root)
        self.assertFalse(report['passed'])
        self.assertIn(new_type, report['error'])

    def test_missing_manifest_is_reported(self):
        report = smoke.evaluate(self.root)
        self.assertFalse(report['passed'])
        self.assertIn('dataset_info.json', report['error'])

    def test_custom_identity_must_match_header_and_receiver(self):
        path = self.root / 'message.json'
        peers = {7: 'peer', 9: 'rsu'}
        counts = dict.fromkeys(peers.values(), 0)
        for station, name, role, valid in [(9, 'rsu', 'RSU', True), (7, 'rsu', 'RSU', False),
                                           (7, 'peer', 'RSU', False), (1, 'ego', 'VEHICLE', False)]:
            message = {'header': {'Station ID': station},
                       'message': json.dumps({'name': name, 'type': role})}
            path.write_text(json.dumps({'messages': [message]}))
            if valid:
                self.assertEqual(smoke.messages(path, peers, counts, True), 1)
            else:
                with self.assertRaises(ValueError):
                    smoke.messages(path, peers, counts, True)
        self.assertEqual(counts, {'peer': 0, 'rsu': 1})

    def test_empty_event_frame_allowed_but_whole_stream_silence_fails(self):
        obs = SimpleNamespace(pose={'timestamp': 1.0})
        for samples in [(0, 0), (0, 3)]:
            streams = {'ego/dvs': dict(type=smoke.DVS, max_offset_s=0., active_frames=0, total=0)}
            groups = [SimpleNamespace(timestamp=1., frame=i, actors={'ego': SimpleNamespace(
                observations={'dvs': obs}, sensor_index={'dvs_event_count': count})})
                for i, count in enumerate(samples)]
            with patch.object(smoke, 'radio_peers', return_value={}):
                smoke.check_content(SimpleNamespace(frame_groups=lambda: groups), streams)
            self.assertEqual(streams['ego/dvs']['status'], 'passed' if sum(samples) else 'failed')
            self.assertEqual(streams['ego/dvs']['total'], sum(samples))

    def test_rejects_incomplete_or_missing_stream_before_content_checks(self):
        # Even if the generic verifier accepts a prefix, this fixture requires every stream.
        counts = dict.fromkeys(self.types, self.frames)
        radio = 'peer/cam'
        for status, frames, observations in [
            ('partial', self.frames, counts),
            ('complete', self.frames - 1, counts),
            ('complete', self.frames, {key: n for key, n in counts.items() if key != radio}),
            ('complete', self.frames, {**counts, radio: self.frames - 1}),
        ]:
            verified = dict(passed=True, status=status, error=None, sensor_types=self.types,
                            sensor_observations=observations, verified_frame_groups=frames, config_sha256=self.digest)
            with (
                self.subTest(status=status, frames=frames, radio=observations.get(radio)),
                patch.object(smoke, 'verify_recording', return_value=verified) as verify,
                patch.object(smoke, 'RecordingReader') as reader,
            ):
                report = smoke.evaluate(self.root)
                verify.assert_called_once_with(self.root, config=smoke.CONFIG)
                reader.assert_not_called()
                self.assertFalse(report['passed'])
                self.assertTrue(report['error'])
                self.assertEqual(report['streams'][radio]['observations'], observations.get(radio, 0))
