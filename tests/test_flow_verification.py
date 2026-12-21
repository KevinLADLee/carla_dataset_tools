"""Check optional traffic observations alongside two committed, nonconsecutive frames."""
import hashlib
import json
import unittest

from config.config_manager import ConfigManager, ConfigValidationError
from core.verification import verify_recording
from tests import test_verify_recording
from tests.test_recording_reader import table


class FlowVerificationTests(unittest.TestCase):
    def setUp(self):
        fixture = test_verify_recording.VerifyRecordingTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.root, self.meta = fixture.root, fixture.meta
        self.cfg = json.loads(fixture.archive.read_bytes())
        actor = self.cfg['actors'][0]
        sensor = actor['sensors'][0]
        kind = 'sensor.camera.instance_segmentation'
        sensor['type'] = self.meta['sensors'][sensor['name']]['type'] = kind
        metadata = fixture.rig / sensor['name'] / 'sensor_metadata.json'
        info = json.loads(metadata.read_bytes())
        info['sensor_type'] = info['carla_blueprint']['attributes']['type'] = kind
        metadata.write_text(json.dumps(info))
        self.camera = f"{actor['name']}/{sensor['name']}"
        self.rays = self.root / 'visibility_rays.jsonl'
        self.meta.update(visibility_reference=self.rays.name, visibility_probes=[[self.camera, actor['name']]])
        target = dict(actor_id=7, type=actor['type'], rays=[])
        self.samples = [dict(frame=frame, timestamp=stamp, cameras={self.camera: {actor['name']: target}})
                        for frame, stamp in [(10, 1.), (12, 1.1)]]
        self.write_samples(self.samples)
        self.csv = self.root / 'traffic_light_states.csv'
        actors = {key: dict(self.cfg['traffic_lights'], opendrive_id=key) for key in ('10', '2')}
        self.cfg['traffic_lights']['record_states'] = True
        self.meta['traffic_lights'] = dict(file=self.csv.name, actors=actors)
        self.rows = [dict(frame=frame, timestamp=stamp, actor_id=i, state=state)
                     for frame, stamp, states in [(10, 1., ['Red', 'Green']), (12, 1.1, ['Red', 'Yellow'])]
                     for i, state in zip((2, 10), states)]
        table(self.csv, self.rows)

    def write_samples(self, samples):
        self.rays.write_text(''.join(json.dumps(s) + '\n' for s in samples))

    def verify(self, passed=False):
        source = json.dumps(self.cfg).encode()
        (self.root / 'capture.yaml').write_bytes(source)
        self.meta['config_sha256'] = hashlib.sha256(source).hexdigest()
        (self.root / 'dataset_info.json').write_text(json.dumps(self.meta))
        result = verify_recording(self.root)
        self.assertEqual(result['passed'], passed, result)
        return result

    def test_sampled_clocks_numeric_actor_order_and_change_count(self):
        result = self.verify(passed=True)
        self.assertEqual(result['traffic_light_observations'], 4)
        self.assertEqual(result['traffic_light_changes'], 1)
        self.assertEqual(result['visibility_observations'], 2)

    def test_ordinary_take_needs_no_probes(self):
        del self.meta['visibility_probes'], self.meta['visibility_reference']
        self.assertIn('Unlisted visibility', self.verify()['error'])
        self.rays.unlink()
        self.cfg['traffic_lights'] = dict(record_states=True)
        self.assertNotIn('visibility_observations', self.verify(passed=True))

    def test_archived_scene_probes_are_read_only_and_still_require_evidence(self):
        self.cfg['occlusion'] = dict(cameras=[self.camera], targets=['ego_vehicle'])
        self.assertEqual(self.verify(passed=True)['visibility_observations'], 2)
        config_path = self.root / 'capture.yaml'
        manager = ConfigManager()
        self.assertEqual(manager.load_recording(self.root), self.cfg)
        self.assertEqual(hashlib.sha256(manager.source_bytes).hexdigest(), self.meta['config_sha256'])
        with self.assertRaisesRegex(ConfigValidationError, 'occlusion_qa.py record'):
            manager.load_config(config_path)
        config_path.write_bytes(config_path.read_bytes() + b'\n')
        with self.assertRaisesRegex(ConfigValidationError, 'hash mismatch'):
            manager.load_recording(self.root)
        self.cfg['occlusion']['targets'] = ['another_actor']
        self.assertIn('Visibility probes differ', self.verify()['error'])
        self.cfg['occlusion']['targets'] = ['ego_vehicle']
        del self.meta['visibility_probes'], self.meta['visibility_reference']
        self.rays.unlink()
        self.assertIn('visibility reference', self.verify()['error'])

    def test_manifest_must_match_requested_cameras_and_timings(self):
        del self.meta['visibility_probes']
        self.assertIn('Visibility probes', self.verify()['error'])
        self.meta['traffic_lights']['actors']['10']['green_time'] += 1
        self.assertIn('green_time', self.verify()['error'])

    def test_light_state_identity_and_clock_stop_before_counting_group(self):
        for change in (None, dict(actor_id=2), dict(timestamp=1.15), dict(frame=11), dict(state='Go')):
            with self.subTest(change=change):
                table(self.csv, self.rows[:-1] + ([] if change is None else [self.rows[-1] | change]))
                result = self.verify()
                self.assertIn('Traffic light 10 at frame 12', result['error'])
                self.assertEqual(result['last_verified_frame'], 10)

    def test_probe_target_and_clock_stop_before_counting_group(self):
        target = self.samples[-1]['cameras'][self.camera]['ego_vehicle']
        bad_targets = [dict(cameras={self.camera: {'ego_vehicle': target | change}})
                       for change in (dict(actor_id=8), dict(type='vehicle.bad'), dict(rays=[[0, 1]]))]
        for change in (None, dict(frame=10), dict(timestamp=1.2), dict(cameras={}),
                       dict(cameras={self.camera: {}}), *bad_targets):
            with self.subTest(change=change):
                self.write_samples(self.samples[:1] + ([] if change is None else [self.samples[-1] | change]))
                result = self.verify()
                self.assertIn('Visibility at frame 12', result['error'])
                self.assertEqual(result['last_verified_frame'], 10)

    def test_complete_rejects_extra_rows_and_partial_ignores_torn_suffixes(self):
        self.write_samples(self.samples * 2)
        self.assertIn('visibility records after final frame', self.verify()['error'])
        table(self.csv, self.rows * 2)
        self.assertIn('traffic light records after final frame', self.verify()['error'])
        self.write_samples(self.samples)
        table(self.csv, self.rows)
        for path in (self.csv, self.rays):
            with path.open('ab') as stream:
                stream.write(b'\xff')
        for status in ('partial', 'running'):
            self.meta['status'] = status
            result = self.verify()
            self.assertEqual(result['verified_frame_groups'], 2)
            self.assertIn('committed prefix', result['error'])

    def test_probe_pixels_and_hits_must_be_valid_before_indexing_a_mask(self):
        target = next(iter(self.samples[0]['cameras'][self.camera].values()))
        miss = [3, 1, None, False, None, None, None]
        hit = [0, 0, 14, True, 2.0, -3.2, 5.]
        target['rays'] = [miss, hit]
        self.write_samples(self.samples)
        self.verify(passed=True)
        for ray in ([None]*7, [-1, *hit[1:]], [4, *hit[1:]], [0, 2, *hit[2:]], [*miss[:3], True, *miss[4:]],
                    [*hit[:3], 1, *hit[4:]], [*hit[:6], None]):
            with self.subTest(ray=ray):
                target['rays'] = [ray]
                self.write_samples(self.samples)
                self.assertIn('invalid ray', self.verify()['error'])
