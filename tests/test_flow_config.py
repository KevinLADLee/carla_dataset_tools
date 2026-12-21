"""Traffic flow requests are resolved before CARLA starts or a batch is frozen."""
from itertools import product
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import yaml

from config.config_manager import ConfigManager, ConfigValidationError
from core.batch_plan import _digest, open_plan
from core.recording_index import discover_recordings
from core.verification import segment_summary, verify_batch
from core.verification.visibility import validate_probes
from tests import test_flow_verification


class FlowConfigTests(unittest.TestCase):
    def setUp(self):
        self.manager = ConfigManager()
        self.base = self.manager.load_profile('pedestrian_occlusion')
        self.walkers = self.base.pop('pedestrians')
        self.times = self.base.pop('traffic_lights')
        self.views = ['ego_vehicle/instance_rear', 'ego_vehicle/instance_front']
        self.targets = ['traffic_suv', 'delivery_van']

    def test_traffic_features_round_trip_without_probes(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'flow.yaml'
            for crossing, lights in product((False, True), repeat=2):
                with self.subTest(crossing=crossing, lights=lights):
                    request = self.base.copy()
                    if crossing:
                        request['pedestrians'] = self.walkers
                    if lights:
                        request['traffic_lights'] = dict(self.times, record_states=True)
                    path.write_text(yaml.safe_dump(request))
                    resolved = self.manager.load_config(path)
                    self.assertEqual(resolved, request)

    def test_new_requests_and_batches_reject_old_scene_key_before_freezing(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'capture.yaml'
            batch = Path(tmp) / 'batch'
            batch.mkdir()
            for spec in (None, {}, False, dict(cameras=self.views, targets=self.targets)):
                path.write_text(yaml.safe_dump(dict(self.base, occlusion=spec)))
                message = 'occlusion.*tools/occlusion_qa.py record'
                with self.subTest(spec=spec), self.assertRaisesRegex(ConfigValidationError, message):
                    self.manager.load_config(path)
                with self.assertRaisesRegex(ValueError, message):
                    open_plan(batch, [path])
                self.assertEqual(list(batch.iterdir()), [])

    def test_map_defaults_can_be_recorded_without_overriding_the_cycle(self):
        request = dict(self.base, traffic_lights={'record_states': True})
        self.manager._validate_config(request, 'flow.yaml')
        self.assertEqual(request['traffic_lights'], {'record_states': True})

    def test_published_snapshot_with_old_probes_can_be_verified_but_never_resumed(self):
        fixture = test_flow_verification.FlowVerificationTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.verify(passed=True)
        source = fixture.root / 'capture.yaml'
        with TemporaryDirectory() as tmp:
            batch = Path(tmp)
            plan = open_plan(batch, [source])
            job, = plan['jobs']
            # Reconstruct the original frozen request, run and publication from the same bytes.
            fixture.cfg['occlusion'] = dict(cameras=[fixture.camera], targets=['ego_vehicle'])
            fixture.meta['run_id'] = 'record_demo'
            summary = segment_summary(fixture.verify(passed=True))
            snapshot = batch / job['config']
            snapshot.write_bytes(source.read_bytes())
            job['config_sha256'] = summary['config_sha256']
            plan.pop('plan_sha256')
            plan['plan_sha256'] = _digest(plan)
            (batch / 'batch_plan.json').write_text(json.dumps(plan))
            run = snapshot.parent / 'attempt-001' / 'record_demo'
            shutil.copytree(fixture.root, run)
            segment = dict(summary, job_id=job['job_id'], attempt=1, recording=run.relative_to(batch).as_posix())
            publication = dict(format='capture-batch-v1', plan_sha256=plan['plan_sha256'],
                               status='passed', total_frames=2, segments=[segment])
            (batch / 'batch_acceptance.json').write_text(json.dumps(publication))
            self.assertEqual(discover_recordings(batch), [run])
            self.assertTrue(verify_batch(batch)['passed'])
            with self.assertRaisesRegex(ValueError, 'occlusion_qa.py record'):
                open_plan(batch, [])
            snapshot.write_bytes(source.read_bytes() + b'\n')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                discover_recordings(batch)

    def test_rejects_partial_or_invalid_light_timings_and_flags(self):
        for lights in [None, {}, {'red_time': 2}, {'record_states': True, 'green_time': 1},
                       {'record_states': 1}, {'record_states': 'false'}, dict(self.times, phase=2),
                       *(dict(self.times, yellow_time=x) for x in (False, -1, '3', float('nan'), float('inf')))]:
            with self.subTest(lights=lights), self.assertRaisesRegex(ConfigValidationError, 'traffic_lights'):
                self.manager._validate_config(dict(self.base, traffic_lights=lights), 'flow.yaml')

    def test_walker_names_cannot_shadow_explicit_or_generated_actors(self):
        self.base['actors'].append(dict(type='vehicle.test', spawn_point=0))
        for name in ('delivery_van', f"vehicle.test_{len(self.base['actors'])}"):
            self.walkers['crossings'][0]['name'] = name
            with self.subTest(name=name), self.assertRaisesRegex(ConfigValidationError, 'duplicates actor'):
                self.manager._validate_config(dict(self.base, pedestrians=self.walkers), 'flow.yaml')

    def test_qa_keeps_per_camera_subsets_and_rejects_ambiguous_requests(self):
        self.base['actors'].append(dict(name='rig', type='infrastructure', spawn_point={}))
        a, b = self.views
        groups = [[a, 'traffic_suv'], [b, 'delivery_van']]
        self.assertEqual(validate_probes(self.base, groups), groups)
        for invalid in (None, [], [a], [[a]], [groups[0], groups[0]], [[a, 'unknown']], [[a, 'rig']],
                        [[a, 'crossing_01']], [[a, 'traffic_suv', 'traffic_suv']], [[a, {}]],
                        [['ego_vehicle/fisheye_front', 'traffic_suv']], [['ego_vehicle/hss_lidar', 'delivery_van']]):
            with self.subTest(groups=invalid), self.assertRaises(ValueError):
                validate_probes(self.base, invalid)
        groups[1].append('crossing_01')
        self.assertEqual(validate_probes(dict(self.base, pedestrians=self.walkers), groups), groups)
