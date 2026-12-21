"""Publication is the only source of visible S2 recordings, even after a restart."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from core.batch_plan import open_plan
from core.publication import build_publication, published_runs, read_publication
from core.recording_index import discover_recordings
from label_tools.recordings import output_key
from tests import test_verify_recording
from tools.verify_recording import segment_summary, verify_batch, verify_recording


class BatchPublicationTests(unittest.TestCase):
    def setUp(self):
        # Reuse the tiny PNG/PLY/GNSS recording, including its two committed groups.
        fixture = test_verify_recording.VerifyRecordingTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / 'batch'
        self.root.mkdir()
        self.plan = open_plan(self.root, [fixture.request, fixture.request])
        self.manifest = self.root / 'batch_acceptance.json'
        self.segments = []
        self.runs = []
        for job, attempt in zip(self.plan['jobs'], [2, 1], strict=True):
            parent = (self.root / job['config']).parent
            run = parent / f'attempt-{attempt:03d}' / 'record_demo'
            shutil.copytree(fixture.root, run)
            (run / 'dataset_info.json').write_text(json.dumps(dict(fixture.meta, run_id=run.name)))
            self.runs.append(run)
            summary = segment_summary(verify_recording(run))
            self.segments.append(dict(summary, job_id=job['job_id'], attempt=attempt,
                                      recording=run.relative_to(self.root).as_posix()))
        self.rejected = self.runs[0].parents[1] / 'attempt-001' / 'record_demo'
        shutil.copytree(self.runs[0], self.rejected)
        fixture.request.unlink()

    def publish(self, **changes):
        publication = dict(format='capture-batch-v1', plan_sha256=self.plan['plan_sha256'],
                           status='passed', total_frames=4, segments=self.segments)
        self.manifest.write_text(json.dumps(publication | changes))

    def test_publication_round_trip_uses_plan_order_without_the_live_ledger(self):
        accepted = {s['job_id']: s for s in reversed(self.segments)}
        publication = build_publication(self.root, self.plan, accepted)
        self.assertEqual(publication['segments'], self.segments)
        self.assertFalse(self.manifest.exists())
        self.assertEqual(discover_recordings(self.root), [])
        self.manifest.write_text(json.dumps(publication))
        (self.root / 'batch_state.json').write_text('incomplete scheduler state')
        self.assertEqual(published_runs(self.root, read_publication(self.root)), self.runs)
        self.assertEqual(discover_recordings(self.root), self.runs)
        self.assertTrue(verify_batch(self.root)['passed'])

    def test_builder_rejects_missing_extra_or_misassigned_takes_before_publication(self):
        first, second = self.segments
        a, b = first['job_id'], second['job_id']
        for accepted in ({a: first}, {a: first, b: second, 'other': first}, {a: second, b: first},
                         {a: first, b: first}, {a: first | dict(attempt=1), b: second}):
            with self.subTest(accepted=accepted), self.assertRaises(ValueError):
                build_publication(self.root, self.plan, accepted)
        self.assertFalse(self.manifest.exists())

    def test_unpublished_attempts_hidden_at_every_level(self):
        for status in (None, 'running', 'failed', 'partial'):
            if status:
                self.publish(status=status)
            with self.subTest(status=status):
                for path in (self.base, self.root, self.root / 'jobs', self.rejected, *self.runs):
                    self.assertEqual(discover_recordings(path), [])
                self.assertFalse(verify_batch(self.root)['passed'])
        self.manifest.unlink()
        (self.root / 'batch_plan.json').unlink()
        self.assertEqual(discover_recordings(self.base), [])

    def test_repeated_yaml_is_two_jobs_and_only_selected_attempts_are_visible(self):
        self.publish()
        self.assertEqual(discover_recordings(self.base), self.runs)
        self.assertEqual(discover_recordings(self.root), self.runs)
        self.assertEqual(discover_recordings(self.rejected), [])
        self.assertEqual(discover_recordings(self.runs[0]), [self.runs[0]])
        self.assertEqual([output_key(run) for run in self.runs], [
            'batch/jobs/job-000001/attempt-002/record_demo',
            'batch/jobs/job-000002/attempt-001/record_demo',
        ])
        script = Path(__file__).resolve().parents[1] / 'tools/verify_recording.py'
        cli = subprocess.run([sys.executable, str(script), str(self.root), '--batch', '--workers', '2'],
                             capture_output=True, timeout=30)
        self.assertEqual(cli.returncode, 0, cli)
        result = json.loads(cli.stdout)
        self.assertEqual(result['verified_frame_groups'], 4)
        self.assertEqual(result['plan_sha256'], self.plan['plan_sha256'])
        self.assertEqual(result['decoded'], {'sensor.camera.rgb': 4, 'sensor.lidar.ray_cast': 4,
                                             'sensor.other.gnss': 4})
        self.assertEqual([(s['job_id'], s['attempt']) for s in result['segments']],
                         [('job-000001', 2), ('job-000002', 1)])

    def assert_rejected(self):
        report = verify_batch(self.root)
        self.assertFalse(report['passed'], report)
        with self.assertRaises((ValueError, OSError)):
            discover_recordings(self.base)

    def test_discovery_and_replay_require_a_local_finite_publication(self):
        self.publish(unused=float('nan'))
        self.assert_rejected()
        self.publish()
        elsewhere = self.base / 'other.json'
        self.manifest.rename(elsewhere)
        self.manifest.symlink_to(elsewhere)
        self.assert_rejected()

    def test_swapped_missing_extra_segments_and_plan_identity(self):
        first, second = self.segments
        for change in (dict(segments=[first], total_frames=2), dict(segments=[second, first]),
                       dict(segments=[first, second, first], total_frames=6), dict(total_frames=3),
                       dict(format='other'), dict(plan_sha256='wrong')):
            with self.subTest(change=change):
                self.publish(**change)
                self.assert_rejected()
        self.publish()
        body = json.loads(self.manifest.read_bytes())
        del body['format']
        self.manifest.write_text(json.dumps(body))
        self.assert_rejected()

    def test_misplaced_attempt_or_false_summary_is_not_publishable(self):
        first, second = self.segments
        for update in (dict(job_id=second['job_id']), dict(recording=second['recording']),
                       dict(recording=str(self.runs[0])), dict(recording='./' + first['recording']),
                       dict(recording='../record_demo'), dict(attempt=1), dict(attempt=True),
                       dict(attempt=3), dict(frames=1), dict(config_sha256='wrong'), dict(seed=5),
                       dict(first_frame=9), dict(last_frame=15), dict(decoded={})):
            with self.subTest(update=update):
                self.publish(segments=[first | update, second])
                self.assert_rejected()
        self.publish()
        self.runs[0].rename(self.runs[0].with_name('record_moved'))
        self.runs[0].symlink_to(self.rejected)
        self.assert_rejected()

    def test_tampered_run_payload_is_attributed_to_the_attempt(self):
        self.publish()
        (self.runs[0] / 'ego_vehicle/rgb_front/0000000012.png').unlink()
        report = verify_batch(self.root)
        self.assertFalse(report['passed'])
        bad, good = report['segments']
        self.assertEqual((bad['job_id'], bad['attempt']), ('job-000001', 2))
        self.assertIn('frame 12', bad['error'])
        self.assertTrue(good['passed'])

    def test_plan_must_match_a_complete_recording_from_its_archived_yaml(self):
        self.publish()
        manifest = self.runs[0] / 'dataset_info.json'
        meta = json.loads(manifest.read_bytes())
        for update in (dict(status='partial'), dict(run_id='another'), dict(config_source='profile'),
                       dict(sensor_observations={}), dict(failure_reason='unexpected')):
            with self.subTest(update=update):
                manifest.write_text(json.dumps(meta | update))
                self.assert_rejected()

    def test_frozen_yaml_and_run_archive_are_both_required(self):
        self.publish()
        for path in (self.root / self.plan['jobs'][0]['config'], self.runs[0] / 'capture.yaml'):
            body = path.read_bytes()
            path.write_bytes(body + b'\n')
            with self.subTest(path=path):
                self.assert_rejected()
            path.write_bytes(body)
        (self.root / 'batch_plan.json').unlink()
        self.assert_rejected()
