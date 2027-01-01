"""Offline coverage for immutable S2 batch inputs and restart boundaries."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from core.batch_plan import atomic_json, open_plan, read_plan


class BatchPlanTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.batch = self.directory / 'batch'
        self.batch.mkdir()
        self.plan = self.batch / 'batch_plan.json'
        self.first = self.directory / 'sunny-☀.yaml'
        self.second = self.directory / 'rainy-night-☂.yaml'
        template = Path(__file__).resolve().parents[1] / 'config/examples/capture.yaml'
        config = yaml.safe_load(template.read_bytes())
        config['recording'].update(map='Town01_Opt', weather='ClearNoon', frame_total=5, frame_step=2)
        self.first.write_bytes(b'# original bytes\r\n' + yaml.safe_dump(config).encode())
        config['recording'].update(map='Town02_Opt', weather='HardRainNight', frame_total=10, frame_step=1)
        self.second.write_text(yaml.safe_dump(config))

    def test_order_repetitions_sampling_and_restart_without_sources(self):
        configs = [self.first, self.second, self.first]
        with patch.dict(os.environ, CARLA_MAP='Town12'):
            plan = open_plan(self.batch, configs)
        self.assertEqual(plan['max_attempts'], 2)
        self.assertEqual(json.loads(self.plan.read_bytes()), plan)
        jobs = plan['jobs']
        self.assertEqual([job['job_id'] for job in jobs], ['job-000001', 'job-000002', 'job-000003'])
        self.assertEqual([job['frames'] for job in jobs], [3, 10, 3])
        self.assertEqual([job['simulation_seconds'] for job in jobs], [0.25, 0.5, 0.25])
        self.assertEqual([job['map'] for job in jobs], ['Town01_Opt', 'Town02_Opt', 'Town01_Opt'])
        self.assertEqual([job['weather'] for job in jobs], ['ClearNoon', 'HardRainNight', 'ClearNoon'])
        for job, path in zip(jobs, configs):
            self.assertEqual(job['source'], str(path.resolve()))
            self.assertEqual(job['config'], f"jobs/{job['job_id']}/capture.yaml")
            self.assertEqual(job['config_sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual((self.batch / job['config']).read_bytes(), path.read_bytes())
        self.first.unlink()
        self.second.unlink()
        with patch('core.batch_plan.os.replace', side_effect=AssertionError('unexpected write')):
            self.assertEqual(read_plan(self.batch), plan)
            self.assertEqual(open_plan(self.batch, []), plan)

    def test_resume_compares_bytes_in_order_and_retry_limit(self):
        plan = open_plan(self.batch, [self.first, self.second], 3)
        copy = self.directory / 'copy.yaml'
        copy.write_bytes(self.first.read_bytes())
        self.assertEqual(open_plan(self.batch, [copy, self.second], 3), plan)
        self.first.write_bytes(self.first.read_bytes() + b'\n')
        for configs, attempts in (([self.first, self.second], 3), ([self.second, copy], None),
                                  ([copy], None), ([], 2)):
            with self.subTest(configs=configs, attempts=attempts), self.assertRaises(ValueError):
                open_plan(self.batch, configs, attempts)
        self.assertEqual(read_plan(self.batch), plan)

    def test_invalid_inputs_never_create_a_partial_batch(self):
        for configs, attempts in (([], None), ([self.first], -1), ([self.first], 0),
                                  ([self.first], True), ([self.first], 2.5)):
            with self.subTest(configs=configs, attempts=attempts), self.assertRaises(ValueError):
                open_plan(self.batch, configs, attempts)
        config = yaml.safe_load(self.second.read_bytes())
        config['actors'][0]['route'] = {'from_file': 'absent.yaml'}
        for body, error in ((yaml.safe_dump(config), 'from_file'), ('wrong: yaml', 'Unknown'),
                            ('actors: []\nactors: []', 'duplicate')):
            self.second.write_text(body)
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                open_plan(self.batch, [self.first, self.second])
        self.assertFalse(list(self.batch.iterdir()))

    def test_interrupted_snapshot_write_resumes_exact_plan_without_original_files(self):
        replace = os.replace

        def interrupt_second(src, dst):
            if dst.parent.name == 'job-000002':
                raise InterruptedError('simulated interruption')
            replace(src, dst)

        expected = self.second.read_bytes()
        with patch('core.batch_plan.os.replace', side_effect=interrupt_second):
            with self.assertRaises(InterruptedError):
                open_plan(self.batch, [self.first, self.second], 4)
        self.assertFalse(self.plan.exists())
        with self.assertRaises(ValueError):
            open_plan(self.batch, [self.second, self.first])
        self.first.unlink()
        self.second.unlink()
        plan = open_plan(self.batch, [])
        self.assertEqual(plan['max_attempts'], 4)
        self.assertEqual((self.batch / plan['jobs'][1]['config']).read_bytes(), expected)
        self.assertEqual(plan, read_plan(self.batch))

    def test_preexisting_results_and_missing_plan_are_never_overwritten(self):
        evidence = self.batch / 'attempts'
        evidence.mkdir()
        with self.assertRaisesRegex(ValueError, 'empty'):
            open_plan(self.batch, [self.first])
        self.assertTrue(evidence.is_dir())
        evidence.rmdir()
        plan = open_plan(self.batch, [self.first])
        self.plan.unlink()
        with self.assertRaisesRegex(ValueError, 'empty'):
            open_plan(self.batch, [self.second])
        self.assertEqual((self.batch / plan['jobs'][0]['config']).read_bytes(), self.first.read_bytes())

    def test_stale_journal_cannot_reinitialize_existing_attempts(self):
        # Stop after all snapshots are durable, just before the plan commit.
        def interrupt_publication(path, value):
            if path == self.plan:
                raise InterruptedError()
            atomic_json(path, value)

        with patch('core.batch_plan.atomic_json', side_effect=interrupt_publication):
            with self.assertRaises(InterruptedError):
                open_plan(self.batch, [self.first])
        attempt = self.batch / 'jobs/job-000001/attempt-001'
        attempt.mkdir()
        evidence = attempt / 'recorder.log'
        evidence.write_bytes(b'retained')
        with self.assertRaisesRegex(ValueError, 'existing attempts'):
            open_plan(self.batch, [])
        self.assertFalse(self.plan.exists())
        self.assertEqual(evidence.read_bytes(), b'retained')

    def test_orphaned_initial_tempfile_is_neither_read_nor_deleted(self):
        temp = self.batch / '.batch_init.json-1234_abc'
        temp.write_bytes(b'{')
        plan = open_plan(self.batch, [self.first])
        self.assertEqual(plan, read_plan(self.batch))
        self.assertEqual(temp.read_bytes(), b'{')

    def test_damaged_plan_or_snapshot_is_rejected_and_never_repaired(self):
        plan = open_plan(self.batch, [self.first])
        atomic_json(self.plan, dict(plan, max_attempts=8))
        with self.assertRaisesRegex(ValueError, 'plan hash'):
            read_plan(self.batch)
        atomic_json(self.plan, plan)
        snapshot = self.batch / plan['jobs'][0]['config']
        snapshot.write_bytes(self.first.read_bytes() + b'# changed\n')
        with self.assertRaisesRegex(ValueError, 'hash'):
            open_plan(self.batch, [self.first])
        self.assertNotEqual(snapshot.read_bytes(), self.first.read_bytes())
        snapshot.unlink()
        with self.assertRaisesRegex(ValueError, 'missing'):
            open_plan(self.batch, [self.first])
        self.assertFalse(snapshot.exists())

    def test_symlinked_snapshot_or_parent_cannot_redirect_reads(self):
        plan = open_plan(self.batch, [self.first])
        path = self.batch / plan['jobs'][0]['config']
        for entry in (path, path.parent, path.parent.parent, self.plan):
            with self.subTest(entry=entry):
                outside = self.directory / entry.name
                entry.rename(outside)
                entry.symlink_to(outside)
                with self.assertRaisesRegex(ValueError, 'symlink'):
                    open_plan(self.batch, [])
                entry.unlink()
                outside.rename(entry)

    def test_recomputed_plan_hash_cannot_bypass_metadata_and_path_checks(self):
        plan = open_plan(self.batch, [self.first])
        plan.pop('plan_sha256')
        for changes in ({'job_id': 'job-000002'}, {'config': f'../{self.first.name}'}, {'frames': 5},
                        {'map': 'Town02_Opt'}, {'weather': 'HardRainNight'}):
            forged = dict(plan, jobs=[plan['jobs'][0] | changes])
            payload = json.dumps(forged, sort_keys=True, separators=(',', ':')).encode('utf-8')
            forged['plan_sha256'] = hashlib.sha256(payload).hexdigest()
            atomic_json(self.plan, forged)
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, 'invalid batch job|metadata'):
                read_plan(self.batch)

    def test_failed_json_replacement_keeps_previous_state(self):
        path = self.batch / 'state.json'
        atomic_json(path, {'attempt': 1})
        with patch('core.batch_plan.os.replace', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                atomic_json(path, {'attempt': 2})
        with self.assertRaises(ValueError):
            atomic_json(path, {'time': float('nan')})
        self.assertEqual(json.loads(path.read_bytes()), {'attempt': 1})
        self.assertEqual(list(self.batch.iterdir()), [path])
