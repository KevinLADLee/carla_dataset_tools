"""Offline scheduler tests using short subprocesses and real PNG/PLY/GNSS fixtures."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from core.batch_plan import atomic_json
from core.recording_index import discover_recordings
from tests import test_verify_recording
from batch import BatchOptions, batch_status, run_batch, runtime, scheduler as batch, state as ledger
from tools.capture_batch import main
from tools.verify_recording import verify_batch


# Stand in for the CARLA process only. Plan, restart, verification and publication
# are exercised with the production code and files.
RECORDER = """
import json, os, pathlib, shutil, signal, sys
source, output, mode = sys.argv[1:]
run = pathlib.Path(output) / 'record_same_minute'
shutil.copytree(source, run)
path = run / 'dataset_info.json'
meta = json.loads(path.read_bytes())
meta.update(run_id=run.name)
if mode == 'permanent':
    meta.update(status='failed', failure_type='ConfigValidationError',
                failure_reason='recording.map unavailable', complete_frame_groups=0)
elif mode == 'timeout':
    meta.update(status='partial', failure_type='RuntimeError',
                failure_reason='Sensor rgb_front timeout waiting for frame')
elif mode == 'killed':
    meta.update(status='running')
elif mode == 'corrupt':
    (run / 'ego_vehicle/rgb_front/0000000010.png').unlink()
elif mode == 'stop':
    os.kill(os.getppid(), signal.SIGTERM)
path.write_text(json.dumps(meta))
if mode == 'invalid_manifest':
    path.write_text('{')
if mode == 'killed':
    os.kill(os.getpid(), signal.SIGKILL)
sys.exit(int(meta['status'] != 'complete'))
"""


class CaptureBatchTests(unittest.TestCase):
    def setUp(self):
        fixture = test_verify_recording.VerifyRecordingTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / 'batch'
        self.enterContext(patch.object(runtime, 'LOCK_DIR', self.root.parent / 'ports'))
        self.online = self.enterContext(patch.object(batch, 'reachable', return_value=True))
        self.source = str(fixture.root)
        self.request = str(fixture.request)
        self.plan = self.root / 'batch_plan.json'
        self.path = self.root / 'batch_state.json'
        self.publication = self.root / 'batch_acceptance.json'
        self.modes = []
        self.output = io.StringIO()
        self.launches = []
        self.servers = []
        self.port = 49367

    def command(self, config, args):
        output = args.output_root
        self.launches.append(output)
        self.servers.append((args.host, args.port, args.launch_server))
        self.assertTrue(self.modes, 'Unexpected launch')
        return [sys.executable, '-c', RECORDER, self.source, str(output), self.modes.pop(0)]

    def invoke(self, *modes, count=0, flags=(), code=0):
        self.modes = list(modes)
        with redirect_stdout(self.output), redirect_stderr(self.output):
            args = [str(self.root), *([self.request] * count), '--retry-delay', '0', '--port', str(self.port), *flags]
            result = main(args, command_factory=self.command)
        self.assertEqual(result, code, self.output.getvalue())
        self.assertFalse(self.modes)
        return json.loads(self.path.read_bytes())

    def test_retry_duplicate_inputs_and_read_only_replay(self):
        state = self.invoke('timeout', 'ok', 'ok', count=2)
        self.assertEqual(state['status'], 'complete')
        first, second = state['jobs']
        self.assertEqual([a['status'] for a in first['attempts']], ['partial', 'complete'])
        self.assertEqual([a['exit_code'] for a in first['attempts']], [1, 0])
        self.assertNotEqual(first['recording'], second['recording'])
        self.assertEqual(discover_recordings(self.root), [self.root / j['recording'] for j in (first, second)])
        self.assertTrue(verify_batch(self.root)['passed'])
        Path(self.request).unlink()
        self.online.reset_mock()
        self.online.return_value = False
        self.assertEqual(self.invoke(), state)
        self.online.assert_not_called()
        self.assertEqual(len(self.launches), 3)

    def test_library_resume_inherits_serial_settings_before_first_state(self):
        options = BatchOptions(host='localhost', port=self.port, launch_server='stock', min_free_gib=0,
                               retry_delay=3, gib_per_sim_hour=11)
        with patch.object(batch, 'atomic_json', side_effect=InterruptedError('before first state')):
            with self.assertRaises(InterruptedError):
                run_batch(self.root, [self.request], options=options)
        self.assertTrue(self.plan.is_file())
        self.assertFalse(self.path.exists())
        Path(self.request).unlink()

        def command(config, target):
            self.assertEqual((target.host, target.port, target.launch_server), ('localhost', self.port, 'stock'))
            self.assertEqual(config, self.root / 'jobs/job-000001/capture.yaml')
            return [Path(sys.executable), '-c', RECORDER, self.source, target.output_root, 'ok']

        with patch.object(signal, 'signal', side_effect=AssertionError('Library took over signals')):
            with redirect_stdout(self.output):
                self.assertEqual(run_batch(self.root, command_factory=command), 0)
        self.assertFalse((self.root / '.batch_init.json').exists())
        state = batch_status(self.root)
        self.assertEqual(state['counts'], {'complete': 1})
        self.assertEqual(state['limits'], dict(min_free_gib=0, gib_per_sim_hour=11, retry_delay=3, start_interval=0))
        self.assertTrue(verify_batch(self.root)['passed'])

    def test_known_exit_without_manifest_is_terminal_even_after_restart(self):
        def no_manifest(config, target):
            return [sys.executable, '-c', 'raise SystemExit(2)']

        with patch.object(batch.Scheduler, 'finish', side_effect=InterruptedError('after wait')):
            with self.assertRaises(InterruptedError):
                run_batch(self.root, [self.request], options=BatchOptions(port=self.port), command_factory=no_manifest)
        result = self.invoke(code=1)
        attempt, = result['jobs'][0]['attempts']
        self.assertEqual(attempt['exit_code'], 2)
        self.assertFalse(attempt['retryable'])
        self.assertEqual(self.launches, [])

    def test_interruption_during_serial_snapshot_write_recovers_the_original_target(self):
        options = BatchOptions(port=self.port, launch_server='capture', min_free_gib=0, max_attempts=1)
        with patch('core.batch_plan._snapshots', side_effect=InterruptedError('before snapshots')):
            with self.assertRaises(InterruptedError):
                run_batch(self.root, [self.request], options=options)
        self.assertFalse(self.plan.exists())
        Path(self.request).unlink()
        self.modes = ['ok']
        with redirect_stdout(self.output):
            self.assertEqual(run_batch(self.root, command_factory=self.command), 0)
        self.assertEqual(self.servers, [('127.0.0.1', self.port, 'capture')])
        self.assertEqual(batch_status(self.root)['limits']['min_free_gib'], 0)
        self.assertEqual(json.loads(self.plan.read_bytes())['max_attempts'], 1)

    def test_invalid_commands_do_not_consume_attempts(self):
        for value in ('python script.py', []):
            with self.subTest(command=value), self.assertRaisesRegex(ValueError, 'argument list'):
                run_batch(self.root, [self.request], options=BatchOptions(port=self.port),
                          command_factory=lambda config, target: value)
        self.assertEqual(batch_status(self.root)['jobs'][0]['attempts'], [])

    def test_external_rpc_stream_or_aux_must_not_overlap_default_tm(self):
        for port in (7998, 7999, 8000):
            with self.subTest(port=port), self.assertRaisesRegex(ValueError, 'Traffic Manager'):
                run_batch(self.root, [self.request], options=BatchOptions(port=port))
        self.assertFalse(self.plan.exists())

    def test_permanent_or_exhausted_job_does_not_prevent_next_request(self):
        state = self.invoke('permanent', 'timeout', 'timeout', 'ok', count=3, code=1)
        self.assertEqual(state['status'], 'failed')
        self.assertEqual([len(j['attempts']) for j in state['jobs']], [1, 2, 1])
        self.assertEqual([j['status'] for j in state['jobs']], ['failed', 'failed', 'complete'])
        self.assertFalse(self.publication.exists())
        self.assertFalse(discover_recordings(self.root))
        resumed = self.invoke(code=1)
        self.assertEqual(resumed['jobs'], state['jobs'])
        self.invoke(flags=['--max-attempts', '5'], code=1)

    def test_terminate_finishes_active_recorder_and_pauses_before_next_job(self):
        state = self.invoke('stop', count=2, code=128 + signal.SIGTERM)
        self.assertEqual(state['status'], 'paused')
        self.assertEqual([j['status'] for j in state['jobs']], ['complete', 'pending'])
        self.assertFalse(self.publication.exists())
        self.assertEqual(self.invoke('ok')['status'], 'complete')
        self.assertEqual(len(self.launches), 2)

    def test_recovery_after_recorder_wrote_complete_but_before_scheduler_save(self):
        with patch.object(batch.Scheduler, 'finish', side_effect=RuntimeError('crash')):
            pending = self.invoke('ok', count=1, flags=['--max-attempts', '1'], code=1)
        self.assertEqual(pending['jobs'][0]['status'], 'running')
        self.online.reset_mock()
        self.online.return_value = False
        current = self.invoke()
        self.online.assert_not_called()
        attempt, = current['jobs'][0]['attempts']
        self.assertTrue(attempt['recovered'])
        self.assertEqual(attempt['exit_code'], 0)
        self.assertEqual(attempt['status'], 'complete')
        self.assertEqual(len(self.launches), 1)

    def test_killed_recorder_checkpoint_is_retained_on_new_attempt(self):
        state = self.invoke('killed', 'ok', count=1)
        partial, complete = state['jobs'][0]['attempts']
        self.assertEqual(partial['exit_code'], -signal.SIGKILL)
        self.assertEqual(partial['status'], 'partial')
        manifest = self.root / partial['recording'] / 'dataset_info.json'
        self.assertEqual(json.loads(manifest.read_bytes())['status'], 'partial')
        self.assertEqual(complete['status'], 'complete')
        self.assertEqual(discover_recordings(self.root), [self.root / complete['recording']])

    def test_disk_pause_does_not_consume_a_try(self):
        state = self.invoke(count=1, flags=['--min-free-gib', '1e12'], code=1)
        self.assertEqual(state['status'], 'paused')
        self.assertEqual(state['jobs'][0]['attempts'], [])
        self.invoke(flags=['--status'])
        self.assertEqual(self.invoke(code=1)['status'], 'paused')
        self.assertEqual(self.invoke('ok', flags=['--min-free-gib', '1'])['status'], 'complete')

    def test_external_outage_pauses_before_retry_or_claiming_the_next_job(self):
        self.online.side_effect = [True, False]
        state = self.invoke('timeout', count=2, code=1)
        self.assertEqual(state['status'], 'paused')
        self.assertIn('No reachable CARLA instance', state['error'])
        self.assertEqual([j['status'] for j in state['jobs']], ['retrying', 'pending'])
        self.assertEqual([len(j['attempts']) for j in state['jobs']], [1, 0])
        self.assertFalse(self.publication.exists())

        self.online.side_effect = None
        self.online.return_value = False
        self.assertEqual(self.invoke(code=1)['jobs'], state['jobs'])
        self.online.return_value = True
        resumed = self.invoke('ok', 'ok')
        self.assertEqual([len(j['attempts']) for j in resumed['jobs']], [2, 1])
        self.assertTrue(verify_batch(self.root)['passed'])

    def test_restore_nondefault_target_from_batch_directory(self):
        flags = ['--host', 'localhost', '--launch-server', 'stock', '--gib-per-sim-hour', '12']
        with patch.object(batch.shutil, 'disk_usage', return_value=SimpleNamespace(free=2**30)):
            state = self.invoke(count=1, flags=flags, code=1)
        self.assertEqual(state['status'], 'paused')
        self.modes = ['ok']
        with redirect_stdout(self.output):
            self.assertEqual(main([str(self.root)], command_factory=self.command), 0)
        self.assertEqual(self.servers, [('localhost', self.port, 'stock')])
        self.online.assert_not_called()

    def test_interrupt_before_recorder_start_preserves_last_available_slot(self):
        save = batch.Scheduler.save

        def crash(scheduler):
            save(scheduler)
            raise RuntimeError('stop before mkdir')

        with patch.object(batch.Scheduler, 'save', crash):
            self.invoke('ok', count=1, flags=['--max-attempts', '1'], code=1)
        self.assertFalse(self.launches[0].exists())
        final = self.invoke('ok')
        self.assertEqual(self.launches[0], self.launches[1])
        self.assertEqual(len(final['jobs'][0]['attempts']), 1)
        self.assertEqual(final['status'], 'complete')

    def test_interrupted_recovery_remains_retryable_on_second_restart(self):
        recover = ledger.recover_interrupted

        def crash(path):
            recover(path)
            raise RuntimeError('stop between checkpoint recovery and state update')

        with patch.object(ledger, 'recover_interrupted', crash):
            self.invoke('killed', count=1, code=1)
        final = self.invoke('ok')
        self.assertEqual([a['status'] for a in final['jobs'][0]['attempts']], ['partial', 'complete'])

    def test_resume_after_final_publication_before_state_update(self):
        def crash(path, data):
            atomic_json(path, data)
            if path == self.publication:
                raise RuntimeError('stop after publication')

        with patch.object(batch, 'atomic_json', crash):
            self.invoke('ok', count=1, code=1)
        self.assertTrue(verify_batch(self.root)['passed'])
        self.assertEqual(self.invoke()['status'], 'complete')
        self.assertEqual(len(self.launches), 1)

    def test_bad_result_not_published_and_bad_replay_not_replaced(self):
        state = self.invoke('corrupt', count=1, code=1)
        self.assertEqual(state['jobs'][0]['status'], 'failed')
        self.assertFalse(self.publication.exists())
        self.invoke(code=1)
        self.assertEqual(len(self.launches), 1)

    def test_changed_publication_or_missing_file_stops_replay(self):
        state = self.invoke('ok', count=1)
        publication = json.loads(self.publication.read_bytes())
        atomic_json(self.publication, publication | dict(total_frames=9))
        self.invoke(code=1)
        atomic_json(self.publication, publication)
        path = self.root / state['jobs'][0]['recording']
        (path / 'ego_vehicle/rgb_front/0000000010.png').unlink()
        self.invoke(code=1)
        self.assertEqual(len(self.launches), 1)

    def test_new_malformed_manifest_does_not_strand_other_jobs(self):
        result = self.invoke('invalid_manifest', 'ok', count=2, code=1)
        self.assertEqual([j['status'] for j in result['jobs']], ['failed', 'complete'])
        self.assertFalse(self.publication.exists())

    def test_only_transient_failures_retry(self):
        for reason in ('time-out of 10000ms while waiting for the simulator',
                       'RPC error from server', '[Errno 5] Input/output error'):
            self.assertTrue(batch.retryable(dict(failure_type='RuntimeError', failure_reason=reason)))
        self.assertFalse(batch.retryable(dict(failure_type='ConfigValidationError', failure_reason='bad timeout')))
        self.assertFalse(batch.retryable(dict(failure_type='RuntimeError', failure_reason='wrong pose')))

    def test_orphaned_attempt_and_state_mismatch_are_rejected(self):
        state = self.invoke('ok', count=1)
        atomic_json(self.path, state | dict(plan_sha256='bad'))
        self.invoke(code=1)
        atomic_json(self.path, state)
        (self.launches[0].parent / 'attempt-002').mkdir()
        self.invoke(code=1)

    def test_locks_held_by_child_after_scheduler_closes_its_handles(self):
        self.root.mkdir()
        other = self.root.parent / 'other'
        other.mkdir()
        args = BatchOptions(host='localhost', port=self.port, wait_lock=0)
        with patch.dict(os.environ, TMPDIR=str(self.root.parent)), runtime.exclusive(self.root, args) as (_, fds):
            child = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'],
                                     pass_fds=fds, stdin=subprocess.PIPE)
        try:
            for directory, port in ((self.root, self.port + 4), (other, self.port), (other, self.port + 4)):
                args = BatchOptions(host='127.0.0.1', port=port, wait_lock=0)
                with self.assertRaisesRegex(RuntimeError, 'active'), runtime.exclusive(directory, args):
                    self.fail('Child failed to hold locks')
        finally:
            child.communicate(timeout=5)
        with runtime.exclusive(other, args):
            pass
