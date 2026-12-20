"""Exercise the real process scheduler and persistent locks without driving a CARLA world."""
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from batch import BatchOptions, runtime, scheduler as batch
from tools.capture_batch import main
from core.batch_plan import read_plan


# A timed child with the actual scheduler CLI. Data verification itself is covered
# separately with real PNG, PLY, world and GNSS files in test_frame_sources.
CHILD = """
import json, sys, time
from pathlib import Path
output = Path(sys.argv[sys.argv.index('--output-root') + 1])
folder = output / 'record_same_minute'
folder.mkdir()
time.sleep(.18)
status = sys.argv[1]
meta = dict(status=status, complete_frame_groups=10 if status == 'complete' else 0)
if status == 'failed':
    meta.update(failure_type='RuntimeError', failure_reason='time-out waiting for the simulator')
(folder / 'dataset_info.json').write_text(json.dumps(meta))
sys.exit(int(status == 'failed'))
"""


class ParallelDispatchTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.base / 'batch'
        self.enterContext(patch.object(runtime, 'LOCK_DIR', self.base / 'locks'))
        self.config = self.base / 'small.yaml'
        sample = batch.ROOT / 'config/examples/long_capture.yaml'
        self.config.write_text(sample.read_text().replace('frame_total: 72000', 'frame_total: 10'))
        self.options = ['--ports', '40120', '40130', '--retry-delay', '0']
        self.commands = []
        self.fail_once = False
        self.corrupt = False

        def fake_command(config, args):
            argv = args.command(config)
            self.commands.append(argv)
            status = 'failed' if self.fail_once and len(self.commands) == 1 else 'complete'
            return [sys.executable, '-c', CHILD, status, *argv[2:]]

        self.command = fake_command
        self.enterContext(patch.object(batch, 'verify_recording', self.result))
        self.online = self.enterContext(patch.object(batch, 'reachable', return_value=True))

    def state(self):
        return batch.read_json(self.output / 'batch_state.json')

    def result(self, run, config):
        job = next(j for j in self.state()['jobs'] if j['job_id'] == config.parent.name)
        endpoint = job['attempts'][-1]['capture_endpoint'].copy()
        if self.corrupt:
            endpoint['port'] += 10
        return dict(passed=True, config_source='file', failure_reason=None, run_id=run.name,
                    capture_endpoint=endpoint, actual_map='Town01_Opt', actual_weather='default',
                    actual_tm_port=endpoint['tm_port'], world_id=1, frame_sources_sha256='0' * 64,
                    config_sha256=read_plan(self.output)['jobs'][0]['config_sha256'],
                    first_complete_frame=1, last_verified_frame=10, verified_frame_groups=10, seed=17,
                    sensor_observations=dict(rgb=10), sensor_types=dict(rgb='sensor.camera.rgb'))

    def invoke(self, count=0, *flags, code=0):
        args = [str(self.output), *([str(self.config)] * count), *flags]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
            result = main(args, command_factory=self.command)
        self.assertEqual(result, code, err.getvalue())

    def test_two_concurrent_slots_reuse_in_order_and_replay(self):
        self.invoke(5, *self.options)
        state = self.state()
        jobs = state['jobs']
        self.assertEqual([j['status'] for j in jobs], ['complete'] * 5)
        attempts = [j['attempts'][0] for j in jobs]
        self.assertLess(attempts[1]['started_at'], attempts[0]['ended_at'])
        self.assertEqual(len({a['capture_endpoint']['token'] for a in attempts}), 5)
        last = {}
        for attempt, cmd in zip(attempts, self.commands):
            endpoint = attempt['capture_endpoint']
            port = endpoint['port']
            self.assertGreaterEqual(attempt['started_at'], last.get(port, ''))
            last[port] = attempt['ended_at']
            for flag, value in [('--port', port), ('--tm-port', port + 3), ('--batch-token', endpoint['token'])]:
                self.assertEqual(cmd[cmd.index(flag) + 1], str(value))
        self.assertEqual(set(last), {40120, 40130})
        publication = batch.read_json(self.output / 'batch_acceptance.json')
        self.assertEqual(publication['instances'], state['instances'])
        self.assertEqual([s['job_id'] for s in publication['segments']], [j['job_id'] for j in jobs])
        self.config.unlink()
        self.invoke()
        self.assertEqual(len(self.commands), 5)
        self.invoke(0, '--port', '40120', code=1)
        self.invoke(0, '--ports', '40130', '40120', code=1)
        self.invoke(0, '--launch-server', code=1)

    def test_first_slot_rpc_timeout_retry_uses_other_instance(self):
        self.fail_once = True
        self.invoke(1, *self.options)
        attempts = self.state()['jobs'][0]['attempts']
        self.assertEqual([a['status'] for a in attempts], ['failed', 'complete'])
        self.assertEqual([a['capture_endpoint']['port'] for a in attempts], [40120, 40130])

    def test_no_live_instance_pauses_then_single_live_instance_drains_queue(self):
        self.online.return_value = False
        self.invoke(2, *self.options, code=1)
        self.assertEqual(self.state()['status'], 'paused')
        self.assertEqual(self.commands, [])
        self.online.side_effect = lambda instance: instance['port'] == 40130
        self.invoke()
        for job in self.state()['jobs']:
            attempt, = job['attempts']
            self.assertEqual(attempt['capture_endpoint']['port'], 40130)

    def test_initial_pool_survives_before_state_is_created(self):
        with patch.object(batch.Scheduler, 'run', side_effect=RuntimeError('stop before first state write')):
            self.invoke(1, *self.options, '--launch-server', 'stock', code=1)
        self.assertFalse((self.output / 'batch_state.json').exists())
        self.config.unlink()
        self.invoke()
        self.online.assert_not_called()
        self.assertIn('stock', self.commands[0])
        self.assertEqual(self.state()['instances'][0]['port'], 40120)

    def test_empty_log_without_recorder_does_not_spend_the_last_try(self):
        with patch.object(batch.subprocess, 'Popen', side_effect=RuntimeError('interruption before spawn')):
            self.invoke(1, *self.options, '--max-attempts', '1', code=1)
        self.invoke()
        attempt, = self.state()['jobs'][0]['attempts']
        self.assertEqual(attempt['status'], 'complete')
        self.assertEqual(attempt['attempt'], 1)

    def test_wrong_world_cannot_commit(self):
        self.corrupt = True
        self.invoke(1, *self.options, code=1)
        self.assertEqual(self.state()['jobs'][0]['status'], 'failed')
        self.assertFalse((self.output / 'batch_acceptance.json').exists())

    def test_invalid_and_overlapping_reservations(self):
        for ports in [('40120',), ('40120', '40123'), ('40120', '40120'), ('40120', '65533')]:
            self.invoke(1, '--ports', *ports, code=1)
        self.assertFalse(self.commands)
        args = BatchOptions(host='127.0.0.2', port=None, ports=(40110, 40120), wait_lock=0)
        with runtime.exclusive(self.base, args):
            self.invoke(1, *self.options, code=1)
        self.assertFalse(self.commands)

    def test_disk_budget_covers_every_active_slot(self):
        # Exactly one 0.5 s recording fits. The second must wait.
        with patch.object(batch.shutil, 'disk_usage', return_value=SimpleNamespace(free=2 * 2**30)):
            self.invoke(2, *self.options, '--gib-per-sim-hour', '7200')
        first, second = self.state()['jobs']
        self.assertGreaterEqual(second['attempts'][0]['started_at'], first['attempts'][0]['ended_at'])
