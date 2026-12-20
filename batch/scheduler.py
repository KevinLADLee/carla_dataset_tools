"""Single owner of all job transitions, child processes and batch publication."""
from contextlib import ExitStack
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time

from core.batch_plan import atomic_json, attempt_path, finish_initialization, open_plan
from core.frame_sources import batch_token
from core.recording_index import CAPTURE_BATCH_FORMAT
from core.verification import segment_summary, verify_recording
from .dispatch import DispatchQueue
from .runtime import ROOT, BatchOptions, exclusive
from .state import final_manifest, job_status, load_state, now, read_json, recording, retryable, unstarted


def reachable(instance):
    """A failed external server must not burn through the queue's retry budget."""
    try:
        with socket.create_connection((instance['host'], instance['port']), timeout=.25):
            return True
    except OSError:
        return False


class Scheduler:
    def __init__(self, root, plan, runtime, locks, command_factory=None):
        self.root, self.plan, self.runtime, self.locks = root, plan, runtime, locks
        self.command_factory = command_factory
        self.state = load_state(root, plan)
        if runtime.instances:
            self.state['instances'] = runtime.instances
        self.publication = root / 'batch_acceptance.json'
        self.stop_signal = None
        self.segments = {}

    def request_stop(self, signum, frame):
        self.stop_signal = signum

    def save(self, status='running', error=None):
        self.state.update(status=status, heartbeat=now(), scheduler_pid=os.getpid(), error=error)
        self.state.update(self.runtime.settings)
        atomic_json(self.root / 'batch_state.json', self.state)
        if error:
            print(f'Batch {status}: {error}', file=sys.stderr)

    def check_run(self, spec, attempt, path):
        result = verify_recording(path, self.root / spec['config'])
        if not result['passed']:
            raise ValueError(f"{path}: {result['error']}")
        summary = segment_summary(result)
        if (result['run_id'] != path.name or result['config_source'] != 'file' or result['failure_reason'] is not None
                or result.get('capture_endpoint') != attempt.get('capture_endpoint')
                or summary['config_sha256'] != spec['config_sha256']
                or summary['frames'] != spec['frames']):
            raise ValueError(f'{path}: recording does not match frozen plan')
        return dict(job_id=spec['job_id'], attempt=attempt['attempt'],
                    recording=str(path.relative_to(self.root)), **summary)

    def finish(self, spec, job, *, recovered=False):
        """The commit marker on disk settles an attempt even if wait() never returned."""
        attempt = job['attempts'][-1]
        try:
            path, meta = final_manifest(self.root, attempt)
        except (ValueError, KeyError, TypeError) as exc:
            # A rejected new attempt must not strand independent jobs. A damaged
            # previously accepted recording is handled separately in reconcile().
            meta = dict(status='failed', failure_type='ValueError', failure_reason=str(exc))
        status = meta.get('status')
        retry = False
        error = meta.get('failure_reason') or attempt.get('error')
        if status == 'complete' and attempt['exit_code'] not in (None, 0):
            error, status = f"Recorder exited {attempt['exit_code']} despite complete manifest", 'failed'
        elif status == 'complete':
            try:
                segment = self.check_run(spec, attempt, path)
            except ValueError as exc:
                error, status = str(exc), 'failed'
            else:
                self.segments[job['job_id']] = segment
                job['recording'] = segment['recording']
        elif status in ('partial', 'failed'):
            retry = retryable(meta)
        else:
            status = 'failed'
            exit_code = attempt['exit_code']
            retry = (recovered and exit_code is None) or (exit_code or 0) < 0 or meta.get('status') == 'running'
            error = error or f"No final manifest, recorder exit {attempt['exit_code']}. See {attempt['log']}"
        attempt.update(status=status, recovered=recovered, error=error, retryable=retry,
                       complete_frame_groups=meta.get('complete_frame_groups', 0), ended_at=now())
        job['status'] = job_status(job['attempts'], self.plan['max_attempts'])
        self.save()
        print(job['job_id'], attempt['attempt'], job['status'], error or '', flush=True)

    def capture(self, spec, job, instance):
        reserved = job['status'] == 'running'
        number = len(job['attempts']) if reserved else len(job['attempts']) + 1
        relative = attempt_path(spec, number)
        output = self.root / relative
        endpoint = None
        if instance:
            endpoint = dict(instance, token=batch_token(self.plan, job['job_id'], number))
        target = self.runtime.target(output, endpoint)
        config = self.root / spec['config']
        command = self.command_factory(config, target) if self.command_factory else target.command(config)
        if not isinstance(command, (list, tuple)) or not command:
            raise ValueError('Expected a nonempty recorder argument list')
        command = [os.fsdecode(arg) for arg in command]
        attempt = dict(attempt=number, status='running', output=str(relative), log=str(relative / 'recorder.log'),
                       started_at=now(), exit_code=None, recording=None, complete_frame_groups=0, command=command)
        if endpoint:
            attempt['capture_endpoint'] = endpoint
        if reserved:
            job['attempts'][-1] = attempt
        else:
            job['attempts'].append(attempt)
        job['status'] = 'running'
        self.save()
        output.mkdir(exist_ok=reserved)
        with (self.root / attempt['log']).open('ab' if reserved else 'xb') as log:
            try:
                child = subprocess.Popen(command, cwd=ROOT, pass_fds=self.locks, start_new_session=True,
                                         stdout=log, stderr=subprocess.STDOUT)
            except OSError as exc:
                attempt['error'] = str(exc)
                self.finish(spec, job)
                return None
        attempt['pid'] = child.pid
        self.save()
        return child

    def progress(self, job):
        attempt = job['attempts'][-1]
        path = recording(self.root / attempt['output'])
        if path and (path / 'dataset_info.json').is_file():
            try:
                meta = read_json(path / 'dataset_info.json')
                committed = meta['complete_frame_groups']
            except (ValueError, KeyError, TypeError):
                # Finish checking the manifest once the child exits.
                return
            attempt.update(recording=str(path.relative_to(self.root)), complete_frame_groups=committed)

    def reconcile(self):
        published = self.publication.exists()
        for spec, job in zip(self.plan['jobs'], self.state['jobs']):
            if job['status'] == 'complete':
                attempt = job['attempts'][-1]
                path = recording(self.root / attempt['output'])
                if (not path or str(path.relative_to(self.root)) != job['recording']
                        or attempt['recording'] != job['recording']):
                    raise ValueError(f"{job['job_id']}: completed recording missing or changed")
                self.segments[job['job_id']] = self.check_run(spec, attempt, path)
            elif published or self.state['status'] == 'complete':
                raise ValueError('Published batch contains unfinished tasks')
            elif job['status'] == 'running':
                if not unstarted(self.root, job['attempts'][-1]):
                    self.finish(spec, job, recovered=True)

    def _collect(self, queue, active):
        for slot, (child, spec, job) in list(active.items()):
            code = child.poll()
            if code is None:
                continue
            del active[slot]
            job['attempts'][-1]['exit_code'] = code
            self.save()
            self.finish(spec, job)
            if job['status'] == 'retrying':
                queue.retry(spec, job, slot, time.monotonic())

    def _launch_ready(self, queue, active, clock):
        for slot, instance, index in queue.ready(active, clock):
            if self.stop_signal:
                break
            if instance and not self.runtime.server.launch_server and not reachable(instance):
                queue.unavailable[slot] = clock + 1
                continue
            spec, job = queue.pending[index]
            seconds = sum(s['simulation_seconds'] for _, s, _ in active.values())
            needed = queue.required_gib(spec, seconds)
            if shutil.disk_usage(self.root).free < needed * 2**30:
                if active:
                    break
                return f"Insufficient free disk space for {job['job_id']} ({needed:.3f} GiB)"
            queue.pending.pop(index)
            child = self.capture(spec, job, instance)
            if child is not None:
                active[slot] = (child, spec, job)
                queue.next_start = clock + self.runtime.limits['start_interval']
        if queue.pending and not active and queue.offline(clock):
            return 'No reachable CARLA instance. Restore a server and resume this batch.'

    def dispatch(self):
        """Only this loop changes job state. Each slot owns at most one recorder."""
        jobs = zip(self.plan['jobs'], self.state['jobs'], strict=True)
        queue = DispatchQueue(self.runtime, jobs, time.monotonic())
        active = {}
        heartbeat = 0
        while active or queue.pending:
            self._collect(queue, active)
            clock = time.monotonic()
            if active and clock >= heartbeat:
                for _, _, job in active.values():
                    self.progress(job)
                self.save()
                heartbeat = clock + 1
            if not active and self.stop_signal and queue.pending:
                self.save('paused', signal.Signals(self.stop_signal).name)
                return 128 + self.stop_signal
            error = self._launch_ready(queue, active, clock)
            if error:
                self.save('paused', error)
                return 1
            if active or queue.pending:
                time.sleep(.05)
        return 0

    def run(self):
        self.reconcile()
        code = self.dispatch()
        if code:
            return code
        if len(self.segments) != len(self.plan['jobs']):
            self.save('failed', 'One or more jobs failed')
            return 1
        segments = [self.segments[item['job_id']] for item in self.plan['jobs']]
        result = dict(format=CAPTURE_BATCH_FORMAT, plan_sha256=self.plan['plan_sha256'], status='passed',
                      total_frames=sum(s['frames'] for s in segments), segments=segments)
        if self.runtime.instances:
            result['instances'] = self.runtime.instances
        if self.publication.exists():
            if read_json(self.publication) != result:
                raise ValueError('Published batch differs from verified recordings')
        else:
            atomic_json(self.publication, result)
        if self.state['status'] != 'complete':
            self.save('complete')
        return 0


def run_batch(output, configs=(), *, options=BatchOptions(), handle_signals=False, command_factory=None):
    """Submit or resume a batch. The CLI opts in to handling SIGINT and SIGTERM.

    A custom command factory receives (frozen_yaml, recorder_options) and returns
    an argv list. It must write the standard recorder output and manifest.
    """
    root = Path(output).resolve()
    root.mkdir(exist_ok=True, parents=True)
    with exclusive(root, options) as (runtime, locks), ExitStack() as signals:
        pool = None
        if runtime.instances:
            pool = dict(instances=runtime.instances, launch_server=runtime.server.launch_server, limits=runtime.limits)
        plan = open_plan(root, list(map(Path, configs)), options.max_attempts, pool=pool,
                         serial=runtime.settings if pool is None else None)
        if bool(runtime.instances) != ('pool' in plan):
            raise ValueError('Cannot switch between parallel and serial capture on resume')
        scheduler = Scheduler(root, plan, runtime, locks, command_factory)
        if pool is None and not (root / 'batch_state.json').exists():
            scheduler.state.update(runtime.settings)
            atomic_json(root / 'batch_state.json', scheduler.state)
        finish_initialization(root)
        if handle_signals:
            for sig in (signal.SIGINT, signal.SIGTERM):
                signals.callback(signal.signal, sig, signal.signal(sig, scheduler.request_stop))
        return scheduler.run()
