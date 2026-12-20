"""Compare a serial control and an isolated parallel replay of a frozen S2 plan."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.batch_plan import atomic_json, read_plan
from recorder.render_server import launch
from tests.parallel_metrics import ResourceSampler
from tests.smoke_capture_batch import inventory, read, run
from tests.validate_sensor_recording import check


def single(root, port, submit):
    folder = root / 'server-1'
    folder.mkdir()
    with launch(folder, '127.0.0.1', port, 'capture'), ResourceSampler(root):
        started = time.monotonic()
        run(root, 'initial', [*submit, '--port', str(port)])
        return time.monotonic() - started


def wait_for(root, process, predicate, timeout=1200):
    """Check only atomically published state, never use a CARLA tick to synchronize."""
    until = time.monotonic() + timeout
    state = root / 'batch/batch_state.json'
    while time.monotonic() < until and process.poll() is None:
        if state.is_file():
            snapshot = read(state)
            if any(job['status'] == 'failed' for job in snapshot['jobs']):
                raise RuntimeError(f'Terminal job failure. See {root}/initial.log')
            result = predicate(snapshot)
            if result:
                return result
        time.sleep(.1)
    raise RuntimeError(f'Missed {predicate.__name__} in {root}/initial.log')


def in_flight(root, state):
    for job in state['jobs']:
        if job['status'] == 'running':
            attempt = job['attempts'][-1]
            for path in (root / 'batch' / attempt['output']).glob('record_*/dataset_info.json'):
                manifest = read(path)
                if manifest['status'] == 'running' and manifest.get('server_version') == '1.0':
                    yield job, attempt, manifest


def disrupt(root, process, port, group, restart):
    def loaded_map(state):
        if sum(job['status'] == 'complete' for job in state['jobs']) < 40:
            return
        for job, attempt, manifest in in_flight(root, state):
            if (attempt['capture_endpoint']['port'] == port and manifest.get('map_loaded')
                    and 'actual_map' not in manifest):
                return job, manifest

    victim, manifest = wait_for(root, process, loaded_map)
    check(os.getpgid(group) == group, 'Expected our dedicated CARLA process group')
    event = dict(job_id=victim['job_id'], port=port, group=group, killed_at=time.time(),
                 manifest=manifest)
    atomic_json(root / 'server_fault.json', event)
    os.killpg(group, signal.SIGKILL)

    def exited(state):
        failed = next(j for j in state['jobs'] if j['job_id'] == victim['job_id'])['attempts'][0]
        if failed['status'] in ('partial', 'failed'):
            check(failed['retryable'], 'Service loss should be retryable')
            return failed

    event['failed_attempt'] = wait_for(root, process, exited, timeout=220)
    event['replacement_group'] = restart()
    event['restored_at'] = time.time()
    atomic_json(root / 'server_fault.json', event)

    def both_recording(state):
        if sum(job['status'] == 'complete' for job in state['jobs']) < 60:
            return
        running = list(in_flight(root, state))
        if len(running) == 2 and any(m['complete_frame_groups'] < 10 for _, _, m in running):
            return state

    snapshot = wait_for(root, process, both_recording)
    process.kill()
    check(process.wait(timeout=10) == -signal.SIGKILL, 'Did not interrupt the scheduler')
    atomic_json(root / 'interrupted_state.json', snapshot)
    atomic_json(root / 'before_resume.json', inventory(root / 'batch'))


def parallel(root, port, submit, cli, probe):
    with ExitStack() as servers:
        def start(number, name):
            folder = root / name
            folder.mkdir()
            manager = servers.enter_context(ExitStack())
            info = manager.enter_context(launch(folder, '127.0.0.1', number, 'capture'))
            return manager, info['launcher_pid']

        victim, group = start(port, 'server-1')
        start(port + 10, 'server-2')

        def restart():
            # The previous recorder must have finished cleanup before reusing its endpoint.
            victim.close()
            return start(port, 'server-1-restart')[1]

        command = [*submit, '--ports', str(port), str(port + 10), '--start-interval', '4']
        with ResourceSampler(root):
            started = time.monotonic()
            if probe:
                run(root, 'initial', command)
            else:
                atomic_json(root / 'initial.command.json', command)
                with (root / 'initial.log').open('xb') as log:
                    process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                    try:
                        disrupt(root, process, port, group, restart)
                    finally:
                        if process.poll() is None:
                            process.terminate()
                            process.wait()
                run(root, 'resume', [*cli, '--wait-lock', '180'])
            return time.monotonic() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['single', 'parallel', 'probe'])
    parser.add_argument('original', type=Path, help='Original frozen S2 batch with 100 jobs')
    parser.add_argument('output', type=Path, help='New experiment directory')
    parser.add_argument('--code-root', type=Path, default=ROOT, help='Optional frozen baseline checkout')
    parser.add_argument('--port', type=int, default=3670)
    args = parser.parse_args()
    original, root = args.original.resolve(), args.output.resolve()
    plan = read_plan(original)
    configs = [str(original / job['config']) for job in plan['jobs']]
    check(len(configs) == 100, 'Expected the S2 100-job plan')
    if args.mode == 'probe':
        configs = [configs[i + offset] for i in range(0, 100, 25) for offset in (0, 1)]
    root.mkdir(parents=True)
    batch = root / 'batch'
    cli = [sys.executable, str(args.code_root.resolve() / 'tools/capture_batch.py'), str(batch)]
    submit = [*cli, *configs]
    if args.mode == 'single':
        elapsed = single(root, args.port, submit)
    else:
        elapsed = parallel(root, args.port, submit, cli, args.mode == 'probe')
    atomic_json(root / 'timing.json', dict(mode=args.mode, elapsed_seconds=elapsed,
                original_plan_sha256=plan['plan_sha256'], original=str(original)))
    before = inventory(batch)
    atomic_json(root / 'before_replay.json', before)
    run(root, 'replay', cli)
    check(before == inventory(batch), 'Replay created or changed recording data')
    run(root, 'verify', [sys.executable, 'tools/verify_recording.py', str(batch), '--batch'])
    print(f'{args.mode}: capture, replay and offline verification passed in {root}', flush=True)


if __name__ == '__main__':
    main()
