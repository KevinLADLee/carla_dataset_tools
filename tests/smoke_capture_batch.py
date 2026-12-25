"""Exercise one real CARLA 1.0 server across a sensor timeout and a scheduler SIGKILL."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import itertools
import json
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recorder.render_server import launch
from tests.validate_sensor_recording import check
from tools.verify_recording import verify_recording

CELLS = tuple(itertools.product(('Town01_Opt', 'Town02_Opt'), ('ClearNoon', 'HardRainNight')))
FRAMES = 10
TIMEOUT_JOB = 'job-000003'
INTERRUPT_JOB = 'job-000006'


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def requests(folder, per_cell):
    folder.mkdir()
    spec = yaml.safe_load((ROOT / 'config/examples/long_capture.yaml').read_bytes())
    paths = []
    for town, weather in CELLS:
        for index in range(per_cell):
            # The first two requests in each cell must both run, despite identical bytes.
            spec['recording'].update(map=town, weather=weather, frame_total=FRAMES,
                                     index_segment_frames=2, seed=17 + max(index - 1, 0))
            path = folder / f'{len(paths) + 1:06d}.yaml'
            path.write_text(yaml.safe_dump(spec, sort_keys=False))
            paths.append(path)
    return paths


def inject():
    """Change only the first recorder command for job three in this test process."""
    from tools import capture_batch

    def command(config, options):
        cmd = options.command(config)
        if options.output_root.parts[-2:] == (TIMEOUT_JOB, 'attempt-001'):
            cmd[1] = str(ROOT / 'tests/inject_sensor_timeout.py')
        return cmd

    return capture_batch.main(command_factory=command)


def interrupt(root, scheduler):
    batch = root / 'batch'
    target = batch / 'jobs' / INTERRUPT_JOB / 'attempt-001'
    deadline = time.monotonic() + 1800
    while scheduler.poll() is None and time.monotonic() < deadline:
        for path in target.glob('record_*/dataset_info.json'):
            manifest = read(path)
            if manifest.get('server_version') != '1.0':
                continue
            check(manifest['status'] == 'running' and manifest['complete_frame_groups'] < FRAMES,
                  'Missed the interruption window')
            # Kill only this scheduler. Its current recorder must finish under its own locks.
            scheduler.kill()
            scheduler.wait(timeout=10)
            save(root / 'interrupted_manifest.json', manifest)
            save(root / 'interrupted_state.json', read(batch / 'batch_state.json'))
            save(root / 'before_resume.json', inventory(batch))
            return path.parent.relative_to(batch).as_posix()
        time.sleep(.02)
    raise RuntimeError(f'Could not interrupt {INTERRUPT_JOB}. See {root / "initial.log"}')


def run(root, name, command, *, kill=False, expected_code=0):
    log = root / (name + '.log')
    save(root / (name + '.command.json'), command)
    start = time.monotonic()
    with log.open('wb') as stream, (root / (name + '.stderr.log')).open('wb') as err:
        process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=err)
        try:
            interrupted = interrupt(root, process) if kill else None
            code = process.wait()
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()
    save(root / (name + '.result.json'), dict(pid=process.pid, exit_code=code,
         interrupted_recording=interrupted, elapsed_seconds=time.monotonic() - start))
    check(code == (-signal.SIGKILL if kill else expected_code), f'{name} exited {code}. See {log}')
    return interrupted


def inventory(batch):
    """Detect new directories or rewritten manifests even if the published paths match."""
    return {
        'attempts': sorted(p.relative_to(batch).as_posix() for p in batch.glob('jobs/*/attempt-*')),
        'recordings': {p.relative_to(batch).as_posix(): [p.stat().st_ino, digest(p / 'dataset_info.json')]
                       for p in sorted(batch.glob('jobs/*/attempt-*/record_*')) if p.is_dir()},
    }


def check_timeout(root, path, config, attempt):
    partial = verify_recording(path, config)
    save(root / 'partial.json', partial)
    check(attempt['status'] == 'partial' and attempt['exit_code'] == 1 and
          'rgb_front' in partial['failure_reason'] and 'timeout' in partial['failure_reason'] and
          partial['verified_frame_groups'] == partial['complete_frame_groups'] == 3 and
          partial['error'] == "Recording is 'partial', verified committed prefix only",
          'Expected exactly three verified groups from the RGB timeout')
    return partial['verified_frame_groups']


def audit(root, configs, elapsed):
    batch = root / 'batch'
    plan = read(batch / 'batch_plan.json')
    state = read(batch / 'batch_state.json')
    publish = read(batch / 'batch_acceptance.json')
    verify = read(root / 'verify.log')
    stopped = read(root / 'initial.result.json')['interrupted_recording']
    before = read(root / 'interrupted_state.json')
    check(state['status'] == 'complete' and publish['status'] == 'passed' and verify['passed'],
          'Batch not complete or verification failed')
    current = inventory(batch)
    replay = read(root / 'before_replay.json')
    check(replay == current, 'Replay changed attempts or recordings')
    prior = read(root / 'before_resume.json')['recordings']
    check(stopped in prior and len(prior) == 7, 'Unexpected number of recordings before restart')
    for name, (inode, sha256) in prior.items():
        now = current['recordings'][name]
        check(inode == now[0] and (name == stopped or sha256 == now[1]), f'Resume overwrote {name}')
    check(before['jobs'][5]['status'] == 'running', 'Interrupted job was not marked running')
    recorded, runs, cells = set(), set(), Counter()
    previous_end = None
    first_pass = partial_groups = 0
    for index, (config, item, job, segment, result) in enumerate(zip(
            configs, plan['jobs'], state['jobs'], publish['segments'], verify['segments'], strict=True), 1):
        key = f'job-{index:06d}'
        expected = yaml.safe_load(config.read_bytes())['recording']
        request = digest(config)
        check(item['job_id'] == job['job_id'] == segment['job_id'] == key, f'{key}: wrong job order')
        check(request == item['config_sha256'] == digest(batch / item['config']) ==
              segment['config_sha256'] == result['config_sha256'], f'{key}: wrong YAML')
        for field in ('map', 'weather'):
            check(expected[field] == item[field] == result[field], f'{key}: wrong {field}')
        cells[f"{result['map']}/{result['weather']}"] += 1
        check(item['frames'] == segment['frames'] == result['verified_frame_groups'] == FRAMES
              and result['frame_rate'] == 20 and result['seed'] == expected['seed'], f'{key}: wrong timing/seed')
        check(result['client_version'] == result['server_version'] == '1.0', f'{key}: wrong CARLA version')
        check(job['status'] == 'complete' and job['recording'] == segment['recording'] and
              batch / job['recording'] == Path(result['recording']), f'{key}: wrong publication')
        attempts = job['attempts']
        check(len(attempts) == segment['attempt'] == (2 if key == TIMEOUT_JOB else 1),
              f'{key}: unexpected attempts')
        if key == INTERRUPT_JOB:
            check(job['recording'] == stopped and attempts[0]['recovered'] and attempts[0]['exit_code'] is None,
                  'Interrupted recorder was replaced or attributed an unobserved exit code')
        first_pass += attempts[0]['status'] == 'complete'
        for number, attempt in enumerate(attempts, 1):
            start = datetime.fromisoformat(attempt['started_at'])
            end = datetime.fromisoformat(attempt['ended_at'])
            check(start <= end and (previous_end is None or previous_end <= start),
                  f'{key}: overlapping recorder attempts or reversed wall clock')
            previous_end = end
            folder = batch / 'jobs' / key / f'attempt-{number:03d}'
            path = batch / attempt['recording']
            check(attempt['attempt'] == number and path.parent == folder and list(folder.glob('record_*')) == [path],
                  f'{key}: untracked recording or attempt')
            recorded.add(folder)
            meta = read(path / 'dataset_info.json')
            # run_id is a minute-based basename, unique only inside its attempt directory.
            identity = (path.stat().st_dev, path.stat().st_ino)
            check(identity not in runs and meta['status'] == attempt['status'], f'{key}: duplicate or wrong state')
            runs.add(identity)
            if number == len(attempts):
                check(attempt['recording'] == job['recording'] and attempt['status'] == 'complete',
                      f'{key}: did not publish the completed attempt')
            else:
                partial_groups += check_timeout(root, path, config, attempt)
    count = len(configs)
    groups = count * FRAMES
    check(recorded == set(batch.glob('jobs/*/attempt-*')) and len(runs) == len(current['recordings']) == count + 1,
          'Unexpected attempt directories or recordings')
    check(verify['verified_frame_groups'] == groups and verify['decoded'] ==
          {'sensor.camera.rgb': groups, 'sensor.lidar.ray_cast': groups}, 'Incomplete RGB or LiDAR coverage')
    disk = sum(p.stat().st_blocks * 512 for p in batch.rglob('*'))
    published = [s['job_id'] for s in publish['segments']]
    return dict(passed=True, cells=dict(cells), jobs=count, unique_yaml=len(set(map(digest, configs))),
                attempts=len(recorded), first_pass=first_pass, first_pass_rate=first_pass / count,
                overlapping_attempts=0,
                final_pass=len(publish['segments']), final_pass_rate=len(publish['segments']) / count,
                missing_jobs=len({j['job_id'] for j in plan['jobs']} - set(published)),
                duplicate_publications=count - len(set(published)),
                new_replay_recordings=len(current['recordings'].keys() - replay['recordings'].keys()),
                new_replay_attempts=len(set(current['attempts']) - set(replay['attempts'])),
                recovered_recording=stopped, partial_groups=partial_groups,
                verified_frame_groups=groups, decoded=verify['decoded'], elapsed_seconds=elapsed,
                jobs_per_hour=count * 3600 / elapsed, groups_per_second=groups / elapsed,
                groups_per_hour=groups * 3600 / elapsed, simulated_seconds=groups / 20, batch_disk_bytes=disk,
                gb_per_simulated_hour=disk / 1e9 * 3600 / (groups / 20))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New directory for batch and audit evidence')
    parser.add_argument('--port', type=int, default=3650)
    parser.add_argument('--per-cell', type=int, default=25)
    args = parser.parse_args()
    if args.per_cell < 2:
        parser.error('--per-cell requires at least two jobs per map/weather combination')
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    batch = root / 'batch'
    configs = requests(root / 'configs', args.per_cell)
    server = root / 'server'
    server.mkdir()
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('127.0.0.1', 8000))
    port = ['--port', str(args.port)]
    replay = [sys.executable, 'tools/capture_batch.py', str(batch)]
    # Reserve the RPC address without listening. No other service can receive
    # this request, and the frozen queue must keep every attempt available.
    with socket.socket() as offline:
        offline.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        offline.bind(('127.0.0.1', args.port))
        run(root, 'offline', [*replay, *map(str, configs), *port], expected_code=1)
        paused = read(batch / 'batch_state.json')
        save(root / 'offline_state.json', paused)
        check(paused['status'] == 'paused' and 'No reachable CARLA' in paused['error']
              and len(paused['jobs']) == len(configs) and not any(j['attempts'] for j in paused['jobs'])
              and not inventory(batch)['attempts'], 'Offline batch spent a recorder attempt')
    with launch(server, '127.0.0.1', args.port, 'capture'):
        start = time.monotonic()
        run(root, 'initial', [sys.executable, str(Path(__file__).resolve()), '--inject', str(batch)], kill=True)
        # Make the original source paths unavailable for the restart and no-op replay.
        submitted = (root / 'configs').rename(root / 'submitted')
        configs = [submitted / path.name for path in configs]
        check(read(batch / 'batch_state.json')['server'] ==
              dict(host='127.0.0.1', port=args.port, launch_server=None), 'Missing dedicated server settings')
        run(root, 'resume', [*replay, '--wait-lock', '180'])
        elapsed = time.monotonic() - start
        save(root / 'before_replay.json', inventory(batch))
        run(root, 'replay', replay)
    run(root, 'verify', [sys.executable, 'tools/verify_recording.py', str(batch), '--batch'])
    result = audit(root, configs, elapsed)
    save(root / 'result.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--inject']:
        del sys.argv[1]
        raise SystemExit(inject())
    main()
