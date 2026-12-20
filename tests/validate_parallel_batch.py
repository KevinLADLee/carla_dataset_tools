"""Audit an existing single, probe or parallel run of smoke_parallel_batch.py offline."""
import argparse
from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.batch_plan import atomic_json, read_plan
from core.frame_sources import batch_token, validate_instances
from core.recording_index import discover_recordings
from tests.smoke_capture_batch import CELLS, FRAMES, digest, inventory, read
from tests.validate_sensor_recording import check
from tools.verify_recording import verify_batch, verify_recording


def stamp(iso):
    return datetime.fromisoformat(iso).timestamp()


def servers(root, mode, state, publication):
    """Match process groups, independent user directories and render settings to the declared pool."""
    pool = state.get('instances')
    if mode == 'single':
        check(pool is None and 'instances' not in publication, 'Serial control used a parallel pool')
        ports = [state['server']['port']]
    else:
        validate_instances(pool)
        check(len(pool) == 2 and pool == publication['instances'], 'Published instance pool changed')
        ports = [instance['port'] for instance in pool]
    if mode == 'parallel':
        ports.append(ports[0])
    pids, users, settings = [], set(), set()
    for name, port in zip(('server-1', 'server-2', 'server-1-restart'), ports):
        directory = root / name
        server = read(directory / 'render_server.json')
        cmd = server['arguments']
        check(server['mode'] == 'capture' and f'-carla-rpc-port={port}' in cmd
              and '-RenderOffScreen' in cmd and '-quality-level=Epic' in cmd, f'{name}: wrong launch options')
        user_dir, = [arg for arg in cmd if arg.startswith('-UserDir=')]
        users.add(user_dir)
        check(digest(directory / server['engine_ini']) == server['sha256'], f'{name}: changed renderer')
        settings.add(server['sha256'])
        if mode != 'single':
            pids.append(server['launcher_pid'])
    check(len(settings) == 1 and len(users) == len(ports) and len(set(pids)) == len(pids),
          'Expected isolated servers with identical rendering')
    return pids


def check_attempt(batch, item, attempt, number, plan, state):
    key = item['job_id']
    folder = Path('jobs') / key / f'attempt-{number:03d}'
    path = batch / attempt['recording']
    check(attempt['output'] == str(folder) and attempt['log'] == str(folder / 'recorder.log')
          and attempt['attempt'] == number and path.parent == batch / folder
          and list(path.parent.glob('record_*')) == [path], f'{key}: wrong attempt directory')
    meta = read(path / 'dataset_info.json')
    check(meta['run_id'] == path.name and meta['status'] == attempt['status']
          and meta['complete_frame_groups'] == attempt['complete_frame_groups']
          and digest(path / 'capture.yaml') == meta['config_sha256'] == item['config_sha256'],
          f'{key}: attempt result mismatch')
    args = attempt['command']
    port = int(args[args.index('--port') + 1])
    check(Path(args[args.index('--output-root') + 1]) == path.parent
          and Path(args[args.index('--config') + 1]) == batch / item['config'], f'{key}: wrong recorder request')
    tm_port = 8000
    if 'instances' in state:
        instance, = [s for s in state['instances'] if s['port'] == port]
        tm_port = instance['tm_port']
        token = batch_token(plan, key, number)
        check(attempt['capture_endpoint'] == meta['capture_endpoint'] == dict(instance, token=token)
              and args[args.index('--host') + 1] == instance['host']
              and int(args[args.index('--tm-port') + 1]) == tm_port
              and args[args.index('--batch-token') + 1] == token, f'{key}: mixed endpoints')
    else:
        check(port == state['server']['port'] and 'capture_endpoint' not in meta, f'{key}: wrong control server')
    if attempt['status'] == 'complete':
        log = (batch / attempt['log']).read_text(errors='replace')
        ticks = re.findall(r'World Tick -> FrameID: (\d+), Recorded Frames: (\d+), Timestamp: ([\d.]+)s', log)
        with (path / 'master_index.csv').open() as stream:
            clock = [(row['frame'], str(i), f"{float(row['timestamp']):.3f}") for i, row in enumerate(csv.DictReader(stream))]
        check(f'TM port: {tm_port}' in log and f'Loading map: {item["map"]}' in log
              and len(clock) == FRAMES and ticks == clock, f'{key}: recorder log or tick clock mismatch')
        check(attempt['exit_code'] == 0 or (attempt['recovered'] and attempt['exit_code'] is None),
              f'{key}: abnormal successful exit')
    start, end = stamp(attempt['started_at']), stamp(attempt['ended_at'])
    check(start < end, f'{key}: invalid recorder interval')
    return dict(job=key, port=port, start=start, end=end, success=attempt['status'] == 'complete')


def timeline(events, parallel):
    per_port = {}
    for event in sorted(events, key=lambda row: row['start']):
        queue = per_port.setdefault(event['port'], [])
        check(not queue or queue[-1]['end'] <= event['start'], f"Overlapping attempts on port {event['port']}")
        queue.append(event)
    check(len(per_port) == (2 if parallel else 1), 'Wrong number of active worlds')
    successes = sorted(e['end'] for e in events if e['success'])
    result = dict(same_port_overlaps=0, jobs_by_port={str(p): sum(row['success'] for row in queue)
                                                    for p, queue in per_port.items()})
    if len(successes) >= 40:
        result['first_40_jobs_seconds'] = successes[39] - min(e['start'] for e in events)
    if parallel:
        left, right = per_port.values()
        seconds = sum(max(0, min(a['end'], b['end']) - max(a['start'], b['start']))
                      for a in left for b in right if a['success'] and b['success'])
        check(seconds > 0, 'No concurrent successful attempts on different worlds')
        result['concurrent_success_seconds'] = seconds
    return result


def recovery(root, state, current, events, fault, launchers):
    victim, port = fault['job_id'], fault['port']
    failed, = [e for e in events if not e['success']]
    start, restored = fault['killed_at'], fault['restored_at']
    check(failed['job'] == victim and failed['port'] == port
          and failed['start'] <= start <= failed['end'] <= restored
          and sum(e['success'] and e['end'] <= start for e in events) >= 40
          and [fault['group'], fault['replacement_group']] == [launchers[0], launchers[2]],
          'Unexpected failed attempt or replacement server')
    check(fault['manifest']['status'] == 'running' and fault['manifest']['map_loaded']
          and fault['manifest']['capture_endpoint'] == fault['failed_attempt']['capture_endpoint'],
          'Expected a live CARLA world at fault injection')
    healthy = [e['job'] for e in events if e['port'] != port and e['success'] and start <= e['end'] <= restored]
    check(healthy, 'No successful work on the healthy server during the outage')
    check(any(e['success'] and e['port'] == port and e['start'] >= restored for e in events),
          'The restarted server never completed a new job')

    before, interrupted = read(root / 'before_resume.json'), read(root / 'interrupted_state.json')
    check(interrupted['scheduler_pid'] != state['scheduler_pid'] == read(root / 'resume.result.json')['pid']
          and interrupted['instances'] == state['instances'], 'The scheduler did not restart with its original pool')
    check(read(root / 'resume.command.json')[2:] == [str(root / 'batch'), '--wait-lock', '180'],
          'Expected recovery using the batch directory alone')
    recovered, active, previous = [], set(), set()
    for old, final in zip(interrupted['jobs'], state['jobs'], strict=True):
        key = old['job_id']
        check(key == final['job_id'], 'Changed job order after interruption')
        for index, attempt in enumerate(old['attempts']):
            latest = final['attempts'][index]
            name = latest['recording']
            previous.add(name)
            check(before['recordings'][name][0] == current['recordings'][name][0], f'{key}: replaced directory')
            if attempt['status'] == 'running':
                active.add(latest['capture_endpoint']['port'])
                check(latest['status'] == 'complete' and latest['pid'] == attempt['pid']
                      and latest['started_at'] == attempt['started_at'], f'{key}: restarted active recorder')
                if latest['recovered']:
                    recovered.append(key)
            else:
                check(latest == attempt and before['recordings'][name] == current['recordings'][name],
                      f'{key}: overwrote a finalized attempt')
    check(sum(j['status'] == 'complete' for j in interrupted['jobs']) >= 60
          and len(active) == 2 and recovered and previous == set(before['recordings'])
          and set(before['attempts']) == {str(Path(name).parent) for name in previous},
          'Pre-restart inventory incomplete or no recorder recovered')
    return dict(fault_job=victim, failed_port=port, outage_seconds=restored - start,
                healthy_jobs_during_outage=healthy, recovered_jobs=recovered,
                preserved_directories=len(previous), unchanged_final_manifests=len(previous) - len(active))


def negative_controls(batch, segments):
    """Replace one frame in a fresh copy. Leave original files, names and indices intact."""
    target = segments[0]
    port = target['capture_endpoint']['port']
    original = batch / target['recording']
    results = {}
    for name, suffix in [('rgb_front', 'png'), ('lidar', 'ply')]:
        frame = target['first_frame'] + 1
        relative = Path('ego_vehicle') / name / f'{frame:010d}.{suffix}'
        expected = digest(original / relative)
        for other in segments:
            other_port = other['capture_endpoint']['port']
            if other_port == port:
                continue
            donor = batch / other['recording'] / relative.parent / f"{other['first_frame'] + 1:010d}.{suffix}"
            replacement = digest(donor)
            if expected != replacement:
                break
        else:
            raise ValueError(f'{name}: cannot find distinct payload from the other server')
        with TemporaryDirectory() as temporary:
            copy = shutil.copytree(original, Path(temporary) / original.name)
            check(verify_recording(copy)['passed'], 'Pristine copy failed validation')
            shutil.copyfile(donor, copy / relative)
            report = verify_recording(copy)
            check(not report['passed'] and report['last_verified_frame'] == frame - 1
                  and f'{relative} at frame {frame}: source SHA-256 mismatch' in report['error'],
                  f'{name}: cross-instance replacement escaped detection')
            results[name] = dict(detected=True, target_port=port, donor_port=other_port,
                                 target_job=target['job_id'], donor_job=other['job_id'], frame=frame,
                                 original_sha256=expected, donor_sha256=replacement, error=report['error'])
    return results


def audit(root):
    timing = read(root / 'timing.json')
    mode, elapsed = timing['mode'], timing['elapsed_seconds']
    check(mode in ('single', 'probe', 'parallel') and elapsed > 0, 'Invalid benchmark timing')
    original, batch = Path(timing['original']), root / 'batch'
    source, plan = read_plan(original), read_plan(batch)
    check(source['plan_sha256'] == timing['original_plan_sha256'] and len(source['jobs']) == 100,
          'Wrong original S2 plan')
    requests = source['jobs']
    if mode == 'probe':
        requests = [requests[start + n] for start in range(0, 100, 25) for n in range(2)]
    state, publication = read(batch / 'batch_state.json'), read(batch / 'batch_acceptance.json')
    check(state['status'] == 'complete' and state['plan_sha256'] == plan['plan_sha256'], 'Incomplete batch')
    check(plan.get('pool', {}).get('instances') == state.get('instances'), 'Pool differs from the frozen plan')
    for stage in ('resume' if mode == 'parallel' else 'initial', 'replay', 'verify'):
        check(read(root / f'{stage}.result.json')['exit_code'] == 0, f'{stage} did not succeed')
    current = inventory(batch)
    check(current == read(root / 'before_replay.json'), 'Terminal replay changed the attempt inventory')
    report = read(root / 'verify.log')
    check(report['passed'] and report == verify_batch(batch), 'Fresh frame verification disagrees with verify.log')
    segments = publication['segments']
    check(discover_recordings(batch) == [batch / s['recording'] for s in segments],
          'Preview or label discovery includes a rejected or missing take')
    launchers = servers(root, mode, state, publication)
    fault = read(root / 'server_fault.json') if mode == 'parallel' else {}
    events, cells, attempts, names, identities = [], Counter(), set(), set(), set()
    for index, (request, spec, job, segment, result) in enumerate(zip(
            requests, plan['jobs'], state['jobs'], segments, report['segments'], strict=True), 1):
        key = f'job-{index:06d}'
        path = original / request['config']
        expected = yaml.safe_load(path.read_bytes())['recording']
        check(key == spec['job_id'] == job['job_id'] == segment['job_id'] == result['job_id']
              and spec['source'] == str(path) and request['config_sha256'] == spec['config_sha256']
              == segment['config_sha256'] == result['config_sha256'], f'{key}: wrong job or YAML')
        check(expected['map'] == result['map'] and expected['weather'] == result['weather']
              and expected['seed'] == result['seed'] and result['frame_rate'] == 20
              and result['verified_frame_groups'] == spec['frames'] == FRAMES
              and result['sensor_observations'] == {'ego_vehicle/rgb_front': FRAMES, 'ego_vehicle/lidar': FRAMES}
              and result['client_version'] == result['server_version'] == '1.0', f'{key}: unexpected data')
        cells[f"{result['map']}/{result['weather']}"] += 1
        final = job['attempts'][-1]
        check(job['status'] == final['status'] == 'complete'
              and final['recording'] == job['recording'] == segment['recording']
              and len(job['attempts']) == segment['attempt'] == (2 if fault.get('job_id') == key else 1),
              f'{key}: wrong take published or unexpected retry')
        if mode != 'single':
            check(result['source_frame_groups'] == FRAMES and result['source_files_verified'] == 2 * FRAMES
                  and result['capture_endpoint'] == final['capture_endpoint'], f'{key}: missing source evidence')
        for number, att in enumerate(job['attempts'], 1):
            events.append(check_attempt(batch, spec, att, number, plan, state))
            attempts.add(att['output'])
            names.add(att['recording'])
            info = (batch / att['recording']).stat()
            identities.add((info.st_dev, info.st_ino))
            if att != final:
                check(att == fault['failed_attempt'] and att['retryable'] and att['exit_code'] not in (0, None),
                      f'{key}: retry not caused by instance failure')
    count, groups = len(requests), len(requests) * FRAMES
    check(cells == {f'{m}/{w}': count // 4 for m, w in CELLS}, 'Uneven map/weather distribution')
    check(attempts == set(current['attempts']) and names == set(current['recordings'])
          and len(identities) == len(events) == count + int(bool(fault)), 'Untracked or reused recording')
    check(report['verified_frame_groups'] == groups and report['decoded'] ==
          {'sensor.camera.rgb': groups, 'sensor.lidar.ray_cast': groups}, 'Missing or duplicate observations')
    first = sum(job['attempts'][0]['status'] == 'complete' for job in state['jobs'])
    unique = len({s['config_sha256'] for s in segments})
    check(unique == (4 if mode == 'probe' else 96), 'Unexpected number of distinct requests')
    summary = dict(passed=True, mode=mode, jobs=count, attempts=len(events), cells=dict(cells),
                   first_pass=first, final_pass=count, first_pass_rate=first / count, final_pass_rate=1.0,
                   unique_yaml=unique, missing_jobs=0, tick_log_frames=groups,
                   duplicate_publications=0, new_replay_attempts=0, new_replay_recordings=0,
                   verified_frame_groups=groups, decoded=report['decoded'], elapsed_seconds=elapsed,
                   jobs_per_hour=count * 3600 / elapsed, groups_per_hour=groups * 3600 / elapsed,
                   **timeline(events, mode != 'single'))
    if mode == 'parallel':
        summary.update(recovery(root, state, current, events, fault, launchers))
    if mode != 'single':
        check(report['source_frame_groups'] == groups and report['source_files_verified'] == 2 * groups,
              'Incomplete batch source evidence')
        summary.update(source_frame_groups=groups, source_files_verified=2 * groups, cross_instance_mismatches=0,
                       negative_controls=negative_controls(batch, segments))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    root = parser.parse_args().directory.resolve()
    result = audit(root)
    atomic_json(root / 'result.json', result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
