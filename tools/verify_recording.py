"""Verify a CARLA 1.0 recording or published batch offline and emit a JSON report on stdout."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.config_manager import traffic_seed
from core.geometry import Rotation
from core.recording_index import inside
from core.recording_reader import RecordingReader
from tests.sensor_acceptance_cameras import CAMERA_TYPES, validate_camera
from tests.sensor_acceptance_nonvisual import validate_nonvisual
from tests.validate_sensor_recording import check, compare_attribute


def _sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _invalid_constant(value):
    raise ValueError(f'Non-finite manifest value: {value}')


def _pose(row):
    axes = Rotation(**{key: float(row[key]) for key in ('roll', 'pitch', 'yaw')})
    return axes.get_rotation_matrix(), np.array([float(row[axis]) for axis in 'xyz'])


def _verify_plan(run, report):
    meta, config = run.manifest, run.config
    overrides = meta.get('config_overrides', {})
    check(not overrides or (meta['config_source'] == 'profile' and set(overrides) == {'recording.map'}),
          f'Unexpected recording overrides {overrides}')
    if overrides:
        report['warnings'].append(f'Profile map override: {overrides["recording.map"]}')
    check(math.isclose(meta['frame_rate'] * config['world_settings']['fixed_delta_seconds'], 1),
          'Frame rate differs from request')
    check(meta['weather'] == config['recording'].get('weather', 'default'), 'Weather differs from request')
    check(set(run.sensors) == set(meta['actors']), 'Missing or unexpected actors')
    vehicle_ids, mounts = {}, {}
    for actor in config['actors']:
        parent = actor['name']
        if actor['type'].startswith('vehicle.'):
            vehicle_ids[parent] = run.actor_metadata(parent)['carla_actor_id']
        elif 'index_checkpoint' in meta or (run.root / parent / 'infrastructure_metadata.json').exists():
            run.actor_metadata(parent)
        else:
            # Early CARLA 1.0 captures did not persist the virtual RSU metadata.
            report['warnings'].append(f'{parent}: no RSU metadata in pre-checkpoint recording')
        for spec in actor.get('sensors', []):
            name = spec['name']
            key = f'{parent}/{name}'
            calibration = run.calibration(parent, name)
            relative = calibration.get('transform', {}).get('relative_to_parent')
            if parent in vehicle_ids and relative is not None:
                mounts[parent, name] = _pose(relative)
            attrs = calibration.get('carla_blueprint', {}).get('attributes', calibration.get('attributes', {}))
            for field, value in spec.items():
                if field not in ('name', 'type', 'spawn_point'):
                    check(field in attrs and compare_attribute(value, attrs[field]),
                          f'{key}: expected {field}={value!r}, got {attrs.get(field)!r}')
            report['sensor_types'][key] = spec['type']
            report['sensor_observations'][key] = 0
    check(len(vehicle_ids) == len(set(vehicle_ids.values())), 'Duplicate vehicle ID')
    check(len(report['sensor_types']) == len(meta['sensors']), 'Unexpected sensors')
    background = config.get('other_vehicles', {})
    requested = background.get('count', 0) + len(background.get('spawn_points', []))
    for field, expected in [('vehicles', len(vehicle_ids)), ('background_vehicles', requested)]:
        counts = meta[field]
        check(all(type(counts[k]) is int and counts[k] == expected for k in ('requested', 'spawned')),
              f'{field}: request expects {expected}, manifest reports {counts}')
    return vehicle_ids, mounts


def _index(stack, path):
    # Preserve the raw index fields required by the decoders (e.g. PLY point count).
    # Consume only the rows requested by RecordingReader, never a torn UTF-8 suffix.
    stream = stack.enter_context(path.open('rb'))
    return csv.DictReader((line.decode('utf-8') for line in stream), strict=True)


def _decode(group, parent, rig, row, report):
    for name, observation in group.observations.items():
        key = f'{parent}/{name}'
        kind = report['sensor_types'][key]
        try:
            if kind in CAMERA_TYPES:
                validate_camera(kind, rig / name, row, name)
            else:
                validate_nonvisual(kind, rig / name, row, name, aggregate=observation.data)
        except Exception as exc:
            raise ValueError(f'{key} at frame {group.frame}: {exc}') from exc
        report['sensor_observations'][key] += 1


def _pedestrians(run, stack):
    plan = run.config.get('pedestrians')
    if not plan:
        check(not run.manifest.get('pedestrians'), 'Unexpected pedestrians in manifest')
        return {}, None
    expected = {c['name']: c['blueprint'] for c in plan['crossings']}
    meta = run.manifest.get('pedestrians', {})
    actors = meta.get('actors', {})
    check(meta.get('requested') == len(expected) and meta.get('trajectory_file') == 'pedestrian_tracks.csv'
          and {name: actor['blueprint'] for name, actor in actors.items()} == expected,
          'Pedestrian manifest differs from request')
    ids = {name: actor['actor_id'] for name, actor in actors.items()}
    check(len(set(ids.values())) == len(ids), 'Duplicate pedestrian actor ID')
    return ids, _index(stack, inside(run.root, meta['trajectory_file']))


def _check_tracks(ids, tracks, group):
    people = {o.carla_id: o for o in group.objects if o.label_type == 'pedestrian'}
    remaining = set(ids)
    for _ in ids:
        row = next(tracks, None)
        label = f'Pedestrian track at frame {group.frame}'
        check(row and row['name'] in remaining, f'{label}: missing, unexpected or duplicate walker')
        name = row['name']
        remaining.remove(name)
        actor_id = ids[name]
        check(int(row['frame']) == group.frame and int(row['actor_id']) == actor_id and actor_id in people
              and abs(float(row['timestamp']) - group.timestamp) <= 1e-6, f'{label}: {name} ID or clock mismatch')
        pose = people[actor_id].transform
        rotation, location = _pose(row)
        check(math.dist(location, pose.location.get_vector().ravel()) < .001 and
              np.max(np.abs(rotation - pose.rotation.get_rotation_matrix())) < 1e-4,
              f'{label}: {name} pose differs from world')


def _scan(run, report, vehicle_ids, mounts):
    # Advance every rig together. A group only counts once all streams decode.
    with ExitStack() as stack:
        master = _index(stack, run.root / 'master_index.csv')
        ids, tracks = _pedestrians(run, stack)
        report['pedestrian_ids'] = ids
        streams, indices = [], {}
        rigs = run.sensors or {None: {}}
        for parent, sensors in rigs.items():
            frames = run.frames(parent, world=not streams)
            streams.append(stack.enter_context(closing(frames)))
            if sensors:
                indices[parent] = _index(stack, inside(run.root, f'{parent}/sensor_index.csv'))
        for groups in zip(*streams, strict=True):
            frame = groups[0].frame
            if tracks is not None:
                _check_tracks(ids, tracks, groups[0])
            vehicles = {o.carla_id: o for o in groups[0].objects if o.label_type == 'vehicle'}
            if frame == run.first_frame:
                # Static map vehicles may also have labels, so this is a lower bound.
                minimum = len(vehicle_ids) + run.manifest['background_vehicles']['spawned']
                check(len(vehicles) >= minimum, f'World has fewer than {minimum} vehicles at frame {frame}')
            row = next(master)
            for parent, group in zip(rigs, groups, strict=True):
                if parent is None:
                    continue
                check(group.frame == frame and row.get(f'has_{parent}') == 'True',
                      f'{parent}: missing from master index at frame {frame}')
                if parent in vehicle_ids:
                    obj = vehicles.get(vehicle_ids[parent])
                    check(obj is not None, f'{parent}: missing from world at frame {frame}')
                    axes, xyz = _pose(group.vehicle_status)
                    check(math.dist(xyz, obj.transform.location.get_vector().ravel()) < .001 and
                          np.max(np.abs(axes - obj.transform.rotation.get_rotation_matrix())) < 1e-4,
                          f'{parent}: world and vehicle poses differ at frame {frame}')
                    for sensor, obs in group.observations.items():
                        if (parent, sensor) in mounts:
                            rotation, offset = mounts[parent, sensor]
                            observed, location = _pose(obs.pose)
                            # Allow mm-level float32 quantization on large maps such as Town12.
                            check(np.linalg.norm(location - xyz - axes @ offset) < .005 and
                                  np.max(np.abs(observed - axes @ rotation)) < 1e-4,
                                  f'{parent}/{sensor}: inconsistent sensor mount at frame {frame}')
                if group.observations:
                    entry = next(indices[parent])
                    check(int(entry['frame']) == frame, f'{parent}: wrong index at frame {frame}')
                    _decode(group, parent, run.root / parent, entry, report)
            report['verified_frame_groups'] += 1
            report['last_verified_frame'] = frame
        if tracks is not None and run.manifest['status'] == 'complete':
            check(next(tracks, None) is None, 'Unexpected pedestrian records after final frame')
    check(report['verified_frame_groups'] == run.count, 'Incorrect number of decoded groups')
    check(report['sensor_observations'] == run.manifest['sensor_observations'],
          'Decoded observation counts differ from manifest')


def verify_recording(directory, config=None):
    """Return recorded status separately from the result of checking actual files."""
    root = Path(directory).resolve()
    report = dict(passed=False, recording=str(root), status=None, error=None, warnings=[],
                  verified_frame_groups=0, last_verified_frame=None, sensor_types={}, sensor_observations={})
    try:
        meta = json.loads((root / 'dataset_info.json').read_bytes(), parse_constant=_invalid_constant)
        report.update({field: meta.get(field) for field in (
            'run_id', 'status', 'failure_reason', 'map', 'weather', 'config_sha256', 'config_source',
            'tool_commit', 'tool_worktree_dirty', 'client_version', 'server_version', 'requested_world_steps',
            'frame_rate', 'frame_step', 'vehicles', 'background_vehicles', 'complete_frame_groups',
            'last_complete_frame')})
        report['requested_frame_groups'] = len(range(0, meta['requested_world_steps'], meta['frame_step']))
        archive = inside(root, 'capture.yaml')
        check(meta['config_file'] == 'capture.yaml' and _sha256(archive) == meta['config_sha256'],
              f'{archive}: archived configuration hash mismatch')
        if config is not None:
            check(_sha256(Path(config)) == meta['config_sha256'], f'{config}: requested YAML hash mismatch')
        check(meta['status'] in ('complete', 'partial', 'running') and meta['complete_frame_groups'] > 0,
              f"Recording is {meta['status']!r}, no verifiable recording")
        run = RecordingReader(root, allow_partial=True)
        check(meta == run.manifest, 'Recording changed during verification, retry after the recorder exits')
        report['first_complete_frame'] = run.first_frame
        report['seed'] = meta.get('traffic_seed', run.config['recording'].get('seed'))
        if 'traffic_seed' in meta:
            check(type(meta['traffic_seed']) is int and meta['traffic_seed'] == traffic_seed(run.config),
                  'Recorded traffic seed differs from request')
        if report['seed'] is None and meta['background_vehicles']['requested']:
            report['warnings'].append('No fixed background vehicle seed in this recording')
        vehicles, mounts = _verify_plan(run, report)
        _scan(run, report, vehicles, mounts)
        check(meta['status'] == 'complete', f"Recording is {meta['status']!r}, verified committed prefix only")
        report['passed'] = True
    except Exception as exc:
        report['error'] = str(exc) or type(exc).__name__
    return report


def verify_batch(directory, workers=1):
    """Check exactly the published takes. Other attempts may coexist in the batch tree."""
    root = Path(directory).resolve()
    report = dict(batch=str(root), passed=False, error=None, segments=[], verified_frame_groups=0,
                  decoded=Counter())
    try:
        plan = json.loads((root / 'batch_acceptance.json').read_bytes(), parse_constant=_invalid_constant)
        check(plan['status'] == 'passed' and plan['segments'], 'Expected a published, nonempty batch')
        runs = [inside(root, entry['recording']) for entry in plan['segments']]
        check(len(set(runs)) == len(runs), 'Duplicate recording in batch')
        with ExitStack() as stack:
            if workers == 1:
                results = map(verify_recording, runs)
            else:
                pool = stack.enter_context(ProcessPoolExecutor(max_workers=min(workers, len(runs))))
                results = pool.map(verify_recording, runs)
            for spec, result in zip(plan['segments'], results, strict=True):
                report['segments'].append(result)
                if not result['passed']:
                    continue
                decoded = Counter()
                for key, count in result['sensor_observations'].items():
                    decoded[result['sensor_types'][key]] += count
                actual = dict(config_sha256=result['config_sha256'], frames=result['verified_frame_groups'],
                              first_frame=result['first_complete_frame'], last_frame=result['last_verified_frame'],
                              seed=result['seed'], decoded=decoded)
                mismatch = [field for field, value in actual.items() if spec.get(field) != value]
                if mismatch:
                    result.update(passed=False, error=f"Batch mismatch in {', '.join(mismatch)}")
                    continue
                report['verified_frame_groups'] += actual['frames']
                report['decoded'].update(decoded)
        check(all(item['passed'] for item in report['segments']), 'One or more batch segments failed')
        check(report['verified_frame_groups'] == plan['total_frames'], 'Batch total_frames mismatch')
        report['passed'] = True
    except Exception as exc:
        report['error'] = str(exc) or type(exc).__name__
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--config', type=Path, help='Also require an exact SHA-256 match with this request YAML')
    mode.add_argument('--batch', action='store_true', help='Check published segments against batch_acceptance.json')
    parser.add_argument('--workers', type=int, default=1, help='Parallel decoders for --batch (default 1)')
    args = parser.parse_args(argv)
    if args.workers < 1 or (not args.batch and args.workers != 1):
        parser.error('--workers must be positive and requires --batch')
    report = verify_batch(args.recording, args.workers) if args.batch else verify_recording(args.recording, args.config)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
