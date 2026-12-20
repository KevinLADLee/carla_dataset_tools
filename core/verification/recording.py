"""Check one CARLA 1.0 recording against its request, indices and world state."""
from contextlib import ExitStack, closing
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from config.config_manager import traffic_seed
from core.frame_sources import SOURCE_INDEX, check_source, frame_source, source_summary
from core.geometry import Rotation
from core.recording_index import inside
from core.recording_reader import RecordingReader, index_rows
from .cameras import CAMERA_TYPES, validate_camera
from .checks import check, compare_attribute, invalid_constant
from .nonvisual import validate_nonvisual


def _sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _pose(row, label):
    try:
        axes = Rotation(**{key: float(row[key]) for key in ('roll', 'pitch', 'yaw')})
        return axes.get_rotation_matrix(), np.array([float(row[axis]) for axis in 'xyz'])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f'{label}: invalid pose ({exc})') from exc


def _world_pose(row, obj, label):
    rotation, location = _pose(row, label)
    pose = obj.transform
    check(math.dist(location, pose.location.get_vector().ravel()) < .001 and
          np.max(np.abs(rotation - pose.rotation.get_rotation_matrix())) < 1e-4,
          f'{label}: pose differs from world')
    return rotation, location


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
                mounts[parent, name] = _pose(relative, f'{key} mount')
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


def validate_observation(kind, folder, row, name, *, aggregate=None):
    """Validate a single indexed sensor payload and its optional shared CSV row."""
    if kind in CAMERA_TYPES:
        validate_camera(kind, folder, row, name)
    else:
        validate_nonvisual(kind, folder, row, name, aggregate=aggregate)


def _decode(frame, parent, rig, actor, report):
    for name, observation in actor.observations.items():
        key = f'{parent}/{name}'
        kind = report['sensor_types'][key]
        try:
            validate_observation(kind, rig / name, actor.sensor_index, name, aggregate=observation.data)
        except Exception as exc:
            raise ValueError(f'{key} at frame {frame}: {exc}') from exc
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
    return ids, index_rows(stack, inside(run.root, meta['trajectory_file']))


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
        _world_pose(row, people[actor_id], f'{label}: {name}')


def _check_vehicle(parent, actor, frame, obj, mounts):
    check(obj is not None, f'{parent}: missing from world at frame {frame}')
    axes, xyz = _world_pose(actor.vehicle_status, obj, f'{parent} at frame {frame}')
    for sensor, obs in actor.observations.items():
        if (parent, sensor) not in mounts:
            continue
        label = f'{parent}/{sensor} at frame {frame}'
        rotation, offset = mounts[parent, sensor]
        observed, location = _pose(obs.pose, label)
        # Allow mm-level float32 quantization on large maps such as Town12.
        check(np.linalg.norm(location - xyz - axes @ offset) < .005 and
              np.max(np.abs(observed - axes @ rotation)) < 1e-4,
              f'{label}: inconsistent sensor mount')


def _scan(run, report, vehicle_ids, mounts):
    # Advance every rig together. A group only counts once all streams decode.
    with ExitStack() as stack:
        sources = None
        if 'capture_endpoint' in run.manifest:
            sources = index_rows(stack, inside(run.root, SOURCE_INDEX))
            report.update(source_frame_groups=0, source_files_verified=0)
        ids, tracks = _pedestrians(run, stack)
        report['pedestrian_ids'] = ids
        groups = stack.enter_context(closing(run.frame_groups()))
        for group in groups:
            frame = group.frame
            if sources is not None:
                files = [path for actor in group.actors.values() for obs in actor.observations.values()
                         for path in (obs.path, obs.raw_path) if path is not None]
                expected = frame_source(run.root, run.manifest, frame, group.timestamp, files)
                check_source(next(sources, None), expected)
                report['source_frame_groups'] += 1
                report['source_files_verified'] += len(json.loads(expected['sensor_sha256']))
            if tracks is not None:
                _check_tracks(ids, tracks, group)
            vehicles = {o.carla_id: o for o in group.objects if o.label_type == 'vehicle'}
            if frame == run.first_frame:
                # Static map vehicles may also have labels, so this is a lower bound.
                minimum = len(vehicle_ids) + run.manifest['background_vehicles']['spawned']
                check(len(vehicles) >= minimum, f'World has fewer than {minimum} vehicles at frame {frame}')
            for parent, actor in group.actors.items():
                check(group.master.get(f'has_{parent}') == 'True',
                      f'{parent}: missing from master index at frame {frame}')
                if parent in vehicle_ids:
                    _check_vehicle(parent, actor, frame, vehicles.get(vehicle_ids[parent]), mounts)
                _decode(frame, parent, run.root / parent, actor, report)
            report['verified_frame_groups'] += 1
            report['last_verified_frame'] = frame
        if tracks is not None and run.manifest['status'] == 'complete':
            check(next(tracks, None) is None, 'Unexpected pedestrian records after final frame')
        if sources is not None and run.manifest['status'] == 'complete':
            check(next(sources, None) is None, 'Unexpected source records after final frame')
    check(report['verified_frame_groups'] == run.count, 'Incorrect number of decoded groups')
    check(report['sensor_observations'] == run.manifest['sensor_observations'],
          'Decoded observation counts differ from manifest')


def verify_recording(directory, config=None):
    """Return recorded status separately from the result of checking actual files."""
    root = Path(directory).resolve()
    report = dict(passed=False, recording=str(root), status=None, error=None, warnings=[],
                  verified_frame_groups=0, last_verified_frame=None, sensor_types={}, sensor_observations={})
    try:
        meta = json.loads((root / 'dataset_info.json').read_bytes(), parse_constant=invalid_constant)
        if 'capture_endpoint' in meta:
            report['capture_endpoint'] = meta['capture_endpoint']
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
        report.update(source_summary(meta))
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
