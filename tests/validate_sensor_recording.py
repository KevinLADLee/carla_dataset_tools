"""Validate every configured sensor against the actual files of a synchronous recording."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.config_manager import ConfigManager, ConfigValidationError
from core.index_checkpoint import verify_checkpoint
from tests.sensor_acceptance_cameras import CAMERA_TYPES, validate_camera
from tests.sensor_acceptance_nonvisual import NONVISUAL_TYPES, validate_nonvisual

AGGREGATE_TABLES = {'sensor.other.imu': 'imu_data.csv', 'sensor.other.gnss': 'gnss_data.csv',
                    'sensor.other.v2x': 'v2x_summary.csv', 'sensor.other.v2x_custom': 'v2x_custom_summary.csv'}


def csv_rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def frame_keys(rows, path):
    frames, times = [], []
    for row in rows:
        frames.append(int(row['frame']))
        times.append(float(row['timestamp']))
    check(all(math.isfinite(value) for value in times), f'{path}: non-finite timestamp')
    return frames, times


def aligned_rows(path, frames, times):
    rows = csv_rows(path)
    actual_frames, actual_times = frame_keys(rows, path)
    check(frames == actual_frames, f'{path}: expected the same ordered frames as master_index.csv')
    for frame, expected, actual in zip(frames, times, actual_times):
        check(abs(actual - expected) <= 1e-6, f'{path}: frame {frame}, timestamp {actual} != {expected}')
    return rows


def compare_attribute(expected, actual):
    if isinstance(expected, bool):
        return str(actual).lower() == str(expected).lower()
    if isinstance(expected, (int, float)):
        return math.isclose(float(actual), expected, rel_tol=1e-5, abs_tol=1e-6)
    return str(actual) == str(expected)


def validate_recording(directory, config):
    """Return the number of decoded sensor observations by blueprint, or raise on the first defect."""
    directory = Path(directory)
    manifest = json.loads((directory / 'dataset_info.json').read_text())
    check(ConfigManager.VALID_SENSOR_TYPES == CAMERA_TYPES | NONVISUAL_TYPES,
          'Update acceptance checks when registering a new sensor writer')
    check(manifest.get('status') == 'complete' and manifest.get('failure_reason') is None,
          f'{directory}: incomplete run ({manifest.get("status")}, {manifest.get("failure_reason")})')
    if 'index_checkpoint' in manifest:
        verify_checkpoint(directory, manifest)
    check(manifest.get('client_version') == manifest.get('server_version') == '1.0',
          f'{directory}: expected CARLA 1.0 client and server')
    archived = directory / 'capture.yaml'
    check(manifest.get('config_file') == archived.name and
          hashlib.sha256(archived.read_bytes()).hexdigest() == manifest.get('config_sha256'),
          f'{archived}: configuration hash mismatch')
    recording = config['recording'].copy()
    check(config['world_settings']['synchronous_mode'] is True,
          f'{directory}: this acceptance procedure requires a synchronous recording')
    overrides = manifest.get('config_overrides', {})
    if overrides:
        check(manifest.get('config_source') == 'profile' and set(overrides) == {'recording.map'},
              f'{directory}: unexpected configuration overrides {overrides}')
        recording['map'] = overrides['recording.map']
    check(manifest['map'] == recording['map'], f'{directory}: recorded map differs from the request')
    if 'weather' in recording:
        check(manifest['weather'] == recording['weather'], f'{directory}: weather differs from the request')
    master_file = directory / 'master_index.csv'
    master = csv_rows(master_file)
    frames, times = frame_keys(master, master_file)
    step = recording['frame_step']
    expected_rows = len(range(0, recording['frame_total'], step))
    check(len(master) == manifest['total_frames'] == manifest['complete_frame_groups'] == expected_rows and bool(master),
          f'{directory}: expected {expected_rows} complete frames, found {len(master)}')
    check(manifest['last_complete_frame'] == frames[-1], f'{directory}: incorrect last complete frame')
    check(manifest['requested_world_steps'] == recording['frame_total'] and manifest['frame_step'] == step,
          f'{directory}: inconsistent sampling plan')
    background = config.get('other_vehicles', {})
    for field, requested in [('vehicles', sum(a['type'].startswith('vehicle.') for a in config['actors'])),
                             ('background_vehicles', len(background.get('spawn_points', [])) + background.get('count', 0))]:
        check(manifest[field]['requested'] == requested, f'{field}: requested count mismatch')
        spawned = manifest[field]['spawned']
        check(type(spawned) is int and 0 <= spawned <= requested, f'{field}: invalid spawned count')
        if field == 'vehicles' or manifest.get('config_source') == 'file':
            check(spawned == requested, f'{field}: spawned {spawned}, requested {requested}')
    interval = config['world_settings']['fixed_delta_seconds'] * step
    for i in range(1, len(frames)):
        check(frames[i] - frames[i-1] == step and abs(times[i] - times[i-1] - interval) <= 1e-5,
              f'{master_file}: invalid frame or simulation-time interval before frame {frames[i]}')
    counts = Counter()
    matched = set()
    observations = {}
    for actor in config['actors']:
        parent = actor['name']
        rig = directory / parent
        check(manifest['actors'][parent]['type'] == actor['type'], f'{parent}: actor type mismatch')
        if actor['type'].startswith('vehicle.'):
            aligned_rows(rig / 'vehicle_status.csv', frames, times)
            check(all(row.get('has_' + parent) == 'True' for row in master), f'{parent}: missing in master index')
        sensors = actor.get('sensors', [])
        if not sensors:
            continue
        index = aligned_rows(rig / 'sensor_index.csv', frames, times)
        for sensor in sensors:
            name, kind = sensor['name'], sensor['type']
            folder = rig / name
            key = f'{parent}/{name}' if f'{parent}/{name}' in manifest['sensors'] else name
            entry = manifest['sensors'][key]
            check((entry['parent'], entry['type']) == (parent, kind), f'{folder}: manifest identity mismatch')
            matched.add(key)
            poses = aligned_rows(folder / 'poses.csv', frames, times)
            if kind in AGGREGATE_TABLES:
                aligned_rows(folder / AGGREGATE_TABLES[kind], frames, times)
            metadata = json.loads((folder / 'sensor_metadata.json').read_text())
            check(metadata['sensor_type'] == kind and metadata['sensor_id'] == name
                  and metadata.get('parent_actor', parent) == parent, f'{folder}: metadata identity mismatch')
            attrs = metadata.get('carla_blueprint', {}).get('attributes', metadata.get('attributes', {}))
            explicit = {k: v for k, v in sensor.items() if k not in ('name', 'type', 'spawn_point')}
            for attr, requested in explicit.items():
                check(attr in attrs and compare_attribute(requested, attrs[attr]),
                      f'{folder}: blueprint {attr} expected {requested!r}, got {attrs.get(attr)!r}')
            validate = validate_camera if kind in CAMERA_TYPES else validate_nonvisual
            for row, pose in zip(index, poses, strict=True):
                frame = int(row['frame'])
                try:
                    check(all(math.isfinite(float(pose[k])) for k in ('x', 'y', 'z', 'roll', 'pitch', 'yaw')),
                          'non-finite pose')
                    for field in (f'{name}_file', f'{name}_raw_file'):
                        if field not in row and field.endswith('_raw_file'):
                            continue
                        relative = Path(row[field])
                        path = folder / relative
                        check(not relative.is_absolute() and '..' not in relative.parts and path.is_file(),
                              f'invalid indexed file {relative}')
                        if path.stem.isdecimal():
                            check(int(path.stem) == frame, f'indexed file {relative} belongs to another frame')
                    validate(kind, folder, row, name)
                except Exception as exc:
                    raise ValueError(f'{parent}/{name} ({kind}), frame {frame}: {exc}') from exc
                counts[kind] += 1
            observations[f'{parent}/{name}'] = len(index)
    check(matched == set(manifest['sensors']), f'{directory}: unexpected sensor entries in manifest')
    check(observations == manifest['sensor_observations'], f'{directory}: sensor observation counts differ')
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--config', type=Path, help='Requested YAML (default: capture.yaml in the recording)')
    args = parser.parse_args()
    try:
        path = args.config or args.recording / 'capture.yaml'
        config = ConfigManager().load_recording(args.recording)
        metadata = json.loads((args.recording / 'dataset_info.json').read_text())
        if metadata.get('config_sha256'):
            check(hashlib.sha256(path.read_bytes()).hexdigest() == metadata['config_sha256'],
                  f'{path}: supplied YAML differs from the recorded request')
        counts = validate_recording(args.recording, config)
    except (ConfigValidationError, ValueError, KeyError, OSError) as exc:
        parser.exit(1, f'FAIL: {exc}\n')
    print(json.dumps({'recording': str(args.recording), 'validated_observations': counts}, indent=2))


if __name__ == '__main__':
    main()
