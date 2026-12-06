"""Decode a three-frame default-profile take using only its published catalog and indices."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.recording_index import LabelFrames, sensor_catalog
from tests.sensor_acceptance_cameras import validate_camera
from tests.sensor_acceptance_nonvisual import validate_nonvisual
from tests.validate_sensor_recording import check


def audit(directory):
    root = directory.resolve()
    manifest = json.loads((root / 'dataset_info.json').read_text())
    catalog = sensor_catalog(root)
    check(manifest['status'] == 'complete' and manifest['client_version'] == manifest['server_version'] == '1.0',
          'Expected a complete CARLA 1.0 run')
    check(len(catalog) == 6 and set(catalog) == set(manifest['actors']), 'Expected 6 indexed sensor rigs')
    check(len(manifest['sensors']) == sum(map(len, catalog.values())) == 7, 'Expected 7 distinct streams')
    types = Counter(kind for streams in catalog.values() for kind in streams.values())
    check(types == {'sensor.camera.rgb': 6, 'sensor.lidar.ray_cast': 1}, f'Unexpected default rig types: {types}')
    measurements = {}
    max_delta = 0.0
    for parent, streams in catalog.items():
        reader = LabelFrames(root, parent, list(streams))
        clock = list(reader.clock)
        check(len(clock) == 3 and clock == list(range(clock[0], clock[0] + 3)), f'{parent}: expected 3 consecutive frames')
        for name, kind in streams.items():
            folder = reader.directories[name]
            meta = json.loads((folder / 'sensor_metadata.json').read_text())
            check((meta['sensor_id'], meta['parent_actor'], meta['sensor_type']) == (name, parent, kind),
                  f'{parent}/{name}: sensor identity mismatch')
            samples = []
            for frame in clock:
                observation = reader.read(frame)
                pose = observation['poses'][name]
                delta = abs(float(pose['timestamp']) - observation['timestamp'])
                max_delta = max(max_delta, delta)
                check(delta <= 1e-6 and all(math.isfinite(float(pose[k]))
                      for k in ('x', 'y', 'z', 'roll', 'pitch', 'yaw')), f'{parent}/{name}/{frame}: invalid pose')
                row = reader.index[frame]
                if kind == 'sensor.camera.rgb':
                    validate_camera(kind, folder, row, name)
                else:
                    validate_nonvisual(kind, folder, row, name)
                    check(int(row[f'{name}_points_count']) > 0, f'{parent}/{name}/{frame}: empty point cloud')
                samples.append(str(observation['files'][name].relative_to(root)))
            measurements[f'{parent}/{name}'] = samples
    counts = {stream: len(samples) for stream, samples in measurements.items()}
    check(counts == manifest['sensor_observations'], 'Observed streams differ from the manifest counters')
    return dict(passed=True, recording=str(root), actors=list(catalog), streams=len(measurements),
                observations=sum(counts.values()), frames=clock, max_pose_time_error_s=max_delta,
                background_vehicles=manifest['background_vehicles'], files=measurements)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.recording), indent=2))
