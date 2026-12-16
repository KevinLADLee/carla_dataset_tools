"""Live CARLA 1.0 regression for mixed-rate capture, file routes and a rotated RSU."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import carla
import numpy as np
import yaml

from smoke_sensor_profiles import ROOT, pose_matrix, run_recording
from config.config_manager import ConfigManager
from core.types import WorldLabels
from tests.validate_sensor_recording import aligned_rows, csv_rows, frame_keys, validate_recording


def make_config():
    config = yaml.safe_load((ROOT / 'config/profiles/simple.yaml').read_text())
    config.pop('sensor_templates', None)
    config['recording'].update(map='Town02_Opt', frame_total=97, frame_step=12, seed=17)
    config['world_settings']['vehicle_stabilization'] = {'init_tick_num': 3}
    config['other_vehicles'] = {'count': 0}
    route = 'Town02_example_route.yaml'
    ego = config['actors'][0]
    ego.update(spawn_point=63, route=dict(from_file=route, mode='strict', speed_kmh=12.0))
    rgb, lidar = ego['sensors']
    rgb.update(image_size_x=320, image_size_y=240, sensor_tick=0.1)
    lidar.update(sensor_tick=0.15)
    ego['sensors'].append(dict(type='sensor.other.gnss', name='gps', sensor_tick=0.2, spawn_point=dict(z=2.0)))
    config['actors'].append(dict(type='vehicle.dodgecop.charger', name='autopilot', spawn_point=80,
                                 route=dict(from_file=route, mode='disabled'), sensors=[]))
    config['actors'].append(dict(
        type='infrastructure', name='rotated_rsu',
        spawn_point=dict(x=63.34, y=-189.8, z=6.0, yaw=-18.0, roll=3.0, pitch=9.0),
        sensors=[dict(name='survey', type='sensor.camera.rgb', image_size_x=320, image_size_y=240,
                      spawn_point=dict(x=0.8, y=0.3, z=0.2, pitch=11.0, yaw=-4.0, roll=3.0))]))
    return config


def native_matrix(point):
    location = carla.Location(point['x'], -point['y'], point['z'])
    rotation = carla.Rotation(roll=point['roll'], pitch=-point['pitch'], yaw=-point['yaw'])
    return np.asarray(carla.Transform(location, rotation).get_matrix())


def verify(directory):
    config = ConfigManager().load_recording(directory)
    counts = validate_recording(directory, config)
    assert counts == {'sensor.camera.rgb': 18, 'sensor.lidar.ray_cast': 9, 'sensor.other.gnss': 9}, counts
    master = directory / 'master_index.csv'
    frames, times = frame_keys(csv_rows(master), master)
    assert len(frames) == 9 and frames[-1] - frames[0] == 96
    world = directory / 'others.world_0'
    aligned_rows(world / 'objects_index.csv', frames, times)
    for frame, timestamp in zip(frames, times):
        with (world / f'{frame:010}.pkl').open('rb') as stream:
            objects = WorldLabels(stream).load()
        assert objects and all(o.frame == frame and abs(o.timestamp - timestamp) < 1e-5 for o in objects)
    distances = {}
    for name in ('ego_vehicle', 'autopilot'):
        status = csv_rows(directory / name / 'vehicle_status.csv')
        xy = np.array([[float(row[k]) for k in ('x', 'y')] for row in status])
        distances[name] = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
        assert distances[name] > 1 and any(float(row['throttle']) > 0 for row in status), name
    rsu = config['actors'][2]
    flip = np.diag([1, -1, 1, 1])
    expected = flip @ native_matrix(rsu['spawn_point']) @ native_matrix(rsu['sensors'][0]['spawn_point']) @ flip
    expected[:3, :3] = expected[:3, :3] @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    errors = []
    for row in csv_rows(directory / 'rotated_rsu/survey/poses.csv'):
        actual = pose_matrix(row)
        np.testing.assert_allclose(actual[:3, :3], expected[:3, :3], atol=1e-5, rtol=0)
        errors.append(float(np.linalg.norm(actual[:3, 3] - expected[:3, 3])))
    assert max(errors) < 1e-4, errors
    return dict(recording=str(directory), observations=counts, frames=frames, distances_m=distances,
                max_rsu_error_m=max(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=2000)
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        path = Path(temp) / 'multirate.yaml'
        path.write_text(yaml.safe_dump(make_config(), sort_keys=False))
        directory = run_recording(args.port, '--config', str(path))
    print(json.dumps(verify(directory), indent=2))


if __name__ == '__main__':
    main()
