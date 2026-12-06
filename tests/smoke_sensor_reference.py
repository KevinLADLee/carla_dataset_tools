"""Check a static road reference through the normal recorder on a dedicated CARLA 1.0 server."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import carla
import cv2
import numpy as np
from plyfile import PlyData
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.optical_flow import pixel_displacements
from config.config_manager import ConfigManager
from tests.sensor_acceptance_cameras import depth_metres, instance_ids
from tests.validate_sensor_recording import check, csv_rows, validate_recording


MAP = 'Town01_Opt'
HEIGHT_M = 6.0
SIZE = 256
RIG = 'road_reference'
ROAD = int(carla.CityObjectLabel.Roads)


def make_config(origin):
    # Identity parent orientation; actor_factory negates configured y and pitch.
    cameras = [
        {'name': name, 'type': 'sensor.camera.' + blueprint, 'spawn_point': {'pitch': 90.0},
         'image_size_x': SIZE, 'image_size_y': SIZE, 'fov': 70.0}
        for name, blueprint in [('depth', 'depth'), ('semantic', 'semantic_segmentation'),
                                ('instance', 'instance_segmentation'), ('flow', 'optical_flow')]
    ]
    beams = {'channels': 16, 'range': 20.0, 'lower_fov': -85.0, 'upper_fov': -70.0,
             'points_per_second': 80000, 'rotation_frequency': 20.0}
    sensors = cameras + [
        {'name': 'lidar', 'type': 'sensor.lidar.ray_cast', 'spawn_point': {}, **beams,
         'noise_stddev': 0.0, 'dropoff_general_rate': 0.0, 'dropoff_zero_intensity': 0.0},
        {'name': 'semantic_lidar', 'type': 'sensor.lidar.ray_cast_semantic', 'spawn_point': {}, **beams},
        {'name': 'hss', 'type': 'sensor.lidar.hss_lidar', 'spawn_point': {'pitch': 90.0},
         'channels': 32, 'range': 20.0, 'rotation_frequency': 20.0, 'horizontal_fov': 30.0,
         'horizontal_resolution': 0.25, 'upper_fov': 5.0, 'lower_fov': -5.0, 'noise_stddev': 0.0,
         'dropoff_general_rate': 0.0, 'dropoff_zero_intensity': 0.0},
        {'name': 'gnss', 'type': 'sensor.other.gnss', 'spawn_point': {},
         **{f'noise_{axis}_{kind}': 0.0 for axis in ('lat', 'lon', 'alt') for kind in ('bias', 'stddev')}},
        {'name': 'imu', 'type': 'sensor.other.imu', 'spawn_point': {},
         **{f'noise_{kind}_{axis}': 0.0 for kind in ('accel_stddev', 'gyro_bias', 'gyro_stddev')
            for axis in ('x', 'y', 'z')}},
    ]
    return {
        'recording': {'map': MAP, 'weather': 'ClearNoon', 'frame_total': 6, 'frame_step': 1},
        'world_settings': {'synchronous_mode': True, 'fixed_delta_seconds': 0.05,
                           'substepping': True, 'max_substep_delta_time': 0.01, 'max_substeps': 10},
        'traffic_lights': {'red_time': 5.0, 'green_time': 5.0, 'yellow_time': 1.0},
        'actors': [{'type': 'infrastructure', 'name': RIG,
                    'spawn_point': {'x': origin.x, 'y': -origin.y, 'z': origin.z}, 'sensors': sensors}],
        'other_vehicles': {'count': 0, 'spawn_points': []},
    }


def road_reference(world):
    carla_map = world.get_map()
    check(carla_map.name.rsplit('/', 1)[-1] == MAP, f'Expected {MAP}, got {carla_map.name}')
    spawn = carla_map.get_spawn_points()[1].location
    top = spawn + carla.Location(z=10.0)
    road_hits = world.cast_ray(top, spawn - carla.Location(z=10.0))
    check(road_hits and int(road_hits[0].label) == ROAD, f'First surface below spawn[1] must be road: {road_hits}')
    ground = road_hits[0].location
    origin = ground + carla.Location(z=HEIGHT_M)
    # Ground collision and render geometry can differ. Four rays cover the 1 m LiDAR patch.
    for dx, dy in ((0.9, 0), (-0.9, 0), (0, 0.9), (0, -0.9)):
        start = origin + carla.Location(x=dx, y=dy)
        hits = world.cast_ray(start, start - carla.Location(z=HEIGHT_M + 1))
        check(hits and int(hits[0].label) == ROAD and abs(hits[0].location.z - ground.z) < 0.03,
              f'Expected a flat road around spawn[1], offset {(dx, dy)}: {hits}')
    return origin, carla_map.transform_to_geolocation(origin)


def verify_physics(directory, origin, geo):
    rig = directory / RIG
    index = csv_rows(rig / 'sensor_index.csv')
    # Only the first three rows are warm-up. The final three must independently meet every gate.
    check(len(index) == 6, 'Expected six indexed frames')
    measured = index[3:]
    gnss = {int(r['frame']): r for r in csv_rows(rig / 'gnss' / 'gnss_data.csv')}
    imu = {int(r['frame']): r for r in csv_rows(rig / 'imu' / 'imu_data.csv')}
    roi = np.s_[SIZE // 2 - 10:SIZE // 2 + 10, SIZE // 2 - 10:SIZE // 2 + 10]
    results = []
    for row in measured:
        frame = int(row['frame'])
        def read_image(name, field):
            return cv2.imread(str(rig / name / row[field]), cv2.IMREAD_UNCHANGED)[roi]

        depth = depth_metres(read_image('depth', 'depth_file'))
        depth_error = abs(float(np.median(depth)) - HEIGHT_M)
        check(depth_error <= 0.10, f'{frame}: road depth error {depth_error:.4f} m')
        raw_tags = read_image('semantic', 'semantic_raw_file')[:, :, 2]
        instances = read_image('instance', 'instance_file')
        same_road = np.mean((raw_tags == ROAD) & (instances[:, :, 2] == ROAD))
        check(same_road >= 0.99, f'{frame}: semantic/instance road pixels {same_road:.2%}')
        ids = instance_ids(instances)
        dominant_id = np.unique(ids, return_counts=True)[1].max() / ids.size
        check(dominant_id >= 0.99, f'{frame}: road instance uniformity {dominant_id:.2%}')
        raw_flow = np.load(rig / 'flow' / row['flow_raw_file'], allow_pickle=False)
        flow_px = float(np.median(np.linalg.norm(pixel_displacements(raw_flow)[roi], axis=-1)))
        check(flow_px < 0.5, f'{frame}: static patch flow {flow_px:.3f} px')
        report = {'frame': frame, 'depth_error_m': depth_error, 'road_fraction': same_road,
                  'instance_uniformity': dominant_id, 'static_flow_px': flow_px}
        for name in ('lidar', 'semantic_lidar', 'hss'):
            points = PlyData.read(rig / name / row[name + '_file'])['vertex'].data
            # HSS is mounted nose down, so local +x is world -z and its y/z span the ground.
            if name == 'hss':
                patch = points[np.hypot(points['y'], points['z']) <= 0.9]
                road_depth = patch['x']
            else:
                patch = points[np.hypot(points['x'], points['y']) <= 0.9]
                road_depth = -patch['z']
            check(len(patch) >= 100, f'{frame}/{name}: only {len(patch)} points inside road patch')
            p95 = float(np.percentile(abs(road_depth - HEIGHT_M), 95))
            check(p95 <= 0.10, f'{frame}/{name}: p95 road height error {p95:.4f} m')
            if name == 'semantic_lidar':
                check(np.mean(patch['obj_tag'] == ROAD) >= 0.99, f'{frame}: unexpected LiDAR road tags')
            report[name + '_p95_m'] = p95
            report[name + '_points'] = len(points)
            report[name + '_patch_points'] = len(patch)

        fix = gnss[frame]
        north = math.radians(float(fix['latitude']) - geo.latitude) * 6371000
        east = math.radians(float(fix['longitude']) - geo.longitude) * 6371000 * math.cos(math.radians(geo.latitude))
        horizontal, vertical = math.hypot(north, east), abs(float(fix['altitude']) - geo.altitude)
        check(horizontal <= 0.25 and vertical <= 0.10,
              f'{frame}: GNSS at {origin}, horizontal error {horizontal:.4f} m, vertical {vertical:.4f} m')
        inertial = imu[frame]
        acceleration = [float(inertial['acc_' + axis]) for axis in 'xyz']
        gyro = [float(inertial['gyro_' + axis]) for axis in 'xyz']
        acc_error = float(np.linalg.norm(np.array(acceleration) - [0, 0, 9.81]))
        gyro_norm = float(np.linalg.norm(gyro))
        heading_error = abs(math.remainder(float(inertial['compass']) - math.pi/2, math.tau))
        check(acc_error <= 0.15 and gyro_norm <= 0.01 and heading_error <= math.radians(1),
              f'{frame}: IMU gravity error {acc_error}, gyro norm {gyro_norm}, east heading error {heading_error}')
        report.update(gnss_horizontal_m=horizontal, gnss_vertical_m=vertical,
                      gravity_error_m_s2=acc_error, gyro_rad_s=gyro_norm, heading_error_rad=heading_error)
        results.append(report)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=2000, help='RPC port of the dedicated simulator')
    args = parser.parse_args()
    client = carla.Client('127.0.0.1', args.port)
    client.set_timeout(120)
    check(client.get_server_version() == client.get_client_version() == '1.0', 'Expected CARLA 1.0')
    world = client.get_world()
    if world.get_map().name.rsplit('/', 1)[-1] != MAP:
        world = client.load_world(MAP)
    origin, geo = road_reference(world)
    with TemporaryDirectory() as temp:
        path = Path(temp) / 'road_reference.yaml'
        path.write_text(yaml.safe_dump(make_config(origin), sort_keys=False))
        config = ConfigManager().load_config(path)
        root = ROOT / 'raw_data'
        before = set(root.glob('record_*'))
        subprocess.run([sys.executable, 'data_recorder.py', '--port', str(args.port), '--config', str(path)],
                       cwd=ROOT, env={k: v for k, v in os.environ.items() if k != 'CARLA_MAP'}, check=True,
                       timeout=300)
    created = set(root.glob('record_*')) - before
    check(len(created) == 1, f'Expected one dedicated recording, found {created}')
    directory = created.pop()
    counts = validate_recording(directory, config)
    measurements = verify_physics(directory, origin, geo)
    print(json.dumps({'recording': str(directory), 'platform': [origin.x, origin.y, origin.z],
                      'observations': counts, 'measurements': measurements}, indent=2), flush=True)


if __name__ == '__main__':
    main()
