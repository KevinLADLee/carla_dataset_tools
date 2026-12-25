"""Audit shipped profiles and decode all supported sensors on a dedicated CARLA 1.0 server."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
import math
import os
import queue
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import carla
import cv2
import numpy as np
import yaml

from smoke_recording import ROOT, OUTPUT, read_rows, verify_recording

sys.path.insert(0, str(ROOT))
from config.config_manager import ConfigManager
from config.sensor_catalog import RT_TYPES
from param import FRAME_TIMEOUT_SECONDS
from recorder.actor_factory import ActorFactory
from recorder.world import WorldActor
from core.geometry import Transform, Location, Rotation
from tests.sensor_acceptance_nonvisual import verify_static_radar
from tests.smoke_all_sensors import CONFIG as ALL_SENSORS
from tests.validate_occlusion_recording import Box
from tests.validate_sensor_recording import validate_recording


def verify_blueprint(cmd):
    blueprint = cmd['blueprint']
    for key, expected in cmd['sensor_info'].items():
        if key in ('type', 'name', 'spawn_point'):
            continue
        attr = blueprint.get_attribute(key)
        if attr.type == carla.ActorAttributeType.Float:
            matches = math.isclose(attr.as_float(), float(expected), rel_tol=1e-5, abs_tol=1e-8)
        elif attr.type == carla.ActorAttributeType.Int:
            matches = attr.as_int() == int(expected)
        elif attr.type == carla.ActorAttributeType.Bool:
            matches = attr.as_bool() == (str(expected).lower() == 'true')
        else:
            matches = attr.as_str() == str(expected)
        assert matches, (blueprint.id, key, expected, attr)


def verify_mounts(world, vehicle_cmd):
    with ExitStack() as cleanup:
        vehicle = world.spawn_actor(vehicle_cmd['blueprint'], vehicle_cmd['transform'])
        cleanup.callback(vehicle.destroy)
        vehicle.set_simulate_physics(False)
        for cmd in vehicle_cmd['sensors']:
            sensor = world.spawn_actor(cmd['blueprint'], cmd['transform'], attach_to=vehicle)
            try:
                world.wait_for_tick(15)
                assert sensor.parent.id == vehicle.id, sensor.type_id
                expected = np.array(vehicle.get_transform().get_matrix()) @ cmd['transform'].get_matrix()
                np.testing.assert_allclose(sensor.get_transform().get_matrix(), expected, atol=0.015)
            finally:
                sensor.destroy()


def verify_route(carla_map, route):
    assert route and len(route['waypoints']) >= 2
    for point in route['waypoints']:
        waypoint = carla_map.get_waypoint(carla.Location(**point), project_to_road=False,
                                          lane_type=carla.LaneType.Driving)
        assert waypoint is not None, (carla_map.name, point)


def verify_environment_boxes(world):
    """Reconstruct the eight world corners from the recorder's object-local boxes."""
    actor = WorldActor(0, world, str(OUTPUT))
    errors = []
    for category in ('Car', 'Truck', 'Bus', 'Bicycle', 'Motorcycle', 'Pedestrians'):
        kind = getattr(carla.CityObjectLabel, category)
        objects = {o.id: o for o in world.get_environment_objects(kind)}
        saved = actor.get_env_objects_labels(1, 0.0, kind)
        assert {obj.carla_id for obj in saved} == objects.keys()
        for obj in saved:
            native = objects[obj.carla_id].bounding_box.get_world_vertices(carla.Transform())
            expected = np.array([[p.x, -p.y, p.z] for p in native])
            actual = Box.from_object(obj).corners()
            distances = np.linalg.norm(actual[:, None] - expected[None, :], axis=-1)
            error = max(distances.min(axis=0).max(), distances.min(axis=1).max())
            assert error < 0.001, (obj.carla_id, error)
            errors.append(error)
    assert errors, 'No environment objects checked'
    print(f'Environment boxes: {len(errors)}, worst corner error {max(errors):.8f} m', flush=True)


def audit_profiles(client, manager):
    by_map = defaultdict(list)
    for name in manager.list_profiles():
        profile = manager.load_profile(name)
        by_map[profile['recording']['map']].append((name, profile))

    available = client.get_available_maps()
    replacements = {'vehicle.lincoln.mkz', 'vehicle.dodgecop.charger', 'vehicle.mini.cooper'}
    tested_mounts = set()
    for map_name, profiles in by_map.items():
        assert map_name in available, (map_name, available)
        world = client.load_world(map_name)
        carla_map = world.get_map()
        assert carla_map.name.rsplit('/', 1)[-1] == map_name, carla_map.name
        if map_name == 'Town10HD_Opt':
            verify_environment_boxes(world)
        for name, profile in profiles:
            factory = ActorFactory(world)
            indices = list(profile.get('other_vehicles', {}).get('spawn_points', []))
            sensor_count = 0
            for actor in profile['actors']:
                if isinstance(actor['spawn_point'], int):
                    indices.append(actor['spawn_point'])
                if actor['type'].startswith('vehicle.'):
                    vehicle = factory.create_vehicle_spawn_command(actor)
                    commands = vehicle['sensors']
                    if 'route' in actor:
                        verify_route(carla_map, vehicle['route_config'])
                    if actor['type'] in replacements and actor['type'] not in tested_mounts:
                        verify_mounts(world, vehicle)
                        tested_mounts.add(actor['type'])
                else:
                    commands = [factory.create_sensor_spawn_command(sensor, actor['name'])
                                for sensor in actor['sensors']]
                for cmd in commands:
                    verify_blueprint(cmd)
                    sensor_count += 1
            assert all(0 <= i < len(factory.spawn_points) for i in indices), (name, indices)
            if name == 'route_example':
                verify_route(carla_map, factory._parse_route_config({'from_file': 'Town02_example_route.yaml'}))
            print(f'{name}: {map_name}, {len(factory.spawn_points)} spawn points, {sensor_count} sensors', flush=True)
    assert tested_mounts == replacements, tested_mounts


def run_recording(port, *args):
    existing = set(OUTPUT.glob('record_*'))
    subprocess.run([sys.executable, 'data_recorder.py', '--port', str(port), *args],
                   cwd=ROOT, check=True, timeout=180)
    created = set(OUTPUT.glob('record_*')) - existing
    assert len(created) == 1, created
    return created.pop()


def verify_existing_rigs(port, manager):
    coverage = Counter()
    for name in ('full_sensors_test', 'v2x_test'):
        config = manager.load_profile(name)
        config['recording']['frame_total'] = 3
        config['other_vehicles'] = {'count': 0, 'spawn_points': []}
        if name == 'full_sensors_test':
            # Reuse the matched optical triplet in this temporary three-frame request.
            fixture = manager.load_config(ALL_SENSORS)
            ego = next(a for a in fixture['actors'] if a['name'] == 'ego')
            config['actors'][0]['sensors'].extend(s for s in ego['sensors'] if s['type'] in RT_TYPES)
        with TemporaryDirectory() as temp:
            path = Path(temp) / f'{name}.yaml'
            path.write_text(yaml.safe_dump(config))
            directory = run_recording(port, '--config', str(path))
        coverage.update(validate_recording(directory, config))
        if name == 'full_sensors_test':
            rig = directory / 'ego_vehicle'
            rgb, dvs = rig / 'camera_rgb', rig / 'camera_dvs'
            assert read_rows(rgb / 'camera_info.csv') == read_rows(dvs / 'camera_info.csv')
            for image, events in zip(read_rows(rgb / 'poses.csv'), read_rows(dvs / 'poses.csv'), strict=True):
                assert image['frame'] == events['frame']
                np.testing.assert_allclose(pose_matrix(image), pose_matrix(events), rtol=0, atol=1e-5)
            radar = verify_static_radar(rig, 'radar_front')
            print(f'Static radar target velocity: {radar}', flush=True)
        master = read_rows(directory / 'master_index.csv')
        frames = [int(row['frame']) for row in master]
        assert len(frames) == 3 and frames == list(range(frames[0], frames[0] + 3))
        manifest = json.loads((directory / 'dataset_info.json').read_text())['sensors']
        assert len(manifest) == sum(len(a['sensors']) for a in config['actors'])
        actors = {actor['name'] for actor in config['actors']}
        for actor in config['actors']:
            rig = directory / actor['name']
            rows = read_rows(rig / 'sensor_index.csv')
            assert [int(r['frame']) for r in rows] == frames
            for sensor in actor['sensors']:
                sensor_dir = rig / sensor['name']
                poses = read_rows(sensor_dir / 'poses.csv')
                assert [int(p['frame']) for p in poses] == frames, sensor_dir
                np.testing.assert_allclose([float(p['timestamp']) for p in poses],
                                           [float(p['timestamp']) for p in master], rtol=0, atol=1e-6)
                senders = set()
                for row in rows:
                    path = sensor_dir / row[f"{sensor['name']}_file"]
                    assert path.is_file(), path
                    if sensor['type'] == 'sensor.other.v2x_custom':
                        packet = json.loads(path.read_text())
                        assert packet['frame'] == int(row['frame'])
                        for message in packet['messages']:
                            senders.add(json.loads(message['message'])['name'])
                if sensor['type'] == 'sensor.other.v2x_custom':
                    assert manifest[f"{actor['name']}/{sensor['name']}"]['parent'] == actor['name']
                    assert senders == actors - {actor['name']}, (actor['name'], senders)
        print(f'{name}: verified three indexed frames in {directory}', flush=True)
    return coverage


def verify_cam(port, manager):
    config = manager.load_profile('v2x_test')
    config['recording']['frame_total'] = 20
    config['other_vehicles'] = {'count': 0, 'spawn_points': []}
    config['actors'] = [a for a in config['actors'] if a['type'].startswith('vehicle.')]
    for actor in config['actors']:
        actor['sensors'] = [{'name': 'cam', 'type': 'sensor.other.v2x', 'spawn_point': {'z': 2.0},
                             'fixed_rate': True, 'gen_cam_min': 0.1, 'gen_cam_max': 0.2,
                             'filter_distance': 500.0}]
    with TemporaryDirectory() as temp:
        path = Path(temp) / 'cam.yaml'
        path.write_text(yaml.safe_dump(config))
        directory = run_recording(port, '--config', str(path))
    counts = validate_recording(directory, config)
    vehicle_ids = {
        actor['name']: json.loads((directory / actor['name'] / 'vehicle_metadata.json').read_text())['carla_actor_id']
        for actor in config['actors']
    }
    assert len(set(vehicle_ids.values())) == 2, vehicle_ids
    for actor in config['actors']:
        rig = directory / actor['name']
        senders = set()
        positive = 0
        for row in read_rows(rig / 'sensor_index.csv'):
            packet = json.loads((rig / 'cam' / row['cam_file']).read_text())
            positive += bool(packet['messages'])
            senders.update(m['header']['Station ID'] for m in packet['messages'])
        peer_ids = set(vehicle_ids.values()) - {vehicle_ids[actor['name']]}
        assert senders == peer_ids and positive >= 2, (rig, senders, peer_ids, positive)
        print(f'{actor["name"]}: {positive} positive CAM frames from station {senders.pop()}', flush=True)
    print(f'CAM: verified two receivers in {directory}', flush=True)
    return counts


def record_new_sensors(client, port, manager):
    profile = manager.load_profile('fisheye_hss')
    directory = run_recording(port, '--profile', 'fisheye_hss')
    frames, _ = verify_recording(directory, profile)
    actor = profile['actors'][0]
    camera, lidar = actor['sensors']
    rig = directory / actor['name']
    camera_dir = rig / camera['name']
    info = json.loads((camera_dir / 'sensor_metadata.json').read_text())['camera_info']
    csv_info, = read_rows(camera_dir / 'camera_info.csv')
    assert csv_info['camera_model'] == info['camera_model'] == camera['camera_model']
    dataset = json.loads((directory / 'dataset_info.json').read_text())['sensors']
    assert dataset[camera['name']]['camera_model'] == info['camera_model']
    assert 'fov' not in dataset[camera['name']]
    assert 'points_per_second' not in dataset[lidar['name']]
    assert info['intrinsics_source'] == 'explicit'
    assert (info['width'], info['height']) == (camera['image_size_x'], camera['image_size_y'])
    for key, size in (('fx', 'width'), ('fy', 'height'), ('cx', 'width'), ('cy', 'height')):
        np.testing.assert_allclose([info[key], float(csv_info[key])], camera[key] * info[size])
        np.testing.assert_allclose(info[key + '_normalized'], camera[key])
    coefficients = [float(v) for v in camera['distortion_coeffs'].split(',')]
    np.testing.assert_allclose(info['distortion_coeffs'], coefficients)
    np.testing.assert_allclose(json.loads(csv_info['distortion_coeffs']), coefficients)
    lidar_meta = json.loads((rig / lidar['name'] / 'sensor_metadata.json').read_text())
    assert lidar_meta['data_format']['coordinate_system'] == 'right_handed_y_negated'
    assert 'points_per_second' not in lidar_meta['lidar_config']
    for key in ('channels', 'range', 'rotation_frequency', 'horizontal_resolution',
                'horizontal_fov', 'upper_fov', 'lower_fov'):
        np.testing.assert_allclose(lidar_meta['lidar_config'][key], lidar[key])
    for sensor in (camera, lidar):
        meta_path = rig / sensor['name'] / 'sensor_metadata.json'
        relative = json.loads(meta_path.read_text())['transform']['relative_to_parent']
        expected_translation = [sensor['spawn_point'][axis] for axis in ('x', 'y', 'z')]
        np.testing.assert_allclose([relative[axis] for axis in ('x', 'y', 'z')], expected_translation, atol=0.001)
        sensor_to_vehicle = pose_matrix(relative)
        for pose, state in zip(read_rows(rig / sensor['name'] / 'poses.csv'),
                               read_rows(rig / 'vehicle_status.csv'), strict=True):
            np.testing.assert_allclose(pose_matrix(state) @ sensor_to_vehicle, pose_matrix(pose), atol=0.001)

    verify_projection(client.get_world(), camera, info)
    print(f'fisheye_hss: verified frames {frames} in {directory}', flush=True)
    return validate_recording(directory, profile)


def verify_projection(world, camera, info):
    """Reproject matched street features from a co-located pinhole reference image."""
    factory = ActorFactory(world)
    spawn = factory.spawn_points[1]
    pose = carla.Transform(spawn.location + carla.Location(z=2.0),
                           carla.Rotation(yaw=spawn.rotation.yaw, pitch=-5.0))
    pinhole = {'name': 'reference', 'type': 'sensor.camera.rgb', 'spawn_point': {},
               'image_size_x': info['width'], 'image_size_y': info['height'], 'fov': 90.0}
    streams = []
    with ExitStack() as cleanup:
        original = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        settings.no_rendering_mode = False
        world.apply_settings(settings)
        cleanup.callback(world.apply_settings, original)
        for config in (pinhole, camera):
            cmd = factory.create_sensor_spawn_command(config, 'static')
            sensor = world.spawn_actor(cmd['blueprint'], pose)
            cleanup.callback(sensor.destroy)
            stream = queue.Queue()
            sensor.listen(stream.put)
            streams.append(stream)
        for _ in range(7):
            frame = world.tick(FRAME_TIMEOUT_SECONDS)
        snapshot = world.get_snapshot()
        assert snapshot.frame == frame
        timestamp = snapshot.timestamp.elapsed_seconds
        features = []
        offsets = []
        sift = cv2.SIFT_create()
        for stream in streams:
            image = stream.get(timeout=FRAME_TIMEOUT_SECONDS)
            while image.frame < frame:
                image = stream.get(timeout=FRAME_TIMEOUT_SECONDS)
            assert image.frame == frame
            offsets.append(abs(image.timestamp - timestamp))
            bgra = np.frombuffer(image.raw_data, np.uint8).reshape(image.height, image.width, 4)
            features.append(sift.detectAndCompute(cv2.cvtColor(bgra, cv2.COLOR_BGRA2GRAY), None))
        assert max(offsets) <= 1e-6, offsets
        pause = 2 * settings.fixed_delta_seconds
        time.sleep(pause)
        held = world.get_snapshot()
        assert (held.frame, held.timestamp.elapsed_seconds) == (frame, timestamp)
        print(f'Frame {frame}: both camera clocks within {max(offsets):.9f} s of world time; '
              f'world held while the client paused {pause:.2f} wall seconds', flush=True)
    (ref_pts, ref_desc), (fish_pts, fish_desc) = features
    assert ref_desc is not None and fish_desc is not None, 'No visible features in reference or fisheye'
    matcher = cv2.BFMatcher()
    reverse = {m.queryIdx: m.trainIdx for m in matcher.match(fish_desc, ref_desc)}
    pairs = matcher.knnMatch(ref_desc, fish_desc, k=2)
    matches = [m for m, n in pairs if m.distance < 0.75 * n.distance
               and reverse.get(m.trainIdx) == m.queryIdx]
    assert len(matches) >= 12, 'Insufficient cross-camera feature matches'
    reference = np.array([ref_pts[m.queryIdx].pt for m in matches])
    observed = np.array([fish_pts[m.trainIdx].pt for m in matches])
    # A 90-degree pinhole has focal length width/2 on both axes.
    rays = (reference - [info['width'] / 2, info['height'] / 2]) / (info['width'] / 2)
    points = cv2.fisheye.distortPoints(
        rays.reshape(-1, 1, 2),
        np.array([[info['fx'], 0, info['cx']], [0, info['fy'], info['cy']], [0, 0, 1.]]),
        np.array(info['distortion_coeffs']),
    )
    errors = np.linalg.norm(points.reshape(-1, 2) - observed, axis=1)
    inliers = np.count_nonzero(errors < 3)
    median = np.median(errors)
    assert inliers >= 12 and median < 3, (len(matches), inliers, median)
    print(f'Kannala-Brandt reprojection: {inliers}/{len(matches)} matches within 3 px, '
          f'median {median:.2f} px', flush=True)


def pose_matrix(row):
    position = Location(**{k: float(row[k]) for k in ('x', 'y', 'z')})
    rotation = Rotation(**{k: float(row[k]) for k in ('roll', 'pitch', 'yaw')})
    return Transform(position, rotation).get_matrix()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=2000)
    args = parser.parse_args()
    os.environ.pop('CARLA_MAP', None)
    client = carla.Client('127.0.0.1', args.port)
    client.set_timeout(45)
    assert client.get_client_version() == client.get_server_version() == '1.0'
    manager = ConfigManager()
    audit_profiles(client, manager)
    coverage = record_new_sensors(client, args.port, manager)
    coverage.update(verify_existing_rigs(args.port, manager))
    coverage.update(verify_cam(args.port, manager))
    assert set(coverage) == manager.VALID_SENSOR_TYPES, coverage
    print(json.dumps({'validated_observations': coverage}, indent=2), flush=True)


if __name__ == '__main__':
    main()
