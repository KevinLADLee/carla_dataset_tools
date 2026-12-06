"""Record or recheck an isolated static/approaching/receding CARLA 1.0 radar target."""
import argparse
import csv
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
import math
from pathlib import Path
import sys

import carla
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recorder.radar import Radar
from tests.sensor_acceptance_nonvisual import validate_nonvisual
from tests.validate_sensor_recording import aligned_rows, check, csv_rows


PHASES = [('static', 20, 0.0), ('approach', 20, -4.0), ('recede', 20, 4.0)]
STEP = 0.05
RADAR = 'sensor.other.radar'


def xyz(vec):
    return [vec.x, vec.y, vec.z]


def write_rows(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def capture(root, port):
    root.mkdir(parents=True, exist_ok=False)
    client = carla.Client('127.0.0.1', port)
    client.set_timeout(45)
    check(client.get_server_version() == client.get_client_version() == '1.0', 'CARLA 1.0 required')
    world = client.get_world()
    check(not list(world.get_actors().filter('vehicle.*')), 'Use a dedicated empty world')
    blueprint = world.get_blueprint_library()
    # A horizontal track above scenery isolates the body from the ground, buildings and wheel contact forces.
    origin = carla.Location(0, 0, 150.65)
    target_start = carla.Transform(carla.Location(20, 0, 150))
    with ExitStack() as cleanup:
        old_settings = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = STEP
        world.apply_settings(settings)
        cleanup.callback(world.apply_settings, old_settings)
        target = world.spawn_actor(blueprint.find('vehicle.tesla.model3'), target_start)
        cleanup.callback(target.destroy)
        target.set_enable_gravity(False)
        bp = blueprint.find(RADAR)
        for attr, value in [('range', 45), ('horizontal_fov', 4), ('vertical_fov', 1.5),
                            ('points_per_second', 400), ('sensor_tick', 0.0)]:
            bp.set_attribute(attr, str(value))
        sensor = world.spawn_actor(bp, carla.Transform(origin))
        cleanup.callback(sensor.destroy)
        writer = Radar(0, 'radar', str(root), None, sensor)
        cleanup.callback(sensor.stop)
        for _ in range(5):
            world.tick()

        scene = dict(map=world.get_map().name, server_version=client.get_server_version(),
                     client_version=client.get_client_version(), fixed_delta_seconds=STEP,
                     target_id=target.id, target_type=target.type_id, target_bbox_extent=xyz(target.bounding_box.extent),
                     target_bbox_local_center=xyz(target.bounding_box.location), radar_id=sensor.id,
                     radar_origin=xyz(origin), radar_attributes=dict(sensor.attributes), phases=PHASES)
        (root / 'scene.json').write_text(json.dumps(scene, indent=2) + '\n')

        frames, projections = [], []
        for phase, ticks, commanded_speed in PHASES:
            target.enable_constant_velocity(carla.Vector3D(commanded_speed, 0, 0))
            for _ in range(ticks):
                frame = world.tick()
                snapshot = world.get_snapshot()
                check(snapshot.frame == frame, 'Another client is changing the world frame')
                stamp = snapshot.timestamp.elapsed_seconds
                obs = writer.save_to_disk(frame, stamp)
                actor_state = snapshot.find(target.id)
                pose = actor_state.get_transform()
                vel = actor_state.get_velocity()
                frames.append(dict(frame=frame, timestamp=stamp, phase=phase, radar_file=obs['file'],
                                   radar_detections=obs['detection_count'], target_id=target.id,
                                   target_x=pose.location.x, target_y=pose.location.y, target_z=pose.location.z,
                                   pitch=pose.rotation.pitch, yaw=pose.rotation.yaw, roll=pose.rotation.roll,
                                   vx=vel.x, vy=vel.y, vz=vel.z))
                # Cast the observed beam direction independently on the frozen world. The ray length is
                # the configured range, never the measured detection depth. No Doppler-based selection.
                for index, detection in enumerate(csv_rows(root / 'radar' / obs['file'])):
                    az, el = float(detection['azimuth']), float(detection['altitude'])
                    direction = carla.Vector3D(math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
                    hit = world.project_point(origin, direction, float(sensor.attributes['range']))
                    check(hit is not None, f'{frame}/{index}: reference ray missed the target')
                    projections.append(dict(frame=frame, detection=index, tag=str(hit.label),
                                            hit_x=hit.location.x, hit_y=hit.location.y, hit_z=hit.location.z))
        write_rows(root / 'frames.csv', frames)
        write_rows(root / 'rays.csv', projections)


def verify(root):
    scene = json.loads((root / 'scene.json').read_text())
    check(scene['server_version'] == scene['client_version'] == '1.0', 'Unexpected CARLA version')
    frames = csv_rows(root / 'frames.csv')
    poses = aligned_rows(root / 'radar/poses.csv', [int(r['frame']) for r in frames],
                         [float(r['timestamp']) for r in frames])
    references = defaultdict(list)
    for r in csv_rows(root / 'rays.csv'):
        references[int(r['frame'])].append(r)
    frame_ids = [int(r['frame']) for r in frames]
    check(frame_ids and frame_ids == list(range(frame_ids[0], frame_ids[0] + len(frames)))
          and set(references) == set(frame_ids), 'Missing or extra frames')
    dt = np.diff([float(r['timestamp']) for r in frames])
    check(np.allclose(dt, STEP, atol=1e-6, rtol=0), 'Frame clock gap')
    positions = np.array([[float(row['target_' + axis]) for axis in 'xyz'] for row in frames])
    velocities = np.array([[float(row['v' + axis]) for axis in 'xyz'] for row in frames])
    displacement_error = np.linalg.norm(np.diff(positions, axis=0) / dt[:, None] - velocities[1:], axis=1)
    check(displacement_error.max() <= 0.25, 'Target snapshot velocities disagree with actual inter-frame motion')
    phases = [phase for phase, ticks, speed in PHASES for _ in range(ticks)]
    check([r['phase'] for r in frames] == phases, 'Incomplete phase sequence')
    origin = np.array(scene['radar_origin'])
    box = carla.BoundingBox(carla.Location(*scene['target_bbox_local_center']), carla.Vector3D(*scene['target_bbox_extent']))
    per_frame, per_hit = [], []
    for row, pose, vel in zip(frames, poses, velocities):
        frame, phase = int(row['frame']), row['phase']
        check(int(row['target_id']) == scene['target_id'], f'{frame}: target ID changed')
        check(np.allclose([float(pose['x']), -float(pose['y']), float(pose['z'])], origin, atol=3e-5, rtol=0)
              and all(abs(float(pose[a])) < 1e-4 for a in ('pitch', 'roll', 'yaw')), f'{frame}: radar moved')
        target_pose = carla.Transform(carla.Location(*(float(row['target_' + s]) for s in 'xyz')),
                                      carla.Rotation(**{k: float(row[k]) for k in ('pitch', 'yaw', 'roll')}))
        validate_nonvisual(RADAR, root / 'radar',
                           dict(row, radar_detection_count=row['radar_detections']), 'radar')
        raw = csv_rows(root / 'radar' / row['radar_file'])
        rays = references[frame]
        check(len(raw) == len(rays) > 0, f'{frame}: empty or unmatched radar/ray sequence')
        distances, errors, speeds, predicted = [], [], [], []
        for i, (detection, ray) in enumerate(zip(raw, rays)):
            hit = np.array([float(ray[k]) for k in ('hit_x', 'hit_y', 'hit_z')])
            check(int(ray['detection']) == i and ray['tag'] == 'Car' and box.contains(carla.Location(*hit), target_pose),
                  f'{frame}/{i}: reference ray not on the isolated target vehicle')
            slant = np.linalg.norm(hit - origin)
            direction = (hit - origin) / slant
            measured_xyz = np.array([float(detection['x']), -float(detection['y']), float(detection['z'])])
            check(np.linalg.norm(direction - measured_xyz / np.linalg.norm(measured_xyz)) < 1e-5,
                  f'{frame}/{i}: reference ray direction differs from the recorded beam')
            exp = float(vel @ direction)
            speed, depth = float(detection['velocity']), float(detection['depth'])
            error, distance_error = abs(speed - exp), abs(depth - slant)
            check(error <= 0.25, f'{frame}/{i}: radial velocity error {error:.4f} m/s')
            if phase == 'static':
                check(distance_error <= 0.25 and abs(speed) <= 0.10, f'{frame}/{i}: static range/velocity failed')
            else:
                check(exp < -1 if phase == 'approach' else exp > 1, f'{frame}/{i}: wrong target motion')
                check(abs(-speed - exp) > 0.25, f'{frame}/{i}: reversed velocity passed')
            distances.append(distance_error)
            errors.append(error)
            speeds.append(speed)
            predicted.append(exp)
            per_hit.append(dict(frame=frame, detection=i, target_id=scene['target_id'], phase=phase, depth=depth,
                                reference_depth=slant, speed=speed, reference_speed=exp, error_m_s=error))
        per_frame.append(dict(frame=frame, timestamp=row['timestamp'], phase=phase, hits=len(raw),
                              median_velocity=np.median(speeds), median_reference=np.median(predicted),
                              max_velocity_error=max(errors), max_range_error=max(distances)))
    report = dict(passed=True, frames=len(frames), first_frame=frame_ids[0], last_frame=frame_ids[-1],
                  target_id=scene['target_id'], hits=dict(Counter(r['phase'] for r in per_hit)),
                  max_velocity_error_m_s=max(r['max_velocity_error'] for r in per_frame),
                  max_static_range_error_m=max(r['max_range_error'] for r in per_frame if r['phase'] == 'static'),
                  max_target_displacement_velocity_error_m_s=float(displacement_error.max()),
                  negative_control_rejections=sum(r['phase'] != 'static' for r in per_hit))
    write_rows(root / 'per_hit.csv', per_hit)
    write_rows(root / 'per_frame.csv', per_frame)
    (root / 'acceptance.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--record', action='store_true', help='record to a new directory before verification')
    parser.add_argument('--port', type=int, default=2000)
    args = parser.parse_args()
    if args.record:
        capture(args.directory, args.port)
    verify(args.directory)
