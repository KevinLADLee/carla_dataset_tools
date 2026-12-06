"""Record and replay same-model CARLA vehicles crossing the same camera ray.

On the Linux 1.0 Shipping server, copy config/rendering/visibility.ini
to a fresh USER_DIR/Saved/Config/Linux/Engine.ini before launch and pass
-UserDir=/absolute/path/to/USER_DIR to CarlaUnreal.sh. Keep the template outside
USER_DIR because Unreal may rewrite its generated configuration at shutdown.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import sys

import carla
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.instances import instance_ids
from recorder.camera import InstanceSegmentationCamera
from recorder.infrastructure import Infrastructure
from tests.validate_sensor_recording import aligned_rows, check

MODEL = 'vehicle.tesla.model3'
SIZE = (800, 420)
FOV = 78
STEP = 0.05
# An isolated fixture above map scenery. The near car crosses laterally at a fixed range.
Z = 150.0
ROLES = ('target', 'blocker')
STIMULUS = (
    [('before', -3.0)] * 4
    + [('enter', -1.4), ('enter', -1.07)]
    + [('hidden', 0.0)] * 5
    + [('leave', 1.07), ('leave', 1.4)]
    + [('after', 3.0)] * 4
)
ROI_SIZE = 10
CAR = int(carla.CityObjectLabel.Car)


def xyz(point):
    return [point.x, point.y, point.z]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def rectangles(role, matrix, camera, box, intrinsics):
    """Project interior points on the rear panel by pose alone; move neither ROI nor edges to fit the image."""
    camera_from_actor = np.linalg.solve(camera, matrix)
    for offset in (-0.54, 0, 0.54) if role == 'target' else (0,):
        rear = box['center'][0] - box['extent'][0] + 0.13
        x, y, z, _ = camera_from_actor @ [rear, offset, 0.69, 1]
        check(x > 0, 'Reference panel is behind the camera')
        cx = round(intrinsics['cx'] + intrinsics['fx'] * y / x)
        cy = round(intrinsics['cy'] - intrinsics['fy'] * z / x)
        left, top = cx - ROI_SIZE // 2, cy - ROI_SIZE // 2
        yield (left, top, left + ROI_SIZE, top + ROI_SIZE)


def reference_rays(world, camera, intrinsics, rect):
    l, t, r, b = rect
    result = []
    for u, v in ((l, t), (r - 1, t), (l, b - 1), (r - 1, b - 1), ((l + r) // 2, (t + b) // 2)):
        local = [
            1,
            (u + 0.5 - intrinsics['cx']) / intrinsics['fx'],
            -(v + 0.5 - intrinsics['cy']) / intrinsics['fy'],
        ]
        ray = camera[:3, :3] @ local
        direction = carla.Vector3D(*(ray / np.linalg.norm(ray)))
        hit = world.project_point(carla.Location(*camera[:3, 3]), direction, 50.0)
        result.append(dict(tag=int(hit.label), point=xyz(hit.location)) if hit else None)
    return result


def capture(root, port):
    client = carla.Client('127.0.0.1', port)
    client.set_timeout(90)
    check(client.get_server_version() == client.get_client_version() == '1.0', 'CARLA 1.0 required')
    world = client.get_world()
    check(not list(world.get_actors().filter('vehicle.*')), 'Use a dedicated empty CARLA world')
    root.mkdir(parents=True, exist_ok=False)
    with ExitStack() as cleanup:
        old = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = STEP
        world.apply_settings(settings)
        cleanup.callback(world.apply_settings, old)
        bp = world.get_blueprint_library()
        actors, boxes = {}, {}
        for role, x, y in [('target', 18, 0), ('blocker', 8, -3)]:
            car = world.spawn_actor(bp.find(MODEL), carla.Transform(carla.Location(x, y, Z)))
            cleanup.callback(car.destroy)
            car.set_simulate_physics(False)
            actors[role] = car
            boxes[role] = dict(center=xyz(car.bounding_box.location), extent=xyz(car.bounding_box.extent))
        fix = carla.Transform(carla.Location(0, 0, Z + 0.73))
        rig = Infrastructure(0, 'stand', str(root), fix)
        blueprint = bp.find('sensor.camera.instance_segmentation')
        for key, value in [
            ('image_size_x', SIZE[0]),
            ('image_size_y', SIZE[1]),
            ('fov', FOV),
            ('sensor_tick', 0),
        ]:
            blueprint.set_attribute(key, str(value))
        sensor = world.spawn_actor(blueprint, fix)
        cleanup.callback(sensor.destroy)
        writer = InstanceSegmentationCamera(1, 'instance', str(root), rig, sensor)
        cleanup.callback(sensor.stop)
        intrinsics = writer.get_camera_info()
        setup = dict(
            client=client.get_client_version(),
            server=client.get_server_version(),
            map=world.get_map().name,
            model=MODEL,
            ids={r: a.id for r, a in actors.items()},
            boxes=boxes,
            camera=sensor.id,
            intrinsics=intrinsics,
            attributes=dict(sensor.attributes),
            step=STEP,
            warmup_ticks=12,
        )
        write_json(root / 'setup.json', setup)
        for _ in range(setup['warmup_ticks']):
            world.tick()
        rows = []
        for phase, offset in STIMULUS:
            request = carla.command.ApplyTransform(
                actors['blocker'].id, carla.Transform(carla.Location(8, offset, Z))
            )
            (response,) = client.apply_batch_sync([request], False)
            check(not response.error, f'Blocker move failed: {response.error}')
            frame = world.tick()
            snapshot = world.get_snapshot()
            check(snapshot.frame == frame, 'World frame changed during the sample')
            stamp = snapshot.timestamp.elapsed_seconds
            saved = writer.save_to_disk(frame, stamp)
            camera = np.array(snapshot.find(sensor.id).get_transform().get_matrix())
            states, hits = {}, {}
            for role, actor in actors.items():
                state = snapshot.find(actor.id)
                check(state is not None, f'World actor {actor.id} absent at {frame}')
                matrix = state.get_transform().get_matrix()
                states[role] = dict(id=state.id, type=actor.type_id, transform=matrix)
                hits[role] = [
                    reference_rays(world, camera, intrinsics, rect)
                    for rect in rectangles(role, matrix, camera, boxes[role], intrinsics)
                ]
            rows.append(
                dict(
                    frame=frame,
                    timestamp=stamp,
                    phase=phase,
                    file=saved['file'],
                    camera=camera.tolist(),
                    states=states,
                    rays=hits,
                )
            )
        write_json(root / 'frames.json', rows)


def ray_owners(bundle, states, boxes):
    """Associate independent physics hits with actor boxes, including target rays blocked by the near car."""
    owners = set()
    for hit in bundle:
        owner = None
        if hit and hit['tag'] == CAR:
            for role in ROLES:
                local = np.linalg.solve(states[role]['transform'], [*hit['point'], 1])[:3]
                if np.all(np.abs(local - boxes[role]['center']) <= np.asarray(boxes[role]['extent']) + 0.12):
                    check(owner is None, 'Ambiguous calibration ray')
                    owner = role
        owners.add(owner)
    return owners


def evaluate(root, corrupt=None):
    setup = json.loads((root / 'setup.json').read_text())
    rows = json.loads((root / 'frames.json').read_text())
    frames, times = [r['frame'] for r in rows], [r['timestamp'] for r in rows]
    check(setup['client'] == setup['server'] == '1.0', 'Wrong CARLA version')
    check(len(set(setup['ids'].values())) == 2, 'World IDs must differ')
    check(
        len(rows) == len(STIMULUS)
        and frames == list(range(frames[0], frames[0] + len(rows)))
        and np.allclose(np.diff(times), STEP, atol=1e-6, rtol=0),
        'Missing world frame or time step',
    )
    poses = aligned_rows(root / 'instance/poses.csv', frames, times)
    intrinsics = setup['intrinsics']
    check(intrinsics['width'] == SIZE[0] and intrinsics['height'] == SIZE[1], 'Unexpected camera size')
    codes, metrics = {}, []
    for row, (phase, offset) in zip(rows, STIMULUS):
        frame = row['frame']
        check(
            row['phase'] == phase and row['file'] == f'{frame:010d}.png', f'{frame}: unexpected phase or file'
        )
        image = cv2.imread(str(root / 'instance' / row['file']), cv2.IMREAD_UNCHANGED)
        check(image is not None and image.shape == (SIZE[1], SIZE[0], 4), f'{frame}: invalid raw instance PNG')
        tags, labels = image[:, :, 2], instance_ids(image)
        if corrupt and phase in ('leave', 'after'):
            # Change only real Car pixels, preserving files and every snapshot / ray.
            mask = (tags == CAR) & (labels == codes['target'])
            if corrupt == 'swap':
                labels[(tags == CAR) & (labels == codes['blocker'])] = codes['target']
            labels[mask] = codes['blocker']
        states, camera, boxes = row['states'], np.array(row['camera']), setup['boxes']
        rec = dict(frame=frame, timestamp=row['timestamp'], phase=phase)
        for role in ROLES:
            state = states[role]
            check(
                state['id'] == setup['ids'][role] and state['type'] == MODEL, f'{frame}: world identity changed'
            )
            matrix = np.array(state['transform'])
            expected = [18, 0, Z] if role == 'target' else [8, offset, Z]
            check(np.allclose(matrix[:3, 3], expected, rtol=0, atol=0.02), f'{frame}: wrong {role} pose')
            rects = list(rectangles(role, matrix, camera, boxes[role], intrinsics))
            bundles = row['rays'][role]
            check(
                len(bundles) == len(rects) and all(len(b) == 5 for b in bundles),
                f'{frame}: incomplete geometry',
            )
            patches = []
            blocked_patches = 0
            for rect, rays in zip(rects, bundles):
                owners = ray_owners(rays, states, boxes)
                blocked_patches += owners == {'blocker'}
                if owners != {role}:
                    continue
                left, top, right, bottom = rect
                check(0 <= left < right <= SIZE[0] and 0 <= top < bottom <= SIZE[1], 'ROI outside frame')
                region = np.s_[top:bottom, left:right]
                if role not in codes:
                    check(phase == 'before', f'{frame}: initial identity missing')
                    selected = labels[region][tags[region] == CAR]
                    check(len(selected) >= 99, f'{frame}: missing vehicle in calibrated ROI')
                    codes[role] = Counter(selected.tolist()).most_common(1)[0][0]
                mask = (tags[region] == CAR) & (labels[region] == codes[role])
                check(mask.size >= 100 and mask.mean() >= 0.99, f'{frame}: {role} ROI purity {mask.mean():.3f}')
                patches.append(float(mask.mean()))
            if role == 'target' and phase == 'hidden':
                check(blocked_patches == len(rects), f'{frame}: geometry does not confirm complete occlusion')
            else:
                check(bool(patches), f'{frame}: {role} has no geometrically visible interior patch')
            rec.update(
                {
                    role + '_world_id': state['id'],
                    role + '_instance': codes[role],
                    role + '_rois': len(patches),
                    role + '_min_purity': min(patches, default=None),
                    role + '_pixels': int(np.count_nonzero((tags == CAR) & (labels == codes[role]))),
                }
            )
        check(codes['target'] != codes['blocker'], f'{frame}: same code for two world actors')
        if phase == 'hidden':
            check(np.count_nonzero(labels == codes['target']) == 0, f'{frame}: hidden target pixels remain')
        metrics.append(rec)
    baseline = metrics[0]['target_pixels']
    for r in metrics:
        if r['phase'] in ('enter', 'leave'):
            check(0 < r['target_pixels'] < baseline * 0.97, f'{r["frame"]}: missing partial occlusion')
    if corrupt:
        raise RuntimeError(f'{corrupt} incorrectly passed all checks')
    with (root / 'measurements.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=metrics[0])
        writer.writeheader()
        writer.writerows(metrics)
    return dict(
        passed=True,
        frames=len(metrics),
        first_frame=frames[0],
        last_frame=frames[-1],
        max_clock_offset_s=max(abs(float(p['timestamp']) - t) for p, t in zip(poses, times)),
        actor_ids=setup['ids'],
        instance_codes=codes,
        phases=dict(Counter(r['phase'] for r in metrics)),
        min_visible_purity=min(r[k + '_min_purity'] for r in metrics for k in ROLES if r[k + '_rois']),
        hidden_pixels=[r['target_pixels'] for r in metrics if r['phase'] == 'hidden'],
        target_pixels=[r['target_pixels'] for r in metrics],
    )


def verify(root):
    report = evaluate(root)
    report['negative_controls'] = {}
    for fault in ('copy', 'swap'):
        try:
            evaluate(root, corrupt=fault)
        except ValueError as exc:
            report['negative_controls'][fault] = str(exc)
    check(len(report['negative_controls']) == 2, 'Expected both identity faults to fail')
    write_json(root / 'acceptance.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--record', action='store_true')
    parser.add_argument('--port', type=int, default=2000)
    args = parser.parse_args()
    if args.record:
        capture(args.recording, args.port)
    print(json.dumps(verify(args.recording), indent=2))
