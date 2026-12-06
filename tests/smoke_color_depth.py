"""Record or replay three physical diffuse colour patches and metric depth targets on a dedicated CARLA 1.0 server."""
import argparse
import csv
import json
import math
from contextlib import ExitStack
from pathlib import Path
import sys

import carla
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.recording_index import indexed_file
from recorder.camera import DepthCamera, RgbCamera
from recorder.infrastructure import Infrastructure
from tests.sensor_acceptance_cameras import depth_metres
from tests.validate_sensor_recording import aligned_rows, check, csv_rows

SIZE = (640, 320)
FOV = 70
STEP = .05
COUNT = 8
MATERIALS = {'red': (255, 0, 0), 'green': (0, 255, 0), 'blue': (0, 0, 255)}
BOARD = 'static.prop.creasedbox01'
NAMES = ('rgb', 'depth_5m', 'depth_15m')


def xyz(point):
    return [point.x, point.y, point.z]


def rgb_roi(camera_matrix, centre):
    # CARLA coordinates in camera space: forward, right, up.
    forward, right, up, _ = np.linalg.solve(camera_matrix, [*centre, 1.0])
    focal = SIZE[0] / (2 * math.tan(math.radians(FOV / 2)))
    x = round(SIZE[0] / 2 + focal * right / forward)
    y = round(SIZE[1] / 2 - focal * up / forward)
    check(forward > 0 and 10 <= x <= SIZE[0] - 10 and 10 <= y <= SIZE[1] - 10, 'Colour target outside view')
    return x, y


def capture(root, port):
    client = carla.Client('127.0.0.1', port)
    client.set_timeout(90)
    check(client.get_client_version() == client.get_server_version() == '1.0', 'CARLA 1.0 required')
    world = client.get_world()
    if world.get_map().name.rsplit('/', 1)[-1] != 'Town10HD_Opt':
        world = client.load_world('Town10HD_Opt')
    root.mkdir(parents=True, exist_ok=False)
    library = world.get_blueprint_library()
    with ExitStack() as cleanup:
        previous = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode, settings.fixed_delta_seconds = True, STEP
        world.apply_settings(settings)
        cleanup.callback(world.apply_settings, previous)
        cleanup.callback(world.set_weather, world.get_weather())
        world.set_weather(carla.WeatherParameters.ClearNoon)

        def spawn(bp, location, rotation=None):
            actor = world.spawn_actor(bp, carla.Transform(location, rotation or carla.Rotation()))
            cleanup.callback(actor.destroy)
            return actor

        patches = {}
        for i, (name, colour) in enumerate(MATERIALS.items()):
            panel = spawn(library.find(BOARD), carla.Location(0, 1.1 * (i - 1), 120))
            texture = carla.TextureColor(2, 2)
            for u in range(2):
                for v in range(2):
                    texture.set(u, v, carla.Color(*colour, 255))
            panel.apply_texture(carla.MaterialParameter.Diffuse, texture)
            world.tick()  # Read the published actor transform after its first world snapshot.
            bounds = panel.bounding_box
            centre = panel.get_transform().transform(bounds.location + carla.Location(z=bounds.extent.z))
            patches[name] = dict(actor=panel.id, blueprint=panel.type_id, rgb=colour, material='Diffuse',
                                 top_centre=xyz(centre), half_extent=xyz(bounds.extent))
        centre = carla.Location(*patches['green']['top_centre'])
        poses = {'rgb': (centre + carla.Location(z=2.5), carla.Rotation(pitch=-90))}
        bp = library.find('static.prop.mesh')
        bp.set_attribute('mesh_path', '/Engine/BasicShapes/Cube.Cube')
        bp.set_attribute('scale', '4')
        cube = spawn(bp, carla.Location(30, 10, 125))
        world.tick()
        bounds = cube.bounding_box
        face = cube.get_transform().transform(bounds.location - carla.Location(x=bounds.extent.x))
        for distance in (5, 15):
            poses[f'depth_{distance}m'] = (face - carla.Location(x=distance), carla.Rotation())

        rig = Infrastructure(0, 'target_reference', str(root), carla.Transform())
        writers, cameras = {}, {}
        for name, (location, rotation) in poses.items():
            is_rgb = name == 'rgb'
            typ = 'sensor.camera.rgb' if is_rgb else 'sensor.camera.depth'
            bp = library.find(typ)
            attrs = dict(image_size_x=SIZE[0], image_size_y=SIZE[1], fov=FOV)
            if is_rgb:
                attrs['enable_postprocess_effects'] = 'false'
            for key, value in attrs.items():
                bp.set_attribute(key, str(value))
            actor = spawn(bp, location, rotation)
            factory = RgbCamera if is_rgb else DepthCamera
            writers[name] = factory(actor.id, name, str(root), rig, actor)
            cleanup.callback(actor.stop)
            cameras[name] = dict(blueprint=typ, attributes=dict(actor.attributes), actor=actor.id)
        for _ in range(16):
            world.tick()

        # Verify the collision face independently at the center and four corners encompassing the depth ROIs.
        rays = []
        for dy, dz in ((0, 0), (-.45, -.45), (-.45, .45), (.45, -.45), (.45, .45)):
            start = face + carla.Location(x=-16, y=dy, z=dz)
            hits = world.cast_ray(start, start + carla.Location(x=18))
            check(hits and abs(hits[0].location.x - face.x) < .03, 'Independent ray missed cube front face')
            rays.append(xyz(hits[0].location))
        setup = dict(server=client.get_server_version(), client=client.get_client_version(), map=world.get_map().name,
                     weather='ClearNoon', step=STEP, warmup=16, patches=patches, cameras=cameras,
                     cube=dict(actor=cube.id, mesh='/Engine/BasicShapes/Cube.Cube', face=xyz(face),
                               half_extent=xyz(bounds.extent), collision_hits=rays))
        (root / 'setup.json').write_text(json.dumps(setup, indent=2) + '\n')
        rows = []
        for _ in range(COUNT):
            frame = world.tick()
            snap = world.get_snapshot()
            check(frame == snap.frame, 'World clock changed while capturing')
            stamp = snap.timestamp.elapsed_seconds
            row = dict(frame=frame, timestamp=stamp)
            for name, writer in writers.items():
                state = snap.find(cameras[name]['actor'])
                row[name + '_matrix'] = json.dumps(state.get_transform().get_matrix())
                row[name + '_file'] = writer.save_to_disk(frame, stamp)['file']
            rows.append(row)
        with (root / 'frames.csv').open('w', newline='') as stream:
            out = csv.DictWriter(stream, fieldnames=rows[0])
            out.writeheader()
            out.writerows(rows)


def check_chart(image, matrix, patches, frame):
    result = {}
    for channel, (name, colour) in enumerate(MATERIALS.items()):
        patch = patches[name]
        check(patch['blueprint'] == BOARD and patch['material'] == 'Diffuse'
              and tuple(patch['rgb']) == colour, 'Changed reference colour')
        x, y = rgb_roi(matrix, patch['top_centre'])
        medians = np.median(image[y-10:y+10, x-10:x+10, :3], axis=(0, 1))[::-1]
        margin = float(medians[channel] - max(np.delete(medians, channel)))
        swapped = medians[::-1]
        bad_margin = float(swapped[channel] - max(np.delete(swapped, channel)))
        check(margin >= 20, f'{frame}/{name}: colour margin {margin}')
        check(channel == 1 or bad_margin < 20, f'{frame}/{name}: swapped R/B passed')
        result[name] = dict(roi_centre=[x, y], median_rgb=medians.tolist(), margin=margin, swapped_margin=bad_margin)
    return result


def check_depth(image, matrix, face, name, frame):
    nominal = 5 if name == 'depth_5m' else 15
    check(np.allclose(matrix[:3, 0], [1, 0, 0], atol=1e-5), 'Camera not normal to reference face')
    reference = float(face[0] - matrix[0, 3])
    check(abs(reference - nominal) < .001 and np.allclose(matrix[1:3, 3], face[1:], atol=.001),
          f'{frame}/{name}: reference geometry changed')
    x, y = SIZE[0] // 2, SIZE[1] // 2
    roi = image[y-10:y+10, x-10:x+10]
    measured = float(np.median(depth_metres(roi)))
    swapped = float(np.median(depth_metres(roi[:, :, [2, 1, 0]])))
    error = abs(measured - reference)
    check(error <= .10 and abs(swapped - reference) > .10, f'{frame}/{name}: depths {measured}, {swapped}')
    return dict(reference_m=reference, median_m=measured, error_m=error, swapped_m=swapped)


def verify(root):
    setup = json.loads((root / 'setup.json').read_text())
    rows = csv_rows(root / 'frames.csv')
    frames, stamps = [int(row['frame']) for row in rows], [float(row['timestamp']) for row in rows]
    check(len(rows) == COUNT and frames == list(range(frames[0], frames[0] + COUNT)), 'Incomplete frame sequence')
    check(np.allclose(np.diff(stamps), STEP, atol=1e-6, rtol=0), 'Unexpected world timestamp interval')
    check(setup['server'] == setup['client'] == '1.0', 'Not a CARLA 1.0 recording')
    for name in NAMES:
        aligned_rows(root / name / 'poses.csv', frames, stamps)
        meta = json.loads((root / name / 'sensor_metadata.json').read_text())
        camera = setup['cameras'][name]
        attrs = camera['attributes']
        check(meta['carla_actor_id'] == camera['actor'] and meta['sensor_type'] == camera['blueprint'],
              f'{name}: camera identity changed')
        check((int(attrs['image_size_x']), int(attrs['image_size_y'])) == SIZE and float(attrs['fov']) == FOV,
              f'{name}: reference intrinsics changed')
    cube = setup['cube']
    face = np.asarray(cube['face'])
    hits = np.asarray(cube['collision_hits'])
    check(hits.shape == (5, 3) and np.max(np.abs(hits[:, 0] - face[0])) < .03, 'Unconfirmed reference plane')
    check(setup['cameras']['rgb']['attributes']['enable_postprocess_effects'] == 'false', 'Variable exposure')
    results = []
    for frame, row in zip(frames, rows):
        item = dict(frame=frame, timestamp=float(row['timestamp']), colours={}, depths={})
        for name in NAMES:
            matrix = np.array(json.loads(row[name + '_matrix']))
            image = cv2.imread(str(indexed_file(root / name, row[name + '_file'], frame, name)), cv2.IMREAD_UNCHANGED)
            check(image is not None and image.shape[:2] == SIZE[::-1] and image.dtype == np.uint8,
                  f'{frame}/{name}: invalid native PNG')
            if name == 'rgb':
                item['colours'] = check_chart(image, matrix, setup['patches'], frame)
            else:
                item['depths'][name] = check_depth(image, matrix, face, name, frame)
        results.append(item)
    report = dict(passed=True, frames=results)
    (root / 'acceptance.json').write_text(json.dumps(report, indent=2) + '\n')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--record', action='store_true')
    parser.add_argument('--port', type=int, default=2000)
    args = parser.parse_args()
    if args.record:
        capture(args.directory.resolve(), args.port)
    result = verify(args.directory.resolve())
    print(f'{len(result)} RGB colour charts and {2*len(result)} depth frames passed: {args.directory}/acceptance.json')
