"""Check RT ray distances, sky and two car instances on a dedicated CARLA 1.0 server."""
import argparse
import math
import sys
from contextlib import ExitStack
from pathlib import Path

import carla
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))

from config.config_manager import ConfigManager
from config.sensor_catalog import RT_DISTANCE_FORMAT, RT_INSTANCE_FORMAT, rt_lens_attributes
from core.batch_plan import atomic_json
from core.semantic_palette import TAG_BY_NAME
from core.verification import validate_observation
from core.verification.cameras import read_distance, read_instance
from core.verification.checks import check
from recorder.actor_factory import SENSOR_WRITERS
from recorder.infrastructure import Infrastructure
from recorder.render_server import launch
from tests.validate_rt_lens import directions
from tools.quality.trajectory import project

CONFIG = 'config/examples/town10hd_rt_lens.yaml'
NAMES = ('fisheye_front', 'distance_front', 'instance_front')
HOST = '127.0.0.1'
COUNT = 4
STEP = .05


def xyz(point):
    return [point.x, point.y, point.z]


def patch(x, y):
    return np.s_[y-4:y+5, x-4:x+5]


def setup(world, cleanup, out, specs):
    """Place the front triplet above the town facing a 6 m cube and two stationary cars."""
    library = world.get_blueprint_library()

    def spawn(bp, pose):
        actor = world.spawn_actor(bp, pose)
        cleanup.callback(actor.destroy)
        return actor

    mount = carla.Transform(carla.Location(0, 0, 150.73))
    bp = library.find('static.prop.mesh')
    bp.set_attribute('mesh_path', '/Engine/BasicShapes/Cube.Cube')
    bp.set_attribute('scale', '6')
    cube = spawn(bp, carla.Transform(carla.Location(8, 0, mount.location.z)))
    cars = []
    for y in (-7, 7):
        rotation = carla.Rotation(yaw=math.degrees(math.atan2(y, 6)))
        car = spawn(library.find('vehicle.tesla.model3'), carla.Transform(carla.Location(6, y, 150), rotation))
        car.set_simulate_physics(False)
        cars.append(car)

    rig = Infrastructure(0, 'stand', str(out), mount)
    writers = {}
    for name in NAMES:
        spec = rt_lens_attributes(specs[name])
        bp = library.find(spec['type'])
        for key, value in spec.items():
            if key not in ('name', 'type', 'spawn_point'):
                bp.set_attribute(key, str(value))
        actor = spawn(bp, mount)
        cleanup.callback(actor.stop)
        writers[name] = SENSOR_WRITERS[spec['type']](actor.id, name, str(out), rig, actor)
        writers[name].begin_warmup()
    for _ in range(12):
        world.tick()
    return mount.location, cube, cars, writers


def references(world, origin, cube, cars, info, result):
    """Project known geometry independently of the saved distances and instance codes."""
    check((info['width'], info['height']) == (640, 480), 'Reference pixels require 640x480')
    rays = directions(info, step=1)[2]
    bounds = cube.bounding_box
    face = cube.get_transform().transform(bounds.location - carla.Location(x=bounds.extent.x))
    depth = face.x - origin.x
    check(abs(depth - 5) < .001, 'Reference face is not at 5 m')
    result.update(lens=info, origin=xyz(origin), face=xyz(face), half_extent=xyz(bounds.extent), planes=[], cars=[])
    planes = []
    for x in (320, 251, 429):
        y = 240
        ray = rays[y, x]
        # Optical right/down/forward to CARLA forward/right/up at the zero-rotation mount.
        direction = carla.Vector3D(float(ray[2]), float(ray[0]), float(-ray[1]))
        hits = world.cast_ray(origin, carla.Location(origin + direction * 12.))
        hit = hits[0].location if hits else None
        expected = float(depth / ray[2])
        result['planes'].append(dict(x=x, y=y, angle_deg=math.degrees(math.acos(ray[2])),
                                     expected_m=expected, cast_hit=xyz(hit) if hit else None))
        check(hit and abs(hit.distance(origin) - expected) < .03, f'Collision ray missed face at x={x}')
        roi = patch(x, y)
        planes.append((roi, depth / rays[roi][:, :, 2]))
    for car in cars:
        bb = car.bounding_box
        rear = car.get_transform().transform(carla.Location(bb.location.x - bb.extent.x + .13, 0, .69))
        delta = rear - origin
        uv, visible = project(np.array([[delta.y, -delta.z, delta.x]]), info)
        x, y = np.rint(uv[0]).astype(int).tolist()
        check(visible[0] and 4 <= x < 636 and 4 <= y < 476, 'Rear panel outside view')
        result['cars'].append(dict(id=car.id, model=car.type_id, pose=car.get_transform().get_matrix(),
                                   rear_world=xyz(rear), xy=[x, y]))
    return planes


def measure(out, row, planes, cars):
    distance = read_distance(out / 'distance_front' / row['distance_front_file'], 480, 640)
    tags, ids = read_instance(out / 'instance_front' / row['instance_front_file'], 480, 640)
    sky = (tags == RT_INSTANCE_FORMAT['miss_class']) & (ids == RT_INSTANCE_FORMAT['miss_instance'])
    missed = distance == RT_DISTANCE_FORMAT['miss_value']
    row.update(sky_patch_hits=int((sky & missed)[4:24, 310:330].sum()), missed_rays=int(missed.sum()),
               sky_mismatches=int(np.count_nonzero(sky != missed)), car_roi=[],
               plane_errors_m=[float(np.median(abs(distance[r] - expected))) for r, expected in planes])
    for car in cars:
        x, y = car['xy']
        roi = patch(x, y)
        key = int(ids[y, x])
        fraction = np.mean((tags[roi] == TAG_BY_NAME['Car']) & (ids[roi] == key))
        row['car_roi'].append(dict(key=key, car_fraction=float(fraction)))


def verify(rows):
    check(len(rows) == COUNT, 'Incomplete reference sequence')
    check(np.allclose(np.diff([r['timestamp'] for r in rows]), STEP, atol=1e-6, rtol=0), 'World time drift')
    for row in rows:
        frame = row['frame']
        check(row['sky_patch_hits'] == 400 and row['sky_mismatches'] <= .001 * 640 * 480, f'{frame}: sky mismatch')
        check(max(row['plane_errors_m']) <= .15, f'{frame}: plane distance mismatch')
        cars = row['car_roi']
        check(len({c['key'] for c in cars}) == 2 and min(c['car_fraction'] for c in cars) >= .99,
              f'{frame}: same-class car regions not distinct')
        check(cars == rows[0]['car_roi'], f'{frame}: unstable instance key')


def capture(out, result):
    request = ConfigManager().load_request(ROOT / CONFIG)
    result['config_sha256'] = request.sha256
    specs = {s['name']: s for s in request.config['actors'][0]['sensors']}
    with launch(out, HOST, result['port'], 'capture'), ExitStack() as cleanup:
        client = carla.Client(HOST, result['port'])
        client.set_timeout(120)
        world = client.load_world('Town10HD_Opt')
        result.update(client=client.get_client_version(), server=client.get_server_version(), map=world.get_map().name)
        check(result['client'] == result['server'] == '1.0', 'CARLA 1.0 required')
        cleanup.callback(world.apply_settings, world.get_settings())
        settings = world.get_settings()
        settings.synchronous_mode, settings.fixed_delta_seconds = True, STEP
        world.apply_settings(settings)
        world.set_weather(carla.WeatherParameters.ClearNoon)
        origin, cube, cars, writers = setup(world, cleanup, out, specs)
        first = world.get_snapshot().frame + 1
        for writer in writers.values():
            writer.begin_sampling(first, 1)
        info = writers['fisheye_front'].get_camera_info()
        check(all(w.get_camera_info() == info for w in writers.values()), 'Inconsistent calibration')
        planes = references(world, origin, cube, cars, info, result)
        for expected in range(first, first + COUNT):
            frame = world.tick()
            snap = world.get_snapshot()
            check(frame == snap.frame == expected, 'World frame mismatch')
            row = dict(frame=frame, timestamp=snap.timestamp.elapsed_seconds)
            for name, writer in writers.items():
                saved = writer.save_to_disk(frame, row['timestamp'])
                row[name + '_file'] = saved['file']
                if 'raw_sha256' in saved:
                    row[name + '_raw_sha256'] = saved['raw_sha256']
                validate_observation(specs[name]['type'], out / name, row, name)
            measure(out, row, planes, result['cars'])
            result['frames'].append(row)
            atomic_json(out / 'result.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New directory for raw frames and result.json')
    parser.add_argument('--port', type=int, default=3720, help='Local CARLA RPC port (default: 3720)')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    result = dict(passed=False, frames=[], port=args.port, config=CONFIG)
    try:
        capture(out, result)
        verify(result['frames'])
        result['passed'] = True
    except Exception as exc:
        result['error'] = repr(exc)
        raise
    finally:
        atomic_json(out / 'result.json', result)
        print('passed:', result['passed'], out / 'result.json')


if __name__ == '__main__':
    main()
