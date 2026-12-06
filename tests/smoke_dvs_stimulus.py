"""Capture and replay three physical light pulses through CARLA 1.0 RGB/DVS cameras."""
import argparse
import csv
import json
import math
from pathlib import Path
import queue
import sys
import time
from contextlib import ExitStack

import carla
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recorder.camera import RgbCamera
from recorder.dvs_camera import DVSCamera
from recorder.infrastructure import Infrastructure
from tests.sensor_acceptance_cameras import _check_dvs
from tests.validate_sensor_recording import aligned_rows, check, csv_rows

MAP = 'Town02_Opt'
LIGHT = '465'
SIZE = (320, 256)
HOLD = 6
STEP = 0.05
# Camera aimed at the middle aspect. Use a fixed ROI for every frame, including baseline.
ROI = (100, 100, 220, 156)


def write_rows(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def matches_direction(brightening, on, off):
    return on > off if brightening else off > on


def capture(output, port):
    client = carla.Client('127.0.0.1', port)
    client.set_timeout(90)
    if not (client.get_server_version() == client.get_client_version() == '1.0'):
        raise RuntimeError('CARLA client and server 1.0 required')
    world = client.get_world()
    if world.get_map().name.rsplit('/', 1)[-1] != MAP:
        world = client.load_world(MAP)
    output.mkdir(parents=True, exist_ok=False)
    with ExitStack() as cleanup:
        previous = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = STEP
        cleanup.callback(world.apply_settings, previous)
        cleanup.callback(world.set_weather, world.get_weather())
        world.apply_settings(settings)
        world.set_weather(carla.WeatherParameters.ClearNight)
        light = world.get_traffic_light_from_opendrive_id(LIGHT)
        world.freeze_all_traffic_lights(True)
        cleanup.callback(world.freeze_all_traffic_lights, False)
        cleanup.callback(light.set_state, light.get_state())
        light.set_state(carla.TrafficLightState.Off)
        box, = light.get_light_boxes()
        target = box.location
        bearing = math.atan2(target.y - 219.10566, target.x - 22.3613)
        pose = carla.Transform(carla.Location(target.x - 4 * math.cos(bearing), target.y - 4 * math.sin(bearing),
                                              target.z), carla.Rotation(yaw=math.degrees(bearing)))
        rig = Infrastructure(1, 'stand', str(output), pose)
        sensors = []
        for name, kind, writer in [('rgb', 'rgb', RgbCamera), ('dvs', 'dvs', DVSCamera)]:
            bp = world.get_blueprint_library().find('sensor.camera.' + kind)
            attributes = dict(image_size_x=SIZE[0], image_size_y=SIZE[1], fov=18, enable_postprocess_effects='false')
            if name == 'dvs':
                attributes.update(positive_threshold=0.18, negative_threshold=0.18, sigma_positive_threshold=0,
                                  sigma_negative_threshold=0, use_log='true', refractory_period_ns=0)
            for k, v in attributes.items():
                bp.set_attribute(k, str(v))
            sensor = world.spawn_actor(bp, pose)
            cleanup.callback(sensor.destroy)
            sensors.append(writer(len(sensors) + 2, name, str(output), rig, sensor))
        rgb, dvs = sensors
        setup = dict(client=client.get_client_version(), server=client.get_server_version(), map=MAP,
                     opendrive_id=LIGHT, actor_id=light.id, weather='ClearNight', dt=STEP, roi_xyxy=ROI, hold=HOLD,
                     width=SIZE[0], height=SIZE[1], camera_to_world=pose.get_matrix(), warmup_ticks=15,
                     sensors={s.name: dict(s.carla_actor.attributes) for s in sensors})
        (output / 'setup.json').write_text(json.dumps(setup, indent=2) + '\n')
        for _ in range(setup['warmup_ticks']):
            world.tick()
        rows = []
        for phase in range(7):
            state = carla.TrafficLightState.Yellow if phase % 2 else carla.TrafficLightState.Off
            light.set_state(state)
            for j in range(HOLD):
                frame = world.tick()
                snapshot = world.get_snapshot()
                stamp = snapshot.timestamp.elapsed_seconds
                if snapshot.frame != frame or light.get_state() != state:
                    raise RuntimeError(f'Unexpected world frame or light state at {frame}')
                rgb.save_to_disk(frame, stamp)
                rows.append(dict(frame=frame, timestamp=stamp, phase=phase, phase_frame=j + 1, state=str(state),
                                 rgb_file=f'rgb/{frame:010d}.png', dvs_file='', dvs_callback=False))
        # A subsequent light pulse produces a real event packet past the last tested frame.
        # Its arrival fences earlier packets on the ordered DVS stream, including silent ticks.
        light.set_state(carla.TrafficLightState.Yellow)
        for _ in range(5):
            world.tick()
        packets = {}
        deadline = time.monotonic() + 45
        while True:
            packet = dvs.queue.get(timeout=max(0.0, deadline - time.monotonic()))
            if packet.frame > rows[-1]['frame']:
                setup['dvs_stream_fence_frame'] = packet.frame
                break
            if packet.frame >= rows[0]['frame']:
                if packet.frame in packets:
                    raise ValueError(f'Duplicate DVS packet for {packet.frame}')
                packets[packet.frame] = packet
        dvs.carla_actor.stop()
        # Replay native packets in frame order through the same writer as the production recorder.
        dvs.queue = queue.Queue()
        for row in rows:
            packet = packets.get(row['frame'])
            if packet is not None:
                dvs.queue.put(packet)
                saved = dvs.save_to_disk(row['frame'], row['timestamp'])
                row.update(dvs_file='dvs/' + saved['file'], dvs_callback=True)
        write_rows(output / 'frames.csv', rows)
        (output / 'setup.json').write_text(json.dumps(setup, indent=2) + '\n')


def evaluate(output):
    setup = json.loads((output / 'setup.json').read_text())
    width, height = setup['width'], setup['height']
    x1, y1, x2, y2 = setup['roi_xyxy']
    rows = csv_rows(output / 'frames.csv')
    frames = [int(r['frame']) for r in rows]
    check(len(rows) == 7 * HOLD and frames == list(range(frames[0], frames[0] + len(rows)))
          and setup['dvs_stream_fence_frame'] > frames[-1], 'Missing world frames or DVS stream fence')
    times = [float(row['timestamp']) for row in rows]
    check(np.allclose(np.diff(times), STEP, rtol=0, atol=1e-6), 'Nonuniform world clock')
    aligned_rows(output / 'rgb/poses.csv', frames, times)
    delivered = [row for row in rows if row['dvs_callback'] == 'True']
    aligned_rows(output / 'dvs/poses.csv', [int(r['frame']) for r in delivered],
                 [float(r['timestamp']) for r in delivered])
    check(setup['client'] == setup['server'] == '1.0' and setup['map'] == MAP and setup['opendrive_id'] == LIGHT,
          'Unexpected simulator or stimulus scene')
    attrs = setup['sensors']['dvs']
    check(float(attrs['sigma_positive_threshold']) == float(attrs['sigma_negative_threshold']) == 0
          and float(attrs['positive_threshold']) == float(attrs['negative_threshold']) == 0.18,
          'Unexpected DVS contrast/noise settings')
    check(all(a['enable_postprocess_effects'] == 'false' for a in setup['sensors'].values()),
          'Eye adaptation must be disabled for the light stimulus')
    metrics = []
    for i, row in enumerate(rows):
        stamp = float(row['timestamp'])
        phase = i // HOLD
        if (int(row['phase']) != phase or int(row['phase_frame']) != i % HOLD + 1
                or row['state'] != ('Yellow' if phase % 2 else 'Off')):
            raise ValueError(f"Unexpected phase at {row['frame']}")
        check(row['rgb_file'] == f'rgb/{frames[i]:010d}.png', f'RGB index mismatch at {frames[i]}')
        rgb = cv2.imread(str(output / row['rgb_file']))
        if rgb is None or rgb.shape[:2] != (height, width):
            raise ValueError(f"Missing RGB at {row['frame']}")
        gray = cv2.cvtColor(rgb[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        on = off = total = 0
        if (row['dvs_callback'] == 'True') != bool(row['dvs_file']):
            raise ValueError(f"Inconsistent sparse packet index at {row['frame']}")
        if row['dvs_file']:
            check(row['dvs_file'] == f'dvs/{frames[i]:010d}.npy', f'DVS index mismatch at {frames[i]}')
            path = output / row['dvs_file']
            total = _check_dvs(path, width, height, stamp)
            ev = np.load(path, allow_pickle=False)
            if total and ev['t'][0] * 1e-9 < stamp - setup['dt'] - 1e-6:
                raise ValueError(f"Event precedes native measurement interval at {row['frame']}")
            pol = ev['pol'][(ev['x'] >= x1) & (ev['x'] < x2) & (ev['y'] >= y1) & (ev['y'] < y2)]
            on = int(pol.sum())
            off = len(pol) - on
        metrics.append(dict(**row, roi_p95_gray=float(np.percentile(gray, 95)), on=on, off=off, total_events=total))
    write_rows(output / 'measurements.csv', metrics)
    windows = []
    rejected = 0
    for phase in range(1, 7):
        window = metrics[phase * HOLD:(phase + 1) * HOLD]
        before = metrics[phase * HOLD - 1]['roi_p95_gray']
        after = window[-1]['roi_p95_gray']
        on, off = (sum(row[k] for row in window) for k in ('on', 'off'))
        brightening = bool(phase % 2)
        # Reversing native polarity exchanges the ON/OFF counts without changing their timestamps.
        rejected += not matches_direction(brightening, off, on)
        windows.append(dict(phase=phase, state=window[0]['state'], frame_first=int(window[0]['frame']),
                            frame_last=int(window[-1]['frame']), on=on, off=off, rgb_before=before, rgb_after=after,
                            rgb_ok=after > before if brightening else after < before,
                            first_frame_on=window[0]['on'], first_frame_off=window[0]['off'],
                            polarity_ok=matches_direction(brightening, on, off)))
    passed = all(w['rgb_ok'] and w['polarity_ok'] for w in windows) and rejected == 6
    report = dict(passed=passed, frames=len(rows), first=frames[0], last=frames[-1],
                  callbacks=len(delivered), absent_callbacks=len(rows) - len(delivered),
                  baseline_roi_events=sum(row['on'] + row['off'] for row in metrics[:HOLD]), windows=windows,
                  inverted_polarity_windows_rejected=rejected)
    (output / 'acceptance.json').write_text(json.dumps(report, indent=2) + '\n')
    if not passed:
        raise ValueError(f'DVS stimulation failed. See {output}/acceptance.json')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--port', type=int, default=2000)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if not args.check_only:
        capture(args.output.resolve(), args.port)
    print(json.dumps(evaluate(args.output), indent=2))
