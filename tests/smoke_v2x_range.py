"""Exercise native CAM and custom radio reception on both sides of CARLA 1.0's range limit."""
import argparse
import base64
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import json
import math
from pathlib import Path
import queue
import shutil
import sys
import tempfile
import time

import carla

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recorder.v2x_sensor import CustomV2XSensor, V2XSensor
from tests.sensor_acceptance_nonvisual import CAM, CUSTOM, _v2x
from tests.validate_sensor_recording import check

RADIOS = {'cam': (CAM, V2XSensor), 'custom': (CUSTOM, CustomV2XSensor)}
PEER = {'a': 'b', 'b': 'a'}
CHANNEL = dict(filter_distance='35', transmit_power='30', receiver_sensitivity='-99',
               use_etsi_fading='false', custom_fading_stddev='0', path_loss_model='winner',
               scenario='urban', channel_id='controlled-range', sensor_tick='0')
STEP = 0.1
PHASES = [('near', 34.0, 24), ('far', 36.0, 24), ('return', 34.0, 24)]
GUARD = 12


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def read_json(path):
    return json.loads(path.read_text())


def xyz(location):
    return [location.x, location.y, location.z]


def payload(sender, sequence, issued_after):
    text = f'range/{sender}/{sequence}/{issued_after}'.encode()
    return text + (b'\xff\x00' if sequence % 2 else b'')


def receive_until_fence(receiver, first, last):
    events = defaultdict(list)
    ledger = []
    previous = -1
    deadline = time.monotonic() + 15
    while True:
        try:
            event = receiver.queue.get(timeout=max(0., deadline - time.monotonic()))
        except queue.Empty as exc:
            raise RuntimeError(f'{receiver.name} stream ended at {previous} before crossing final frame {last}') from exc
        check(event.frame >= previous, f'{receiver.name}: out-of-order native stream')
        previous = event.frame
        if event.frame >= first:
            ledger.append(dict(frame=event.frame, timestamp=event.timestamp, count=event.get_message_count()))
        if event.frame > last:
            return events, ledger
        if event.frame >= first:
            events[event.frame].append(event)


def capture(root, port, range_control=False):
    root.mkdir(parents=True, exist_ok=False)
    client = carla.Client('127.0.0.1', port)
    client.set_timeout(90)
    check(client.get_client_version() == client.get_server_version() == '1.0', 'CARLA 1.0 required')
    world = client.get_world()
    check(not list(world.get_actors().filter('vehicle.*')), 'Use a dedicated empty CARLA world')
    with ExitStack() as cleanup:
        old = world.get_settings()
        settings = world.get_settings()
        settings.fixed_delta_seconds = STEP
        settings.synchronous_mode = True
        world.apply_settings(settings)
        cleanup.callback(world.apply_settings, old)
        vehicles = {}
        writers = {}
        setup = dict(map=world.get_map().name, client=client.get_client_version(), server=client.get_server_version(),
                     step=STEP, range_control=range_control, stations={}, radios={})
        for station, x in [('a', 0.), ('b', PHASES[0][1])]:
            vehicle = world.spawn_actor(world.get_blueprint_library().find('vehicle.tesla.model3'),
                                        carla.Transform(carla.Location(x, 0, 150)))
            cleanup.callback(vehicle.destroy)
            vehicle.set_simulate_physics(False)
            vehicles[station] = vehicle
            setup['stations'][station] = vehicle.id
            for protocol, (kind, cls) in RADIOS.items():
                name = f'{station}_{protocol}'
                bp = world.get_blueprint_library().find(kind)
                attrs = dict(CHANNEL, filter_distance='37' if range_control else '35')
                if protocol == 'cam':
                    attrs.update(fixed_rate='true', gen_cam_min='0.1', gen_cam_max='0.1')
                for key, value in attrs.items():
                    bp.set_attribute(key, value)
                sensor = world.spawn_actor(bp, carla.Transform(carla.Location(z=2)), attach_to=vehicle)
                cleanup.callback(sensor.destroy)
                writers[name] = cls(sensor.id, name, str(root), None, sensor)
                cleanup.callback(sensor.stop)
                setup['radios'][name] = dict(type=kind, id=sensor.id, parent=sensor.parent.id,
                                             attributes=dict(sensor.attributes))
        for _ in range(6):
            world.tick()
        rows, guard_frames = [], []
        seq = 0
        for phase, distance, count in [*PHASES, ('guard', PHASES[-1][1], GUARD)]:
            if phase != 'guard':
                vehicles['b'].set_transform(carla.Transform(carla.Location(distance, 0, 150)))
            for _ in range(count):
                after = world.get_snapshot().frame
                sent = {}
                for station, vehicle in vehicles.items():
                    raw = payload(vehicle.id, seq, after)
                    msg = carla.CustomV2XBytes()
                    msg.set_bytes(raw)
                    writers[f'{station}_custom'].carla_actor.send(msg)
                    sent[station] = dict(issued_after_frame=after, sequence=seq,
                                         bytes_b64=base64.b64encode(raw).decode('ascii'))
                seq += 1
                frame = world.tick()
                snap = world.get_snapshot()
                check(frame == snap.frame == after + 1, 'Another client is ticking this world')
                if phase == 'guard':
                    guard_frames.append(frame)
                    continue
                positions = {key: xyz(snap.find(vehicle.id).get_transform().location)
                             for key, vehicle in vehicles.items()}
                positions.update({name: xyz(snap.find(w.carla_actor.id).get_transform().location)
                                  for name, w in writers.items()})
                rows.append(dict(frame=frame, timestamp=snap.timestamp.elapsed_seconds, phase=phase,
                                 positions=positions, custom_tx=sent))
        write_json(root / 'setup.json', setup)
        write_json(root / 'world_frames.json', rows)
        delivery = {}
        for name, writer in writers.items():
            events, ledger = receive_until_fence(writer, rows[0]['frame'], rows[-1]['frame'])
            check(ledger[-1]['frame'] in guard_frames, f'{name}: unexpected stream fence')
            delivery[name] = ledger
            folder = root / name
            folder.mkdir()
            for row in rows:
                # The native ordered stream has crossed the capture boundary. Persist every packet,
                # including late arrivals, with the production V2X decoder and its summary schema.
                writer._save_events(folder, row['frame'], row['timestamp'], events[row['frame']])
                writer._first_frame = False
        write_json(root / 'native_callbacks.json', delivery)


def verify(root):
    setup, rows, streams = (read_json(root / filename) for filename in
                            ('setup.json', 'world_frames.json', 'native_callbacks.json'))
    check(setup['server'] == setup['client'] == '1.0', 'Unexpected CARLA version')
    range_control = setup.get('range_control', False)
    expected_attributes = dict(CHANNEL, filter_distance='37' if range_control else '35')
    stations = setup['stations']
    check(set(stations) == set(PEER) and len(set(stations.values())) == 2, 'Expected two independent stations')
    phases = [p for p, distance, ticks in PHASES for _ in range(ticks)]
    check([row['phase'] for row in rows] == phases, 'Incorrect world phase schedule')
    frames = [row['frame'] for row in rows]
    check(frames == list(range(frames[0], frames[0] + len(frames))), 'World frames are discontinuous')
    clocks = {row['frame']: row['timestamp'] for row in rows}
    check(all(abs(clocks[b] - clocks[a] - STEP) <= 1e-6 for a, b in zip(frames, frames[1:])), 'World clock gap')
    fences, callback_counts = {}, {}
    for name in (f'{s}_{p}' for s in PEER for p in RADIOS):
        station, protocol = name.split('_')
        info = setup['radios'][name]
        attrs = info['attributes']
        metadata = read_json(root / name / 'sensor_metadata.json')
        check(metadata['attributes'] == attrs and metadata['carla_actor_id'] == info['id']
              and metadata['sensor_type'] == info['type'], f'{name}: persisted radio identity mismatch')
        check(info['parent'] == stations[station] and info['type'] == RADIOS[protocol][0], 'Incorrect radio identity')
        check(all(attrs[k] == v if k in {'channel_id', 'path_loss_model', 'scenario', 'use_etsi_fading'}
                  else math.isclose(float(attrs[k]), float(v)) for k, v in expected_attributes.items()), 'Unexpected radio settings')
        if protocol == 'cam':
            check(attrs['fixed_rate'] == 'true' and all(math.isclose(float(attrs[k]), .1, rel_tol=1e-5)
                  for k in ('gen_cam_min', 'gen_cam_max')), 'Unexpected CAM period')
        events = streams[name]
        ids = [event['frame'] for event in events]
        check(ids == sorted(ids) and all(f in clocks for f in ids[:-1]) and frames[-1] < ids[-1] <= frames[-1] + GUARD
              and events[-1]['count'] > 0, f'{name}: missing native fence')
        guard_time = clocks[frames[-1]] + (ids[-1] - frames[-1]) * STEP
        check(abs(events[-1]['timestamp'] - guard_time) < 1e-6, f'{name}: wrong native fence timestamp')
        by_frame = defaultdict(list)
        for event in events[:-1]:
            check(abs(clocks[event['frame']] - event['timestamp']) <= 1e-6, 'Native V2X clock mismatch')
            by_frame[event['frame']].append(event['count'])
        fences[name], callback_counts[name] = ids[-1], by_frame

    ledger = {}
    seen_custom = set()
    max_custom_delay = 0
    cam_origin, max_cam_error_ms = {}, 0
    counters = {p: Counter() for p, d, t in PHASES}
    first_frames, measurements, geometry = {}, [], {}
    near_formats = defaultdict(set)
    for i, row in enumerate(rows):
        frame, phase = row['frame'], row['phase']
        first_frames.setdefault(phase, frame)
        pos = row['positions']
        distance = math.dist(pos['a'], pos['b'])
        geometry.setdefault(phase, []).append(distance)
        expected_distance = next(d for p, d, n in PHASES if p == phase)
        check(abs(distance - expected_distance) < .02, f'{frame}: unexpected independent geometry')
        for station in PEER:
            tx = row['custom_tx'][station]
            data = base64.b64decode(tx['bytes_b64'], validate=True)
            check(tx['sequence'] == i and tx['issued_after_frame'] == frame - 1
                  and data == payload(stations[station], i, frame - 1), f'{frame}: wrong custom transmit log')
            ledger[(station, data)] = frame
        out_of_range = phase == 'far' and not range_control
        for station, other in PEER.items():
            for protocol, (kind, cls) in RADIOS.items():
                name = f'{station}_{protocol}'
                radio_distance = math.dist(pos[name], pos[f'{other}_{protocol}'])
                limit = float(setup['radios'][name]['attributes']['filter_distance'])
                check(abs(radio_distance - distance) < .02 and ((radio_distance > limit) if out_of_range
                      else (radio_distance < limit)), f'{frame}/{name}: radio geometry does not match phase')
                path = root / name / f'{frame:010d}.json'
                packet = read_json(path)
                _v2x(kind, path, frame, row['timestamp'], None)
                in_flight = 0
                for item in packet['messages']:
                    check(item['header']['Station ID'] == stations[other], f'{frame}/{name}: unexpected sender')
                    if protocol == 'cam':
                        # Generation Delta Time is a wrapping 16-bit millisecond clock.
                        # Compare elapsed generation and simulation time from the first receipt.
                        generation = item['message']['Generation Delta Time']
                        start, gen0 = cam_origin.setdefault(name, (row['timestamp'], generation))
                        elapsed_ms = round((row['timestamp'] - start) * 1000)
                        error_ms = abs((generation - gen0 - elapsed_ms + 32768) % 65536 - 32768)
                        check(error_ms <= 1, f'{frame}/{name}: stale CAM generation time')
                        max_cam_error_ms = max(max_cam_error_ms, error_ms)
                    else:
                        data = (base64.b64decode(item['message'], validate=True) if item.get('encoding') == 'base64'
                                else item['message'].encode())
                        tx_frame = ledger.get((other, data))
                        check(tx_frame is not None and tx_frame <= frame, f'{frame}/{name}: no matching sender payload')
                        check((name, data) not in seen_custom, f'{frame}/{name}: duplicate custom delivery')
                        seen_custom.add((name, data))
                        max_custom_delay = max(max_custom_delay, frame - tx_frame)
                        in_flight += tx_frame < first_frames[phase]
                        if not out_of_range:
                            near_formats[(phase, name)].add(item.get('encoding', 'utf-8'))
                # Report boundary packets separately, and reject any delivery in the measured far interval.
                check(not out_of_range or not packet['messages'], f'{frame}/{name}: out-of-range packet received')
                observed = callback_counts[name].get(frame, [])
                check(sum(observed) == packet['message_count'] and bool(observed) == (packet['observation'] == 'callback'),
                      f'{frame}/{name}: persisted packet differs from native callbacks')
                counters[phase][name] += packet['message_count']
                measurements.append(dict(frame=frame, timestamp=row['timestamp'], phase=phase, receiver=name,
                                         station_id=stations[station], peer_id=stations[other], distance_m=radio_distance,
                                         threshold_m=limit, callback_count=len(observed), messages=packet['message_count'],
                                         crossing_first_frame=frame == first_frames[phase], previous_phase_custom_packets=in_flight))
    for phase in (('near', 'far', 'return') if range_control else ('near', 'return')):
        check(all(counters[phase][name] > 0 for name in fences), f'{phase}: missing bidirectional reception')
        for station in PEER:
            check(near_formats[(phase, f'{station}_custom')] == {'utf-8', 'base64'}, f'{phase}: missing custom encoding')
    with (root / 'measurements.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=measurements[0])
        writer.writeheader()
        writer.writerows(measurements)
    report = dict(passed=True, range_control=range_control, filter_distance_m=float(expected_attributes['filter_distance']),
                  max_custom_delivery_delay_ticks=max_custom_delay, max_cam_relative_clock_error_ms=max_cam_error_ms,
                  map=setup['map'], frames=[frames[0], frames[-1]], first_frames=first_frames,
                  station_ids=stations, frames_per_phase={p:n for p,d,n in PHASES},
                  distance_m={p:[min(v), max(v)] for p,v in geometry.items()},
                  received=counters, fences=fences, callbacks={name:sum(map(len, counts.values()))
                  for name,counts in callback_counts.items()}, custom_tx_per_station=len(rows),
                  previous_phase_custom_packets=sum(r['previous_phase_custom_packets'] for r in measurements))
    write_json(root / 'acceptance.json', report)
    return report


def inject_out_of_range_packets(root):
    """Inject one plausible peer packet, keeping callback and power summaries internally consistent."""
    rows = read_json(root / 'world_frames.json')
    check(not read_json(root / 'setup.json').get('range_control'), 'Inject into a nominal 35 m capture')
    far = [row for row in rows if row['phase'] == 'far']
    target = far[len(far) // 2]
    faults = []
    for protocol, (_, cls) in RADIOS.items():
        name = 'a_' + protocol
        with tempfile.TemporaryDirectory() as temp:
            copied = Path(temp) / 'modified'
            shutil.copytree(root, copied)
            folder = copied / name
            candidates = [r for r in rows if r['phase'] == 'near']
            for row in reversed(candidates):
                sample = read_json(folder / f"{row['frame']:010d}.json")
                if sample['messages']:
                    message = sample['messages'][0]
                    break
            if protocol == 'custom':
                raw = base64.b64decode(target['custom_tx']['b']['bytes_b64'])
                message['message'] = raw.decode('utf8')
                message.pop('encoding', None)
            else:
                elapsed_ms = round(1000 * (target['timestamp'] - row['timestamp']))
                body = message['message']
                body['Generation Delta Time'] = (body['Generation Delta Time'] + elapsed_ms) % 65536

            frame = target['frame']
            path = folder / f'{frame:010d}.json'
            packet = read_json(path)
            check(packet['message_count'] == 0, 'Original far packet was nonempty')
            packet.update(observation='callback', messages=[message], message_count=1)
            write_json(path, packet)
            streams = read_json(copied / 'native_callbacks.json')
            streams[name].append(dict(frame=frame, timestamp=target['timestamp'], count=1))
            streams[name].sort(key=lambda event: event['frame'])
            write_json(copied / 'native_callbacks.json', streams)
            summary = folder / cls.summary_file
            with summary.open(newline='') as f:
                records = list(csv.DictReader(f))
            for record in records:
                if int(record['frame']) == frame:
                    record.update(message_count=1, avg_power=message['power'],
                                  min_power=message['power'], max_power=message['power'])
            with summary.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=records[0])
                writer.writeheader()
                writer.writerows(records)
            try:
                verify(copied)
            except ValueError as exc:
                check(str(exc) == f'{frame}/{name}: out-of-range packet received', str(exc))
                faults.append(dict(protocol=protocol, frame=frame, rejected=str(exc)))
            else:
                raise ValueError(f'Injected {protocol} out-of-range packet was accepted')
    write_json(root / 'negative_controls.json', faults)
    return faults


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--record', action='store_true')
    parser.add_argument('--port', type=int, default=2000)
    parser.add_argument('--widen-range', action='store_true',
                        help='matched positive control: repeat 34/36/34 m with a 37 m native threshold')
    parser.add_argument('--inject-faults', action='store_true', help='verify far-packet rejection on temporary copies')
    args = parser.parse_args()
    if args.record:
        capture(args.directory, args.port, args.widen_range)
    elif args.widen_range:
        parser.error('--widen-range applies to --record')
    print(json.dumps(verify(args.directory), indent=2))
    if args.inject_faults:
        print(json.dumps(inject_out_of_range_packets(args.directory), indent=2))
