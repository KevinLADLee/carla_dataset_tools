"""Acceptance test for the Town10HD population example and two short seeded repeats."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.recording_reader import RecordingReader
from core.verification import verify_recording
from core.verification.checks import check


def xy(point):
    return point['x'], point['y']


def signature(actors):
    # IDs belong to the current episode. Compare spawn inputs across episodes.
    return [{k: v for k, v in actor.items() if k not in ('actor_id', 'controller_id')} for actor in actors]


def measure(path, *, full):
    verified = verify_recording(path)
    check(verified['passed'], verified['error'])
    run = RecordingReader(path)
    meta = run.manifest
    check(meta['map'] == 'Town10HD_Opt' and meta['weather'] == 'ClearNoon'
          and run.count >= (120 if full else 2) and run.step == 1 and run.interval == .05,
          f'{path}: expected consecutive 20 Hz Town10HD frames')
    check(Counter(verified['sensor_types'].values()) == {'sensor.camera.rt_lens': 6, 'sensor.lidar.hss_lidar': 1}
          and 'visibility_probes' not in meta, f'{path}: unexpected sensor suite or probes')
    background, people = meta['background_traffic'], meta['pedestrians']
    cars = background['actors']
    walkers = list(people['actors'].values())
    check(len(cars) == 8 and len(walkers) == 12 and all(c['random'] for c in cars)
          and not run.config['pedestrians'].get('crossings') and background['radius_m'] == 85
          and people['radius_m'] == 70, f'{path}: wrong population')
    ego = run.actor_metadata('ego_vehicle')['carla_actor_id']
    car_ids = [c['actor_id'] for c in cars]
    walker_ids = [p['actor_id'] for p in walkers]
    ids = {ego, *car_ids, *walker_ids}
    lengths = dict.fromkeys(ids, 0.)
    peaks = dict.fromkeys(ids, 0.)
    first, last, stamps = {}, {}, {}
    offset = 0.
    for group in run.frame_groups():
        stamps[group.frame] = group.timestamp
        for obs in group.actors['ego_vehicle'].observations.values():
            offset = max(offset, abs(float(obs.pose['timestamp']) - group.timestamp))
        for obj in group.objects:
            key = obj.carla_id
            if key in ids:
                offset = max(offset, abs(obj.timestamp - group.timestamp))
                point = obj.transform.location.get_vector().ravel()
                first.setdefault(key, point[:2].tolist())
                step = math.dist(point, last.get(key, point))
                lengths[key] += step
                peaks[key] = max(peaks[key], step)
                last[key] = point

    for filename in ('ego_vehicle/vehicle_status.csv', 'pedestrian_tracks.csv', 'traffic_light_states.csv'):
        with (path / filename).open(newline='') as stream:
            for row in csv.DictReader(stream):
                offset = max(offset, abs(float(row['timestamp']) - stamps[int(row['frame'])]))
    check(offset <= 1e-6, f'{path}: clock offset {offset}')
    check(not full or lengths[ego] > 1., f'{path}: ego did not move')
    result = dict(path=str(path.resolve()), sha256=verified['config_sha256'], frames=run.count,
                  first=run.first_frame, last=run.last_frame, observations=verified['sensor_observations'],
                  traffic_light_states=verified['traffic_light_observations'], max_clock_offset_s=offset,
                  ego_distance_m=lengths[ego], ego_max_step_m=peaks[ego])
    check(peaks[ego] <= 3., f'{path}: ego discontinuity')
    for name, spec, actors, keys, limit in [('vehicles', background, cars, car_ids, 3.),
                                            ('pedestrians', people, walkers, walker_ids, .5)]:
        moving = sum(lengths[i] > 1. for i in keys)
        peak = max(peaks[i] for i in keys)
        check(peak <= limit, f'{path}: {name} discontinuity {peak} m')
        check(not full or moving * 2 >= len(keys), f'{path}: too few moving {name}')
        result[name] = dict(seed=spec['seed'], attempts=spec['attempts'], spawned=len(keys),
                            max_radius_m=max(math.dist(xy(a['start']), xy(spec['origin'])) for a in actors),
                            first_world_xy=[first[i] for i in keys],
                            max_first_world_radius_m=max(math.dist(first[i], xy(spec['origin'])) for i in keys),
                            moved_over_1m=moving, max_step_m=peak, distance_m={i: lengths[i] for i in keys})
    return result, dict(vehicles=signature(cars), pedestrians=signature(walkers))


def compare(main, repeat, other):
    primary, baseline = measure(main, full=True)
    replay, same = measure(repeat, full=False)
    changed, alternate = measure(other, full=False)
    for kind in baseline:
        check(primary[kind]['seed'] == replay[kind]['seed'] != changed[kind]['seed'],
              f'{kind}: expected a repeat and a different seed')
        check(baseline[kind] == same[kind], f'{kind}: same seed produced different starts, models or goals')
        starts = zip(primary[kind]['first_world_xy'], replay[kind]['first_world_xy'], strict=True)
        primary[kind]['max_repeat_first_xy_error_m'] = max(math.dist(p, q) for p, q in starts)
        check(primary[kind]['max_repeat_first_xy_error_m'] <= .01, f'{kind}: first world positions changed')
        check({xy(a['start']) for a in baseline[kind]} != {xy(a['start']) for a in alternate[kind]},
              f'{kind}: changing the seed did not change spawn locations')
    return dict(passed=True, same_seed_matches=True, different_seed_changes_starts=True,
                main=primary, repeat=replay, other=changed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('main', 'repeat', 'other'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(**vars(args)), indent=2, allow_nan=False))
