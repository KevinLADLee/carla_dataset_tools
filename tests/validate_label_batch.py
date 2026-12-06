"""Verify the migrated label readers on the Town10HD production batch, including isolated frame loss."""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.recording_index import LabelFrames, discover_recordings, sensor_catalog
from core.types import WorldLabels
from tests.validate_occlusion_recording import Box, instances, view
from tests.validate_pedestrian_recording import check, pose
from tools.viz_instance_segmentation import extract_instances


def check_gap(root, reader, actor):
    names = ('fisheye_front', 'instance_front', 'hss_lidar')
    frames = list(reader.clock)
    missing = frames[len(frames) // 2]
    # All links stay on the source filesystem. Omit one PNG only in the temporary directory.
    with TemporaryDirectory(dir=root.parent, prefix='.label-gap-') as directory:
        copy = Path(directory)
        (copy / actor).mkdir()
        for relative in ('dataset_info.json', 'master_index.csv', f'{actor}/sensor_index.csv'):
            os.link(root / relative, copy / relative)
        for name in names:
            dst = copy / actor / name
            dst.mkdir()
            src = reader.directories[name]
            os.link(src / 'poses.csv', dst / 'poses.csv')
            for f in frames:
                file = reader.index[f][name + '_file']
                if f != missing or name != 'instance_front':
                    os.link(src / file, dst / file)
        injected = LabelFrames(copy, actor, names)
        valid = 0
        for frame in frames:
            if frame == missing:
                try:
                    injected.read(frame)
                except ValueError as exc:
                    check(f'instance_front at frame {frame}: missing' in str(exc), str(exc))
                else:
                    raise ValueError(f'Accepted missing observation at {frame}')
                continue
            obs = injected.read(frame)
            check(obs['timestamp'] == reader.clock[frame], f'Clock changed at {frame}')
            for name, file in obs['files'].items():
                expected = reader.directories[name] / reader.index[frame][name + '_file']
                check(file.samefile(expected) and int(file.stem) == frame, f'{name} mismatched at {frame}')
            valid += 1
    return dict(sensor='instance_front', missing_frame=missing, valid_frames=valid,
                correct_frames_after_gap=len(frames) - frames.index(missing) - 1)


def audit(root):
    actor = 'ego_vehicle'
    sensors = sensor_catalog(root)[actor]
    reader = LabelFrames(root, actor, sensors, world=True)
    check(len(reader.clock) == 2400 and len(sensors) == 13, f'Unexpected Town10HD rig or duration in {root}')
    baseline = json.loads((root / 'occlusion_acceptance.json').read_text())
    check(all(baseline['checks'].values()), 'Invalid reference occlusion report')
    manifest = json.loads((root / 'dataset_info.json').read_text())
    walkers = {n: w['actor_id'] for n, w in manifest['pedestrians']['actors'].items()}
    tracks = defaultdict(dict)
    with (root / manifest['pedestrians']['trajectory_file']).open(newline='') as stream:
        for row in csv.DictReader(stream):
            frame, name = int(row['frame']), row['name']
            check(name not in tracks[frame], f'Duplicate trajectory {name} at {frame}')
            tracks[frame][name] = row
    check(set(tracks) == reader.clock.keys(), 'Trajectory frames disagree with master clock')

    # The archived report identifies events. Re-read raw pixels, poses and world boxes for evidence.
    probes = defaultdict(list)
    for event in baseline['events']:
        for frame in (event['joint_before'], event['joint_after']):
            probes[frame].append((event, True))
        for frame in range(event['hidden'][0], event['hidden'][1] + 1):
            probes[frame].append((event, False))
    vehicle_ids = set(baseline['vehicle_ids'].values()) - {baseline['vehicle_ids'][actor]}
    camera_info = {name: json.loads((directory / 'sensor_metadata.json').read_text())['camera_info']
                   for name, directory in reader.directories.items() if name != 'hss_lidar'}
    for frame, timestamp in reader.clock.items():
        obs = reader.read(frame)
        with obs['object_labels_path'].open('rb') as stream:
            world = WorldLabels(stream).load()
        people = {obj.carla_id: obj for obj in world if obj.label_type == 'pedestrian'}
        check(set(tracks[frame]) == walkers.keys(), f'Missing trajectory at {frame}')
        for name, aid in walkers.items():
            row, obj = tracks[frame][name], people[aid]
            check(int(row['actor_id']) == aid and obj.frame == frame and
                  max(abs(float(row['timestamp']) - timestamp), abs(obj.timestamp - timestamp)) <= 1e-6 and
                  np.allclose(pose(row)[1], obj.transform.location.get_vector().ravel(), rtol=0, atol=0.01),
                  f'{name}: track and world snapshot disagree at {frame}')
        for event, visible in probes.get(frame, ()):
            name, lens = event['person'], event['camera']
            ref = lens.replace('fisheye_', 'instance_', 1)
            raw = cv2.imread(str(obs['files'][ref]), cv2.IMREAD_UNCHANGED)
            pixels = instances(raw, camera_info[ref], camera_info[lens])
            boxes = {obj.carla_id: Box.from_object(obj) for obj in world if obj.carla_id in vehicle_ids}
            evidence = view(Box.from_object(people[walkers[name]]), boxes, pose(obs['poses'][lens]),
                            camera_info[ref], camera_info[lens], raw, pixels)
            code = baseline['instance_ids'][name]
            count, fraction = evidence['matches'].get(code, (0, 0.))
            check(evidence['coverage'] == 'common', f'{lens}: outside shared FOV at {frame}')
            if visible:
                shown = {m['instance_id']: m['pixel_count'] for m in extract_instances(raw) if m['tag_id'] == 12}
                tags, codes = reader.instance_mask(frame, ref)
                labelled = np.count_nonzero((tags == 12) & (codes == code))
                check(shown.get(code) == labelled == count and count >= 5 and fraction >= 0.8,
                      f'{lens}: walker {walkers[name]} failed to bind to instance {code} at {frame}')
            else:
                check(count == 0 and evidence['blocker'] in vehicle_ids and evidence['vehicle_pixels'] >= 5,
                      f'{lens}: missing foreground blocker at {frame}')
    return dict(run=root.name, frames=len(reader.clock), indexed_observations=len(sensors) * len(reader.clock),
                walkers=walkers, instance_codes=baseline['instance_ids'], verified_events=len(baseline['events']),
                gap=check_gap(root, reader, actor))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    args = parser.parse_args()
    runs = discover_recordings(args.batch)
    check(len(runs) == 3, f'Expected three production runs, got {runs}')
    for root in runs:
        print(json.dumps(audit(root)), flush=True)


if __name__ == '__main__':
    main()
