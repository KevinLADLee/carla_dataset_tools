"""Check the same camera frame against an independent physical visibility reference."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.reappearance import add_targets
from core.instances import instance_ids
from core.recording_index import indexed_file, inside
from core.types import WorldLabels
from recorder.render_server import VISIBILITY
from tests.validate_occlusion_recording import Box, SIGNS, pose
from tests.validate_sensor_recording import aligned_rows, check, csv_rows
from tools.preview_recording import Stream
from tools.town10hd_batch import atomic_json, audit_stream_clocks

VEHICLE_TAGS = {14, 15, 16, 17, 18, 19}


def write_scene(output):
    source = yaml.safe_load((ROOT / 'config/profiles/pedestrian_occlusion.yaml').read_text())
    source['recording']['seed'] = 42
    ego = source['actors'][0]
    ego['route'] = dict(
        mode='strict',
        speed_kmh=ego.pop('tm_speed_kmh'),
        waypoints=[dict(x=2.5, y=66.28, z=.6), dict(x=-70., y=15., z=.6), dict(x=-52.19, y=42.57, z=.6)],
    )
    add_targets(source)
    with output.open('x') as stream:
        yaml.safe_dump(source, stream, sort_keys=False)


def raster_box(box, camera_pose, intr):
    rot, origin = pose(camera_pose)
    corners = (box.corners() - origin) @ rot
    near = .05
    front = corners[:, 2] >= near
    if not np.any(front):
        return np.s_[:0, :0]
    points = list(corners[front])
    if not np.all(front):
        # Clip the twelve OBB edges to the camera near plane before dividing by depth.
        for i in np.flatnonzero(front):
            for j in np.flatnonzero(~front):
                if np.count_nonzero(SIGNS[i] != SIGNS[j]) == 1:
                    a, b = corners[i], corners[j]
                    points.append(a + (b-a) * ((near-a[2]) / (b[2]-a[2])))
    points = np.asarray(points)
    xy = points[:, :2] / points[:, 2:] * [intr['fx'], intr['fy']] + [intr['cx']-.5, intr['cy']-.5]
    size = [int(intr['width']), int(intr['height'])]
    low = np.clip(np.floor(xy.min(axis=0)).astype(int)-2, 0, size)
    high = np.clip(np.ceil(xy.max(axis=0)).astype(int)+3, 0, size)
    return np.s_[low[1]:high[1], low[0]:high[0]]


def measure(camera_image, obs, obj, camera_pose, intr, code):
    ids, tags = camera_image
    expected = {12} if obj.label_type == 'pedestrian' else VEHICLE_TAGS
    region = raster_box(Box.from_object(obj), camera_pose, intr)
    # Count discrete image samples, even when several physical sites round to the same pixel.
    rays = {(u, v): (label, contained) for u, v, label, contained, *_ in obs['rays']}
    hits = [(u, v) for (u, v), (label, contained) in rays.items() if contained and label in expected]
    blocked = sum(label in VEHICLE_TAGS and not contained for label, contained in rays.values())
    if len(hits) >= 2:
        geometry = 'visible'
    elif len(rays) >= 3 and len(rays) == blocked:
        geometry = 'blocked'
    else:
        geometry = 'uncertain' if rays else 'outside'
    votes = Counter(int(ids[v, u]) for u, v in hits if int(tags[v, u]) in expected)
    proposal = None
    if geometry == 'visible' and votes:
        candidate, n = votes.most_common(1)[0]
        if n >= 2 and n > len(hits)/2:
            selected = ids == candidate
            in_box = np.count_nonzero(selected[region])
            if in_box >= 5 and in_box >= .8 * np.count_nonzero(selected):
                proposal = candidate
    pixels = image_pixels = 0
    if code is not None:
        ys, xs = np.nonzero(ids[region] == code)
        pixels = int(np.count_nonzero(np.isin(tags[region][ys, xs], list(expected))))
        image_pixels = int(np.count_nonzero(ids == code))
    return dict(
        geometry=geometry, rays=len(rays), target_hits=len(hits), blocker_hits=blocked,
        instance=code, pixels=pixels, image_pixels=image_pixels, labelled_hits=votes.get(code, 0), proposal=proposal,
    )


def add_camera_votes(candidates, proposals):
    """An overlap in one view must neither vote twice nor veto a clear second viewpoint."""
    for candidate, targets in candidates.items():
        if len(targets) == 1:
            proposals[targets[0]].add(candidate)


def bind_frame(proposals, codes, evidence):
    """Count distinct world frames, not cameras. Reject ambiguous or already assigned codes."""
    owners = defaultdict(list)
    for target, candidates in proposals.items():
        if target not in codes and len(candidates) == 1:
            candidate, = candidates
            owners[candidate].append(target)
    for candidate, targets in owners.items():
        if candidate in codes.values() or len(targets) != 1:
            continue
        target, = targets
        evidence[target][candidate] += 1
        leaders = evidence[target].most_common(2)
        if (leaders[0][0] == candidate and leaders[0][1] >= 3
                and (len(leaders) == 1 or leaders[0][1] > leaders[1][1])):
            codes[target] = candidate


def reappearance(rows, before, begin, end):
    current = rows[end]
    consecutive = longest = 0
    last_absent = None
    for i in range(begin, end):
        if rows[i]['image_pixels'] == 0:
            last_absent = i
        if rows[i]['geometry'] == 'blocked' and rows[i]['image_pixels'] == 0:
            consecutive += 1
            longest = max(longest, consecutive)
        else:
            consecutive = 0
    first_pixel = None
    if last_absent is not None:
        for j in range(last_absent + 1, len(rows)):
            if rows[j]['geometry'] == 'outside':
                break
            if rows[j]['pixels']:
                first_pixel = rows[j]['frame']
                break
    return dict(
        camera=current['camera'], target=current['target'], kind=current['kind'], actor_id=current['actor_id'],
        instance=current['instance'], before=before, blocked_from=rows[begin]['frame'],
        complete_hidden_ticks=longest, first_geometry=current['frame'], first_pixel=first_pixel,
        delay_ticks=None if first_pixel is None else first_pixel - current['frame'],
        pixels_on_reappearance=current['pixels'], matching_probe_pixels=current['labelled_hits'],
    )


def transitions(rows):
    """Keep partial silhouettes in the report, but qualify only full disappearances for acceptance."""
    events = []
    before = begin = None
    blocked_count = 0
    for i, row in enumerate(rows):
        state = row['geometry']
        if state == 'outside':
            before = begin = None
        if state == 'blocked':
            blocked_count += 1
            if before is not None and blocked_count == 3 and begin is None:
                begin = i - 2
            continue
        blocked_count = 0
        if state == 'visible':
            if begin is not None:
                events.append(reappearance(rows, before, begin, i))
                before = begin = None
            if row['instance'] is not None and row['pixels'] > 0 and row['labelled_hits'] > 0:
                before = row['frame']
    return events


def audit(root, expected_frames=480):
    root = root.resolve()
    meta = json.loads((root / 'dataset_info.json').read_text())
    check(meta.get('status') == 'complete' and meta.get('server_version') == meta.get('client_version') == '1.0',
          'Expected a complete CARLA 1.0 run')
    check(hashlib.sha256((root / 'capture.yaml').read_bytes()).hexdigest() == meta['config_sha256'],
          'YAML hash mismatch')
    renderer = json.loads((root / 'render_server.json').read_text())
    ini = (root / 'Engine.ini').read_bytes()
    check(renderer['mode'] in ('stock', 'capture') and renderer == meta['renderer'], 'Wrong render mode')
    check(hashlib.sha256(ini).hexdigest() == renderer['sha256'], 'Renderer hash mismatch')
    check(ini == (VISIBILITY.read_bytes() if renderer['mode'] == 'capture' else b'[SystemSettings]\n'),
          'Wrong renderer configuration')
    streams = audit_stream_clocks(root)
    master = csv_rows(root / 'master_index.csv')
    frames = [int(r['frame']) for r in master]
    times = [float(r['timestamp']) for r in master]
    check(len(frames) == expected_frames and np.all(np.diff(frames) == 1)
          and np.allclose(np.diff(times), .05, atol=1e-6, rtol=0), 'Unexpected master frames')
    world_index, = root.glob('*/objects_index.csv')
    world = aligned_rows(world_index, frames, times)
    groups = meta['visibility_probes']
    cameras, expected_ids = {}, {}
    for name, *targets in groups:
        rig, camera = name.split('/')
        folder = inside(root, name)
        header, = csv_rows(folder / 'camera_info.csv')
        intr = {k: float(v) for k, v in header.items()}
        cameras[name] = (folder, camera, aligned_rows(folder / 'poses.csv', frames, times), intr,
                         aligned_rows(root / rig / 'sensor_index.csv', frames, times))
        for target in targets:
            if target in meta['pedestrians']['actors']:
                expected_ids[target] = meta['pedestrians']['actors'][target]['actor_id']
            else:
                info = json.loads((inside(root, target) / 'vehicle_metadata.json').read_text())
                expected_ids[target] = info['carla_actor_id']
    codes, locked_at = {}, {}
    evidence = defaultdict(Counter)
    collected = defaultdict(list)
    rays_file = inside(root, meta['visibility_reference'])
    with rays_file.open() as lines:
        for i, (line, frame) in enumerate(zip(lines, frames, strict=True)):
            sample = json.loads(line)
            check(sample['frame'] == frame and abs(sample['timestamp']-times[i]) <= 1e-6, f'{frame}: stale probes')
            check(set(sample['cameras']) == set(cameras), f'{frame}: missing probe camera')
            with indexed_file(world_index.parent, world[i]['pkl_file'], frame, 'world').open('rb') as f:
                objects = {obj.carla_id: obj for obj in WorldLabels(f).load() if obj.carla_id in expected_ids.values()}
            proposals = defaultdict(set)
            for name, *targets in groups:
                folder, camera, poses, intr, index = cameras[name]
                path = indexed_file(folder, index[i][camera+'_file'], frame, camera)
                raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                check(raw is not None and raw.shape == (intr['height'], intr['width'], 4), f'{frame}: bad raw image')
                decoded = instance_ids(raw), raw[:, :, 2]
                entries = sample['cameras'][name]
                check(set(entries) == set(targets), f'{frame}: missing probe target')
                candidates = defaultdict(list)
                for target in targets:
                    obs = entries[target]
                    actor_id = expected_ids[target]
                    obj = objects[actor_id]
                    check(obs['actor_id'] == actor_id and obj.frame == frame and abs(obj.timestamp-times[i]) <= 1e-6,
                          f'{frame}: world identity or clock mismatch for {target}')
                    key = (name, target)
                    measurement = measure(decoded, obs, obj, poses[i], intr, codes.get(target))
                    if measurement['proposal'] is not None:
                        candidates[measurement['proposal']].append(target)
                    collected[key].append(dict(frame=frame, timestamp=times[i], camera=name, target=target,
                                               actor_id=actor_id, kind=obj.label_type, **measurement))
                add_camera_votes(candidates, proposals)
            bind_frame(proposals, codes, evidence)
            for target in codes:
                locked_at.setdefault(target, frame)
    events = [event for seq in collected.values() for event in transitions(seq)]
    ego = root / 'ego_vehicle'
    lidar = Stream(ego, 'hss_lidar', 'hss_lidar')
    lidar_poses = aligned_rows(lidar.folder / 'poses.csv', frames, times)
    lidar_index = aligned_rows(ego / 'sensor_index.csv', frames, times)
    for event in events:
        frame = event['first_geometry']
        i = frame - frames[0]
        rotation, center = pose(lidar_poses[i])
        points = lidar.read(lidar_index[i]) @ rotation.T + center
        with indexed_file(world_index.parent, world[i]['pkl_file'], frame, 'world').open('rb') as f:
            box = Box.from_object(next(obj for obj in WorldLabels(f).load() if obj.carla_id == event['actor_id']))
        local = (points - box.center) @ box.axes
        event['hss_points_in_box'] = int(np.count_nonzero(
            np.all(np.abs(local) <= box.extent, axis=1) & (local[:, 2] > -box.extent[2] + .18)))
    complete = [event for event in events if event['complete_hidden_ticks'] >= 3]
    report = dict(mode=renderer['mode'], config_sha256=meta['config_sha256'], frames=[frames[0], frames[-1]],
                  streams=streams, instance_ids=codes, binding_frames=locked_at, events=events, cases=len(complete),
                  unbound_targets=sorted(set(expected_ids) - codes.keys()),
                  geometry_counts=dict(Counter(r['geometry'] for seq in collected.values() for r in seq)),
                  both_types={event['kind'] for event in complete} == {'vehicle', 'pedestrian'},
                  misses=[event for event in complete
                          if event['pixels_on_reappearance'] == 0 or event['matching_probe_pixels'] == 0])
    with (root / 'reappearance_frames.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=next(iter(collected.values()))[0])
        writer.writeheader()
        for seq in collected.values():
            writer.writerows(seq)
    atomic_json(root / 'reappearance.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    modes.add_parser('scene').add_argument('output', type=Path)
    auditor = modes.add_parser('audit')
    auditor.add_argument('recording', type=Path)
    auditor.add_argument('--expected-frames', type=int, default=480)
    args = parser.parse_args()
    if args.mode == 'scene':
        write_scene(args.output)
    else:
        result = audit(args.recording, args.expected_frames)
        print(json.dumps({k: v for k, v in result.items() if k != 'streams'}, indent=2))
        sys.exit(0 if result['both_types'] and (not result['misses'] or result['mode'] == 'stock') else 1)
