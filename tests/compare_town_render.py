"""Compare the two fully audited Town10HD runs by relative tick and named actor."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recorder.render_server import LENS_COMMANDS
from tests.validate_sensor_recording import check, csv_rows
from tools.town10hd_batch import atomic_json

COUNTS = {'sensor.camera.rt_lens': 2880, 'sensor.camera.instance_segmentation': 2880, 'sensor.lidar.hss_lidar': 480}


def load_run(root, mode):
    vis = json.loads((root / 'reappearance.json').read_text())
    trajectory = json.loads((root / 'occlusion_acceptance.json').read_text())
    meta = json.loads((root / 'dataset_info.json').read_text())
    flags = [s for s in meta['renderer']['arguments'] if not s.startswith('-UserDir=')]
    check('-quality-level=Epic' in flags and '-ExecCmds=' + LENS_COMMANDS in flags, 'Render quality differs')
    check(vis['mode'] == mode and vis['both_types'], f'{mode} lacks required reappearance evidence')
    if mode == 'capture':
        check(not vis['misses'], 'Corrected configuration missed an instance at reappearance')
    check(all(trajectory['checks'].values()) and trajectory['samples'] == 480 and trajectory['decoded'] == COUNTS,
          f'{mode} failed the raw recording audit')
    check(trajectory['config_sha256'] == vis['config_sha256'] == meta['config_sha256'], 'Wrong audit sources')
    check(trajectory['first_frame'] == vis['frames'][0] and trajectory['last_frame'] == vis['frames'][1],
          'Audit frame windows disagree')
    check(len(vis['streams']) == 13, 'Expected thirteen indexed sensor clocks')
    boundaries = trajectory['rgb_boundary_alignment']
    check(len(boundaries) == 6 and all(item['frames'] == 480 and np.isfinite(item['median_px'])
                                      for item in boundaries.values()), 'Incomplete fisheye boundary evidence')
    for target, code in trajectory['instance_ids'].items():
        check(vis['instance_ids'].get(target) == code, f'{target}: independent cross-camera IDs disagree')
    cases = defaultdict(list)
    for event in vis['events']:
        if event['complete_hidden_ticks'] < 3:
            continue
        key = (event['kind'], event['target'], event['camera'])
        cases[key].append(dict(event, geometry_tick=event['first_geometry'] - vis['frames'][0],
                               pixel_tick=None if event['first_pixel'] is None else event['first_pixel']-vis['frames'][0]))
    tracks = {}
    for name in trajectory['vehicle_ids']:
        rows = csv_rows(root / name / 'vehicle_status.csv')
        tracks[name] = np.array([[float(row[k]) for k in 'xyz'] for row in rows])
    for name, info in trajectory['tracks'].items():
        check(info['continuous'], f'{mode}/{name}: discontinuous trajectory')
        tracks[name] = np.array([row['people'][name]['xyz'] for row in trajectory['frames']])
    summary = dict(recording=str(root.resolve()), frames=vis['frames'], decoded=trajectory['decoded'],
                   streams=vis['streams'], max_clock_offset_s=trajectory['max_clock_offset_s'],
                   instances=vis['instance_ids'], checks=trajectory['checks'], vehicles_m=trajectory['vehicles_m'],
                   vehicle_position_error_m=trajectory['max_vehicle_position_error_m'],
                   rgb_boundary_alignment=trajectory['rgb_boundary_alignment'], tracks=trajectory['tracks'],
                   misses=vis['misses'])
    return summary, flags, cases, tracks, meta


def compare(stock, capture):
    s, a_flags, a_events, a_paths, a = load_run(stock, 'stock')
    c, b_flags, b_events, b_paths, b = load_run(capture, 'capture')
    check(a_flags == b_flags, 'A/B launch flags changed')
    check((stock/'capture.yaml').read_bytes() == (capture/'capture.yaml').read_bytes()
          and a['visibility_probes'] == b['visibility_probes'], 'A/B capture inputs changed')
    check(a_paths.keys() == b_paths.keys(), 'A/B actor rosters changed')
    max_displacements = {name: float(np.max(np.linalg.norm(a_paths[name] - b_paths[name], axis=1)))
                         for name in a_paths}
    pairs = []
    paired_kinds = set()
    for kind, target, view in sorted(a_events.keys() | b_events.keys()):
        key = kind, target, view
        left, right = a_events[key], b_events[key]
        for i in range(max(len(left), len(right))):
            default = left[i] if i < len(left) else None
            fixed = right[i] if i < len(right) else None
            if default and fixed:
                paired_kinds.add(kind)
            pairs.append(dict(kind=kind, target=target, camera=view, stock=default, capture=fixed))
    check(paired_kinds == {'vehicle', 'pedestrian'}, 'Expected a matched vehicle and pedestrian event')
    return dict(config_sha256=a['config_sha256'], renderer_sha256={m['renderer']['mode']: m['renderer']['sha256']
                for m in (a, b)}, stock=s, capture=c, events=pairs,
                max_position_difference_between_runs_m=max_displacements)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stock', type=Path)
    parser.add_argument('capture', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    atomic_json(args.output, compare(args.stock, args.capture))
