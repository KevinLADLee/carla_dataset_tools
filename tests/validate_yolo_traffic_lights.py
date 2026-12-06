"""Match exported YOLO boxes to independent instance masks and CARLA actor states."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.recording_index import LabelFrames, table
from tests.yolo_light_phases import FOUR_STATE_HOLD, FOUR_STATE_PHASES, FOUR_STATE_WEATHER, LIGHT_IDS


STATE_CLASSES = {'Red': 82, 'Green': 81, 'Yellow': 9, 'Off': 9}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_labels(path, width, height):
    rows = []
    for line in path.read_text().splitlines():
        cls, cx, cy, w, h = line.split()
        cx, cy, w, h = map(float, (cx, cy, w, h))
        box = np.array([(cx - w / 2) * width, (cy - h / 2) * height,
                        (cx + w / 2) * width, (cy + h / 2) * height])
        require(np.isfinite(box).all() and w > 0 and h > 0 and min(box[:2]) >= -1e-6
                and box[2] <= width + 1e-6 and box[3] <= height + 1e-6, f'{path}: invalid box {box}')
        rows.append((int(cls), box))
    return rows


def reference_boxes(tags, codes):
    # Use each instance camera code separately, including separate visible faces of a sign.
    for tag in (7, 8):
        for code in np.unique(codes[tags == tag]):
            mask = ((tags == tag) & (codes == code)).astype('uint8')
            for x, y, w, h, _ in cv2.connectedComponentsWithStats(mask)[2][1:]:
                if w * h >= 150 and x > 0 and y > 0 and x + w < mask.shape[1] and y + h < mask.shape[0]:
                    yield tag, int(code), np.array([x, y, x + w, y + h], dtype=int)


def iou(a, b):
    intersection = np.prod(np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])))
    return intersection / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - intersection)


def boundary_position(index):
    """Return the phase boundary associated with this frame and the signed frame offset."""
    for phase in range(1, len(FOUR_STATE_PHASES)):
        offset = index - phase * FOUR_STATE_HOLD
        if abs(offset) <= 1:
            return phase, offset
    return None, None


def check_middle_lamp(samples):
    """Cross-fit the fixed camera's yellow/off brightness references from opposite-parity stable frames."""
    rows, windows, masks = zip(*samples)
    common = np.logical_and.reduce(masks)
    require(common.sum() >= 32, 'Fewer than 32 shared middle-lamp instance pixels')
    pixels = np.stack(windows)[:, common]
    frames = np.array([row['frame'] for row in rows])
    steady = np.array([row['phase_frame'] > FOUR_STATE_HOLD // 2 for row in rows])
    states = np.array([row['state'] for row in rows])
    references = []
    for parity in (0, 1):
        test = frames % 2 == parity
        training = ~test & steady
        on = np.median(pixels[training & (states == 'Yellow')], axis=0)
        off = np.median(pixels[training & (states == 'Off')], axis=0)
        indices = np.argsort(off - on, kind='stable')[:32]
        on_level, off_level = float(on[indices].mean()), float(off[indices].mean())
        threshold = (on_level + off_level) / 2
        references.append(dict(test_frame_parity=parity, yellow=on_level, off=off_level, threshold=threshold))
        for i in np.flatnonzero(test):
            row = rows[i]
            level = float(pixels[i, indices].mean())
            correct_side = level > threshold if states[i] == 'Yellow' else level < threshold
            row.update(middle_gray=level, middle_threshold=threshold,
                       middle_lamp_ok=bool(on_level - off_level >= 15 and correct_side))
    return references


def write_rows(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def validate(run, export, output, four_state=None):
    manifest = json.loads((run / 'dataset_info.json').read_text())
    require(manifest['status'] == 'complete' and manifest['server_version'] == manifest['client_version'] == '1.0',
            'Expected a complete CARLA 1.0 recording')
    names = yaml.safe_load((export / 'yolov5_carla.yaml').read_text())['names']
    require([names[i] for i in (9, 80, 81, 82)] ==
            ['traffic light', 'traffic sign', 'traffic light green', 'traffic light red'], 'Unexpected YOLO classes')
    cameras = ['rgb', 'semantic', 'instance']
    frames = LabelFrames(run, 'junction', cameras)
    clock = list(frames.clock)
    require(len(clock) >= 40 and clock == list(range(clock[0], clock[-1] + 1)), 'Incomplete master clock')
    if four_state:
        scene = json.loads((run / 'light_scene.json').read_text())
        require(manifest['map'] == 'Town02_Opt' and scene['weather'] == manifest['weather'] == four_state
                and (scene['sun_altitude_angle'] > 0 if four_state == 'ClearNoon' else scene['sun_altitude_angle'] < 0),
                f'Unexpected scene or solar altitude for {four_state}')
        require(len(clock) == FOUR_STATE_HOLD * len(FOUR_STATE_PHASES), 'Incomplete four-state sequence')
        require(all(abs(frames.clock[b] - frames.clock[a] - 0.05) <= 1e-6 for a, b in zip(clock, clock[1:])),
                'Four-state master clock must advance at 20 Hz')
    state_log = defaultdict(list)
    for row in table(run / 'light_states.csv'):
        state_log[int(row['frame'])].append(row)
    require(set(state_log) == set(clock), 'Actor states and master clock have different frames')
    expected_files = {f'{frame:010d}' for frame in clock}
    for folder, suffix in [('labels', 'txt'), ('images', 'jpg')]:
        paths = (export / 'yolo_dataset' / folder / 'train').glob(f'*.{suffix}')
        require({p.stem for p in paths} == expected_files, f'Incomplete or extra YOLO {folder}')
    phases = []
    results = []
    max_offset = 0.0
    actor_ids = {}
    middle_windows, samples = {}, defaultdict(list)
    for index, frame in enumerate(clock):
        indexed = frames.read(frame)
        stamp = indexed['timestamp']
        states = state_log[frame]
        by_road_id = {s['opendrive_id']: s for s in states}
        require(len(states) == 2 and set(by_road_id) == set(LIGHT_IDS), f'{frame}: missing or duplicate actor')
        for road_id, state in by_road_id.items():
            actor_id = state['actor_id']
            require(actor_ids.setdefault(road_id, actor_id) == actor_id, f'{frame}: actor ID changed for {road_id}')
        require(len(set(actor_ids.values())) == 2, f'{frame}: repeated actor ID')
        phase = tuple(by_road_id[key]['state'] for key in LIGHT_IDS)
        if four_state:
            require(phase == FOUR_STATE_PHASES[index // FOUR_STATE_HOLD], f'{frame}: unexpected actor states {phase}')
        else:
            require(set(phase) == {'Red', 'Green'}, f'{frame}: actor states are {phase}')
        phases.append(phase)
        times = [float(row['timestamp']) for row in states + list(indexed['poses'].values())]
        require(all(math.isfinite(t) and abs(t - stamp) <= 1e-6 for t in times), f'{frame}: clock mismatch')
        max_offset = max(max_offset, *(abs(t - stamp) for t in times))
        tags, codes = frames.instance_mask(frame, 'instance')
        height, width = tags.shape
        if four_state:
            rgb = cv2.imread(str(indexed['files']['rgb']), cv2.IMREAD_COLOR)
            require(rgb is not None and rgb.shape[:2] == tags.shape, f'{frame}: RGB/instance dimensions differ')
            boundary, offset = boundary_position(index)
        labels = read_labels(export / 'yolo_dataset/labels/train' / f'{frame:010d}.txt', width, height)
        found_actors = []
        for tag, code, ref in reference_boxes(tags, codes):
            actor, expected = None, 80
            if tag == 7:
                hits = [s for s in states if ref[0] <= float(s['center_u']) < ref[2]
                        and ref[1] <= float(s['center_v']) < ref[3]]
                require(len(hits) == 1, f'{frame}: ambiguous actor for instance {code}, box {ref}')
                actor = hits[0]
                found_actors.append(actor['actor_id'])
                expected = STATE_CLASSES[actor['state']]
            matches = [i for i, (_, box) in enumerate(labels) if iou(ref, box) >= 0.90]
            require(len(matches) == 1, f'{frame}: expected one box for {ref}, found {len(matches)}')
            actual, box = labels.pop(matches[0])
            row = dict(frame=frame, timestamp=stamp, actor_id=actor['actor_id'] if actor else '',
                       opendrive_id=actor['opendrive_id'] if actor else '', instance_id=code,
                       state=actor['state'] if actor else 'Sign', expected=expected, exported=actual,
                       reference_xyxy=ref.tolist(), exported_xyxy=np.round(box, 6).tolist(), iou=iou(ref, box))
            if four_state:
                role = ''
                if actor and boundary is not None:
                    light = LIGHT_IDS.index(actor['opendrive_id'])
                    changed = FOUR_STATE_PHASES[boundary - 1][light] != FOUR_STATE_PHASES[boundary][light]
                    role = 'changed' if changed else 'held'
                row.update(phase=index // FOUR_STATE_HOLD + 1, phase_frame=index % FOUR_STATE_HOLD + 1,
                           boundary_frame=clock[boundary * FOUR_STATE_HOLD] if boundary is not None else '',
                           boundary_offset=offset, role=role, middle_gray='', middle_threshold='', middle_lamp_ok='')
                if row['state'] in ('Yellow', 'Off'):
                    x1, y1, x2, y2 = ref
                    h = y2 - y1
                    win = middle_windows.setdefault(row['opendrive_id'], np.s_[y1 + h // 3:y1 + 2 * h // 3, x1:x2])
                    gray = cv2.cvtColor(rgb[win], cv2.COLOR_BGR2GRAY)
                    samples[row['opendrive_id']].append((row, gray, (codes[win] == code) & (tags[win] == tag)))
            results.append(row)
        require(not labels and sorted(found_actors) == sorted(actor_ids.values()), f'{frame}: extra or missing boxes')
    swaps = [i for i in range(1, len(phases)) if phases[i] != phases[i-1]]
    if not four_state:
        require(len(swaps) == 1 and min(swaps[0], len(clock) - swaps[0]) >= 20, 'Expected two stable opposite phases')
    output.mkdir(parents=True, exist_ok=True)
    mismatches = [row for row in results if row['expected'] != row['exported']]
    report = dict(passed=not mismatches, recording=str(run.resolve()), frames=len(clock), first=clock[0],
                  last=clock[-1], phase_lengths=np.diff([0, *swaps, len(clock)]).tolist(),
                  actors=actor_ids, boxes=len(results), red=sum(r['state']=='Red' for r in results),
                  green=sum(r['state']=='Green' for r in results), class_errors=len(mismatches),
                  min_iou=min(r['iou'] for r in results), max_clock_error_seconds=max_offset)
    if four_state:
        references = {key: check_middle_lamp(samples[key]) for key in LIGHT_IDS}
        transitions = [r for r in results if r['boundary_offset'] is not None]
        first = [r for r in transitions if r['boundary_offset'] == 0 and r['role']]
        optical_errors = sum(r['middle_lamp_ok'] is False for r in results)
        report.update(weather=four_state, sun_altitude_angle=scene['sun_altitude_angle'],
                      per_state=dict(Counter(r['state'] for r in results)),
                      swap_frames=[clock[i] for i in swaps], first_frame_boxes=len(first),
                      first_frame_class_errors=sum(r['expected'] != r['exported'] for r in first),
                      first_frame_optical_errors=sum(r['middle_lamp_ok'] is False for r in first),
                      middle_lamp_references=references, middle_lamp_errors=optical_errors,
                      passed=not mismatches and optical_errors == 0)
        write_rows(output / 'transitions.csv', transitions)
    else:
        report['swap_frame'] = clock[swaps[0]]
    write_rows(output / 'boxes.csv', results)
    (output / 'acceptance.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    require(not mismatches, f"{len(mismatches)} wrong classes, see {output / 'boxes.csv'}")
    require(report['passed'], f"Yellow/off optical check failed, see {output / 'boxes.csv'}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('yolo_export', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--four-state', choices=FOUR_STATE_WEATHER, metavar='WEATHER',
                        help='Check all nine four-state phases for the specified weather')
    args = parser.parse_args()
    validate(args.recording, args.yolo_export, args.output, args.four_state)
