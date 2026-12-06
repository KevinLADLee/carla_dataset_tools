"""Exercise the production Town10HD audit against two corrupt copies of actual recorded observations."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.instances import instance_ids
from tests.validate_render_reappearance import audit
from tests.validate_sensor_recording import check, csv_rows
from tools.town10hd_batch import atomic_json


def inject(recording):
    root = recording.resolve()
    baseline = json.loads((root / 'reappearance.json').read_text())
    check(baseline['mode'] in ('stock', 'capture') and baseline['both_types'] and not baseline['misses'],
          'A recording with passing baseline instances is required')
    meta = json.loads((root / 'dataset_info.json').read_text())
    expected_frames = baseline['frames'][1] - baseline['frames'][0] + 1
    changes = []
    for kind in ('vehicle', 'pedestrian'):
        event = next(e for e in baseline['events'] if e['kind'] == kind and e['complete_hidden_ticks'] >= 3)
        path = Path(event['camera']) / f"{event['first_geometry']:010d}.png"
        codes = instance_ids(cv2.imread(str(root / path), cv2.IMREAD_UNCHANGED))
        others = [code for name, code in baseline['instance_ids'].items()
                  if (name in meta['pedestrians']['actors']) == (kind == 'pedestrian')
                  and code != event['instance'] and np.count_nonzero(codes == code) >= 5]
        check(bool(others), f'No second visible, identified {kind} instance for the swap')
        changes.append((path, event, others[0]))
    clock_path = Path('ego_vehicle/hss_lidar/poses.csv')
    modified = {clock_path, *(p for p, _, _ in changes)}
    original = {str(p): hashlib.sha256((root/p).read_bytes()).hexdigest() for p in modified}
    def copy_file(src, dst):
        if Path(src).relative_to(root) in modified:
            return shutil.copy2(src, dst)
        return os.link(src, dst)
    with TemporaryDirectory(dir=root.parent, prefix='.reappearance-negative-') as temp:
        copy = Path(temp) / 'run'
        shutil.copytree(root, copy, copy_function=copy_file,
                        ignore=shutil.ignore_patterns('reappearance*.json', 'reappearance_frames.csv',
                                                      'occlusion_acceptance.json', 'negative_controls.json'))
        controls = []
        for path, event, wrong_code in changes:
            raw = cv2.imread(str(copy / path), cv2.IMREAD_UNCHANGED)
            codes = instance_ids(raw)
            mask = codes == event['instance']
            other = codes == wrong_code
            check(np.any(mask), 'Control frame has no original instance')
            raw[mask, 0], raw[mask, 1] = divmod(wrong_code, 256)
            raw[other, 0], raw[other, 1] = divmod(event['instance'], 256)
            check(cv2.imwrite(str(copy / path), raw), 'Failed to write control image')
            controls.append(dict(file=str(path), target=event['target'], kind=event['kind'],
                                 frame=event['first_geometry'], original=event['instance'], injected=wrong_code,
                                 target_pixels=int(np.count_nonzero(mask)), other_pixels=int(np.count_nonzero(other))))
        failures = audit(copy, expected_frames)['misses']
        for control in controls:
            check(any(f['target'] == control['target'] and f['first_geometry'] == control['frame']
                      for f in failures),
                  f'Failed to detect changed ID at frame {control["frame"]}')
        rows = csv_rows(copy / clock_path)
        fault_frame = changes[0][1]['first_geometry']
        clock_row = next(r for r in rows if int(r['frame']) == fault_frame)
        clock_row['timestamp'] = float(clock_row['timestamp']) + .05
        with (copy / clock_path).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        try:
            audit(copy, expected_frames)
        except ValueError as exc:
            check('hss_lidar failed the per-stream clock check' in str(exc), f'Unexpected audit failure: {exc}')
            clock_error = str(exc)
        else:
            raise ValueError('Audit accepted a one-tick HSS clock error')
    check(all(hashlib.sha256((root / p).read_bytes()).hexdigest() == digest for p, digest in original.items()),
          'The original files changed')
    result = dict(instance=controls, detected=failures, clock=dict(file=str(clock_path), frame=fault_frame,
                  injected_seconds=.05, error=clock_error), original_sha256=original)
    atomic_json(root / 'negative_controls.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    print(json.dumps(inject(parser.parse_args().recording), indent=2))
