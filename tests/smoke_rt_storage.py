"""Capture or audit one Town10HD run with six losslessly stored RT distance streams."""
import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.capture import RecorderOptions
from config.config_manager import ConfigManager
from config.sensor_catalog import RT_DISTANCE, RT_INSTANCE, RT_RGB
from core.batch_plan import atomic_json
from core.recording_reader import RecordingReader
from core.verification import verify_recording
from core.verification.cameras import read_distance
from core.verification.checks import check
from tests.smoke_rt_lens import CONFIG, EGO, HSS, costs
from tests.validate_rt_lens import geometry
from tools.quality.reappearance import audit_stream_clocks


def capture(output, port):
    request = ConfigManager().load_request(CONFIG)
    config = output / 'input.yaml'
    config.write_bytes(request.source_bytes)
    options = RecorderOptions(port=port, launch_server='capture', output_root=output / 'takes')
    command = [sys.executable, 'tools/capture_metrics.py', '--interval', '0.5',
               '--output', str(output / 'metrics.json'), '--data-dir', str(options.output_root),
               '--', *options.command(config)]
    print(f'Capturing {request.sha256} in {output}', file=sys.stderr, flush=True)
    with (output / 'capture.log').open('w') as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def distance_checks(run, output):
    """Compare raw digests and file sizes on the very same samples, independent of other runs."""
    names = [name for name, kind in run.sensors[EGO].items() if kind == RT_DISTANCE]
    rows = []
    for group in run.frame_groups({EGO: names}, world=False):
        rig = group.actors[EGO]
        for name, obs in rig.observations.items():
            path = obs.path
            check(path.suffix != '.npy', f'{path}: expected compressed distance data')
            data = read_distance(path, 480, 640)
            check(data.shape == (480, 640) and data.dtype == np.float32, f'{path}: invalid range image')
            expected = rig.sensor_index.get(name + '_raw_sha256')
            actual = hashlib.sha256(data.tobytes()).hexdigest()
            check(expected == actual, f'{path}: pre-encoding SHA-256 {expected!r} differs from {actual}')
            baseline = BytesIO()
            np.save(baseline, data, allow_pickle=False)
            rows.append(dict(frame=group.frame, timestamp=group.timestamp, sensor=name, file=path.name,
                             raw_sha256=expected, decoded_sha256=actual, values=data.size,
                             stored_bytes=path.stat().st_size, npy_bytes=baseline.tell()))
    atomic_json(output / 'checks.json', rows)
    check(len(rows) == 360, f'Expected 360 distance images, got {len(rows)}')
    stored = sum(row['stored_bytes'] for row in rows)
    npy = sum(row['npy_bytes'] for row in rows)
    saving = 1 - stored / npy
    check(saving >= .30, f'Distance files saved {saving:.2%} versus NPY, expected at least 30%')
    return dict(matched_images=len(rows), matched_values=sum(row['values'] for row in rows),
                stored_bytes=stored, npy_bytes=npy, compression_ratio=npy / stored,
                fraction_saved=saving, estimated_GB_per_sim_hour=stored * 3600 / (run.interval * run.count) / 1e9)


def audit(output):
    config = output / 'input.yaml'
    check(config.read_bytes() == CONFIG.read_bytes(), f'{config}: Town10HD configuration changed')
    takes = list((output / 'takes').glob('record_*'))
    check(len(takes) == 1, f'{output}: expected one recording, found {len(takes)}')
    take = takes[0]
    verified = verify_recording(take, config=config)
    atomic_json(output / 'verified.json', verified)
    check(verified['passed'], f"{take}: {verified['error']}")
    run = RecordingReader(take)
    counts = Counter({RT_RGB: 6, RT_DISTANCE: 6, RT_INSTANCE: 6, HSS: 1})
    check(verified['map'] == 'Town10HD_Opt' and verified['weather'] == 'ClearNoon' and verified['seed'] == 17,
          f'{take}: unexpected map, weather or seed')
    check(run.count == verified['verified_frame_groups'] == 60 and run.step == 1 and run.interval == .05
          and Counter(verified['sensor_types'].values()) == counts
          and set(verified['sensor_observations'].values()) == {60}, f'{take}: invalid benchmark coverage')
    clocks = audit_stream_clocks(take)
    return dict(verified=verified, observations=sum(verified['sensor_observations'].values()),
                clocks=clocks, max_offset_s=max(s['max_clock_offset_s'] for s in clocks.values()),
                costs=costs(output, run), distance=distance_checks(run, output),
                geometry=geometry(run, output / 'pixels.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--stage', choices=['capture', 'audit', 'all'], default='all')
    parser.add_argument('--port', type=int, default=3740)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.stage != 'audit':
        output.mkdir(parents=True)
    elif not output.is_dir():
        parser.error(f'No capture directory at {output}')
    try:
        if args.stage != 'audit':
            capture(output, args.port)
        if args.stage == 'capture':
            return
        report = audit(output)
        report['passed'] = True
    except Exception as exc:
        atomic_json(output / 'report.json', dict(passed=False, error=str(exc)))
        raise
    atomic_json(output / 'report.json', report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
