"""Capture or replay matched Town10HD RGB + HSS and RGB + distance + instance + HSS runs."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.capture import RecorderOptions
from config.config_manager import ConfigManager
from config.sensor_catalog import RT_DISTANCE, RT_INSTANCE, RT_RGB
from core.batch_plan import atomic_json
from core.recording_reader import RecordingReader
from core.verification import verify_recording
from core.verification.checks import check
from tools.quality.reappearance import audit_stream_clocks

CONFIG = ROOT / 'config/examples/town10hd_rt_lens.yaml'
EGO = 'ego_vehicle'
HSS = 'sensor.lidar.hss_lidar'
TICK = re.compile(r'World Tick -> FrameID: (\d+), .*?Cost: ([0-9.]+)s')
SAVE = re.compile(r'Data saved \(frame (\d+)\), cost ([0-9.]+)s')


def inputs():
    """Only remove the two new modalities. Keep traffic, mounts and RGB settings identical."""
    full = ConfigManager().load_request(CONFIG)
    scene = full.config
    ego = next(a for a in scene['actors'] if a['name'] == EGO)
    ego['sensors'] = [s for s in ego['sensors'] if s['type'] not in {RT_DISTANCE, RT_INSTANCE}]
    return {'baseline': yaml.safe_dump(scene, sort_keys=False).encode(), 'triplets': full.source_bytes}


def capture(output, port):
    output.mkdir(parents=True)
    for name, source in inputs().items():
        folder = output / name
        folder.mkdir()
        config = folder / 'input.yaml'
        config.write_bytes(source)
        ConfigManager().load_request(config)
        options = RecorderOptions(port=port, launch_server='capture', output_root=folder / 'takes')
        command = [sys.executable, 'tools/capture_metrics.py', '--interval', '0.5',
                   '--output', str(folder / 'metrics.json'), '--data-dir', str(options.output_root),
                   '--', *options.command(config)]
        print(f'Capturing {name} in {folder}', file=sys.stderr, flush=True)
        with (folder / 'capture.log').open('w') as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def active_gpu(folder, metrics):
    """Exclude server startup and shutdown from the recording-phase device samples."""
    measurements = defaultdict(list)
    with (folder / metrics['trace']).open() as stream:
        for line in stream:
            row = json.loads(line)
            if 0 < row['saved_frames'] < metrics['saved_frames']:
                for device, mib in row['gpu_mib_by_device'].items():
                    measurements[device].append(mib)
    return {gpu: dict(samples=len(values), median_mib=float(np.median(values)), peak_mib=max(values))
            for gpu, values in measurements.items()}


def costs(folder, run):
    metrics = json.loads((folder / 'metrics.json').read_bytes())
    check(metrics['exit_code'] == 0 and metrics['saved_frames'] == run.count, f'{folder}: incomplete capture')
    log = (folder / 'capture.log').read_text()
    times = {}
    for label, pattern in [('tick', TICK), ('save', SAVE)]:
        rows = pattern.findall(log)
        check([int(frame) for frame, _ in rows] == list(range(run.first_frame, run.last_frame + 1)),
              f'{folder}: incomplete {label} timing')
        times[label] = np.array([float(t) for _, t in rows])
    times['tick_and_save'] = times['tick'] + times['save']
    stats = {k: dict(median_ms=float(np.median(x) * 1000), p95_ms=float(np.percentile(x, 95) * 1000))
             for k, x in times.items()}
    by_kind = Counter()
    for stream, kind in run.sensors[EGO].items():
        by_kind[kind] += sum(p.stat().st_size for p in (run.root / EGO / stream).rglob('*') if p.is_file())
    duration = run.count * run.interval
    return dict(timing=stats, cold_wall_s=metrics['wall_seconds'],
                frames_per_wall_s=run.count / metrics['wall_seconds'],
                tick_and_save_fps=float(1 / np.mean(times['tick_and_save'])),
                peak_gpu_mib=metrics['gpu_peak_mib_by_device'], active_gpu=active_gpu(folder, metrics),
                file_bytes_by_type=by_kind,
                allocated_bytes=metrics['disk_allocated_bytes'],
                estimated_GB_per_sim_hour=metrics['disk_allocated_bytes'] * 3600 / duration / 1e9)


def audit(output):
    from tests.validate_rt_lens import geometry
    results = {}
    trajectories = []
    for name, source in inputs().items():
        folder = output / name
        config = folder / 'input.yaml'
        check(config.read_bytes() == source, f'{config}: benchmark configuration changed')
        take, = (folder / 'takes').glob('record_*')
        verified = verify_recording(take, config=config)
        atomic_json(folder / 'verified.json', verified)
        check(verified['passed'], f"{name}: {verified['error']}")
        run = RecordingReader(take)
        counts = Counter({RT_RGB: 6, HSS: 1})
        if name == 'triplets':
            counts.update({RT_DISTANCE: 6, RT_INSTANCE: 6})
        check(run.count == 60 and run.step == 1 and run.interval == .05 and
              Counter(verified['sensor_types'].values()) == counts and
              set(verified['sensor_observations'].values()) == {60}, f'{name}: invalid benchmark coverage')
        states = list(run.frames(EGO, [], world=False))
        xyz = np.array([[float(row.vehicle_status[k]) for k in 'xyz'] for row in states])
        trajectories.append(xyz)
        check(np.linalg.norm(xyz[-1] - xyz[0]) > 1, f'{name}: stationary ego')
        clocks = audit_stream_clocks(take)
        results[name] = dict(verified=verified, observations=sum(verified['sensor_observations'].values()),
                             clocks=clocks, max_offset_s=max(s['max_clock_offset_s'] for s in clocks.values()),
                             costs=costs(folder, run))
        if name == 'triplets':
            results['geometry'] = geometry(run, folder / 'pixels.json')
    delta = np.linalg.norm(trajectories[0] - trajectories[1], axis=1)
    results['max_ego_position_difference_m'] = float(delta.max())
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--stage', choices=['capture', 'audit', 'all'], default='all')
    parser.add_argument('--port', type=int, default=3710)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.stage != 'audit':
        capture(output, args.port)
    if args.stage != 'capture':
        try:
            report = audit(output)
            report['passed'] = True
        except Exception as exc:
            atomic_json(output / 'report.json', dict(passed=False, error=str(exc)))
            raise
        atomic_json(output / 'report.json', report)
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
