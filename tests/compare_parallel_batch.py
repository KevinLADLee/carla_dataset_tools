"""Compare validated 100-job runs of tests/smoke_parallel_batch.py with the same inputs."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.batch_plan import atomic_json
from tests.parallel_metrics import summarize
from tests.smoke_capture_batch import read
from tests.validate_sensor_recording import check


def measure(folder, mode):
    result = read(folder / 'result.json')
    timing = read(folder / 'timing.json')
    instruments = read(folder / 'resources.json')
    check(result['passed'] and result['mode'] == mode and result['jobs'] == 100, 'Expected a verified full run')
    with (folder / 'resources.jsonl').open() as stream:
        samples = [json.loads(line) for line in stream]
    check(instruments == summarize(samples, 1), 'Unexpected sampler settings or inconsistent summary')
    check(len(samples) >= timing['elapsed_seconds'] * .95 and instruments['pss_samples'] == len(samples)
          and instruments['gpu_samples_by_device'] == {'0': len(samples)}, 'Missing process or GPU samples')
    server = read(folder / 'server-1/render_server.json')
    identity = dict(original=timing['original_plan_sha256'], engine=server['sha256'],
                    cells=result['cells'], decoded=result['decoded'])
    data = dict(elapsed_seconds=result['elapsed_seconds'], jobs_per_hour=result['jobs_per_hour'],
                groups_per_hour=result['groups_per_hour'], first_40_jobs_seconds=result['first_40_jobs_seconds'],
                first_40_jobs_per_hour=40 * 3600 / result['first_40_jobs_seconds'])
    for metric in ('mean', 'peak'):
        for kind in ('rss', 'pss', 'server_rss', 'client_rss'):
            field = f'{metric}_{kind}_mib'
            data[field] = instruments[field]
        data[f'{metric}_gpu_mib'] = instruments[f'gpu_{metric}_mib_by_device']['0']
    return identity, data, len(samples)


def compare(single, parallel):
    identity, serial, baseline_samples = measure(single, 'single')
    actual, concurrent, samples = measure(parallel, 'parallel')
    check(identity == actual, 'Cannot compare different requests, rendering profiles or workloads')
    return dict(identity=identity, single=serial, parallel=concurrent,
                samples=dict(single=baseline_samples, parallel=samples),
                speedup=concurrent['jobs_per_hour'] / serial['jobs_per_hour'],
                first_40_speedup=concurrent['first_40_jobs_per_hour'] / serial['first_40_jobs_per_hour'],
                saved_seconds=serial['elapsed_seconds'] - concurrent['elapsed_seconds'],
                delta_mib={key: concurrent[key] - serial[key] for key in serial if key.endswith('_mib')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('single', type=Path)
    parser.add_argument('parallel', type=Path)
    args = parser.parse_args()
    report = compare(args.single, args.parallel)
    atomic_json(args.parallel / 'comparison.json', report)
    print(json.dumps(report, indent=2))
