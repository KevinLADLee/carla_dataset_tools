"""Replay exactly the recordings declared in a published batch."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path

from core.frame_sources import SOURCE_FIELDS
from core.recording_index import CAPTURE_BATCH_FORMAT, published_runs
from .checks import check, invalid_constant
from .recording import verify_recording


def segment_summary(result):
    """Summarize a verified recording for publication and independent replay."""
    decoded = Counter()
    for key, count in result['sensor_observations'].items():
        decoded[result['sensor_types'][key]] += count
    summary = dict(config_sha256=result['config_sha256'], frames=result['verified_frame_groups'],
                   first_frame=result['first_complete_frame'], last_frame=result['last_verified_frame'],
                   seed=result['seed'], decoded=dict(decoded))
    if 'capture_endpoint' in result:
        summary.update({key: result[key] for key in (*SOURCE_FIELDS, 'frame_sources_sha256')})
    return summary


def verify_batch(directory, workers=1):
    """Check exactly the published takes. Other attempts may coexist in the batch tree."""
    root = Path(directory).resolve()
    report = dict(batch=str(root), passed=False, error=None, segments=[], verified_frame_groups=0,
                  decoded=Counter())
    try:
        publication = json.loads((root / 'batch_acceptance.json').read_bytes(), parse_constant=invalid_constant)
        runs = published_runs(root, publication)
        job_batch = publication.get('format') == CAPTURE_BATCH_FORMAT
        if job_batch:
            report.update(format=publication['format'], plan_sha256=publication['plan_sha256'])
            if 'instances' in publication:
                report.update(instances=publication['instances'], source_frame_groups=0, source_files_verified=0)
        with ExitStack() as stack:
            if workers == 1:
                results = map(verify_recording, runs)
            else:
                pool = stack.enter_context(ProcessPoolExecutor(max_workers=min(workers, len(runs))))
                results = pool.map(verify_recording, runs)
            for spec, result in zip(publication['segments'], results, strict=True):
                if job_batch:
                    result.update(job_id=spec['job_id'], attempt=spec['attempt'])
                report['segments'].append(result)
                if not result['passed']:
                    continue
                actual = segment_summary(result)
                mismatch = [field for field, value in actual.items() if spec.get(field) != value]
                if 'capture_endpoint' in spec and 'capture_endpoint' not in actual:
                    mismatch.append('capture_endpoint')
                if job_batch and result['run_id'] != Path(result['recording']).name:
                    mismatch.append('run_id')
                if job_batch and result['config_source'] != 'file':
                    mismatch.append('config_source')
                if mismatch:
                    result.update(passed=False, error=f"Batch mismatch in {', '.join(mismatch)}")
                    continue
                report['verified_frame_groups'] += actual['frames']
                if 'instances' in report:
                    report['source_frame_groups'] += result['source_frame_groups']
                    report['source_files_verified'] += result['source_files_verified']
                report['decoded'].update(actual['decoded'])
        check(all(item['passed'] for item in report['segments']), 'One or more batch segments failed')
        check(report['verified_frame_groups'] == publication['total_frames'], 'Batch total_frames mismatch')
        report['passed'] = True
    except Exception as exc:
        report['error'] = str(exc) or type(exc).__name__
    return report
