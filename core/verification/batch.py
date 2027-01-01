"""Replay exactly the recordings declared in a published batch."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from core.publication import (
    CAPTURE_BATCH_FORMAT,
    checked_summary,
    published_runs,
    read_publication,
)
from core.publication import (
    segment_summary as segment_summary,
)

from .checks import check
from .recording import verify_recording


def verify_batch(directory, workers=1):
    """Check exactly the published takes. Other attempts may coexist in the batch tree."""
    root = Path(directory).resolve()
    report = dict(
        batch=str(root),
        passed=False,
        error=None,
        segments=[],
        verified_frame_groups=0,
        decoded=Counter(),
    )
    try:
        publication = read_publication(root)
        runs = published_runs(root, publication)
        job_batch = publication.get("format") == CAPTURE_BATCH_FORMAT
        if job_batch:
            report.update(
                format=publication["format"], plan_sha256=publication["plan_sha256"]
            )
            if "instances" in publication:
                report.update(
                    instances=publication["instances"],
                    source_frame_groups=0,
                    source_files_verified=0,
                )
        with ExitStack() as stack:
            if workers == 1:
                results = map(verify_recording, runs)
            else:
                pool = stack.enter_context(
                    ProcessPoolExecutor(max_workers=min(workers, len(runs)))
                )
                results = pool.map(verify_recording, runs)
            for spec, result in zip(publication["segments"], results, strict=True):
                if job_batch:
                    result.update(job_id=spec["job_id"], attempt=spec["attempt"])
                report["segments"].append(result)
                if not result["passed"]:
                    continue
                try:
                    actual = checked_summary(spec, result, job_batch=job_batch)
                except ValueError as exc:
                    result.update(passed=False, error=str(exc))
                    continue
                report["verified_frame_groups"] += actual["frames"]
                if "instances" in report:
                    report["source_frame_groups"] += result["source_frame_groups"]
                    report["source_files_verified"] += result["source_files_verified"]
                report["decoded"].update(actual["decoded"])
        check(
            all(item["passed"] for item in report["segments"]),
            "One or more batch segments failed",
        )
        check(
            report["verified_frame_groups"] == publication["total_frames"],
            "Batch total_frames mismatch",
        )
        report["passed"] = True
    except Exception as exc:
        report["error"] = str(exc) or type(exc).__name__
    return report
