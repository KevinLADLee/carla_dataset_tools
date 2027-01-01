"""Bind each frozen job to one verified take, independent of the mutable scheduler ledger."""

import json
import os
from collections import Counter
from pathlib import Path

from core import check
from core.batch_plan import attempt_path, read_plan
from core.frame_sources import (
    SOURCE_FIELDS,
    SOURCE_INDEX,
    check_attempt_endpoint,
    file_sha256,
    source_summary,
    validate_instances,
)
from core.index_checkpoint import inside, invalid_constant

CAPTURE_BATCH_FORMAT, PUBLICATION_NAME = "capture-batch-v1", "batch_acceptance.json"


def segment_summary(result):
    """Summarize a verified recording for publication and independent replay."""
    decoded = Counter()
    for key, count in result["sensor_observations"].items():
        decoded[result["sensor_types"][key]] += count
    summary = dict(
        config_sha256=result["config_sha256"],
        frames=result["verified_frame_groups"],
        first_frame=result["first_complete_frame"],
        last_frame=result["last_verified_frame"],
        seed=result["seed"],
        decoded=dict(decoded),
    )
    if "capture_endpoint" in result:
        summary.update(
            {key: result[key] for key in (*SOURCE_FIELDS, "frame_sources_sha256")}
        )
    return summary


def _identity_errors(path, meta):
    expected = dict(run_id=path.name, config_source="file", failure_reason=None)
    return [key for key, value in expected.items() if meta.get(key) != value]


def accepted_segment(root, path, job, attempt, result):
    """Bind a fully verified recording to this particular scheduler attempt."""
    if not result["passed"]:
        raise ValueError(f"{path}: {result['error']}")
    summary = segment_summary(result)
    if (
        _identity_errors(path, result)
        or result.get("capture_endpoint") != attempt.get("capture_endpoint")
        or summary["config_sha256"] != job["config_sha256"]
        or summary["frames"] != job["frames"]
    ):
        raise ValueError(f"{path}: recording does not match frozen plan")
    return dict(
        job_id=job["job_id"],
        attempt=attempt["attempt"],
        recording=path.relative_to(root).as_posix(),
        **summary,
    )


def checked_summary(spec, result, *, job_batch):
    """Compare actual decoded data with one segment in a published batch."""
    actual = segment_summary(result)
    mismatch = [field for field, value in actual.items() if spec.get(field) != value]
    if "capture_endpoint" in spec and "capture_endpoint" not in actual:
        mismatch.append("capture_endpoint")
    if job_batch:
        mismatch.extend(_identity_errors(Path(result["recording"]), result))
    if mismatch:
        raise ValueError(f"Batch mismatch in {', '.join(mismatch)}")
    return actual


def build_publication(root: Path, plan: dict, accepted: dict[str, dict]) -> dict:
    """Assemble and validate a publication before the scheduler commits it."""
    job_ids = [job["job_id"] for job in plan["jobs"]]
    if set(job_ids) != accepted.keys():
        raise ValueError("Expected exactly one accepted recording per planned job")
    segments = [accepted[name] for name in job_ids]
    publication = dict(
        format=CAPTURE_BATCH_FORMAT,
        plan_sha256=plan["plan_sha256"],
        status="passed",
        total_frames=sum(s["frames"] for s in segments),
        segments=segments,
    )
    if "pool" in plan:
        publication["instances"] = plan["pool"]["instances"]
    _bound_runs(root, publication, plan)
    return publication


def read_publication(root: Path) -> dict:
    """Read the commit marker. Use published_runs to validate its frozen inputs."""
    path = root / PUBLICATION_NAME
    check(
        not path.is_symlink() and (not path.exists() or path.is_file()),
        f"Expected a regular publication file: {path}",
    )
    return json.loads(path.read_bytes(), parse_constant=invalid_constant)


def _job_batch(root):
    # Also recognize orphaned job trees if a plan was moved or deleted. Town10HD
    # has its own older batch_plan.json containing the pedestrian route plan.
    if (root / "jobs").is_dir() and any((root / "jobs").glob("job-*")):
        return True
    path = root / "batch_plan.json"
    if not path.is_file():
        return False
    frozen = json.loads(path.read_bytes())
    return "jobs" in frozen or "plan" not in frozen or "config_sha256" not in frozen


def published_runs(root, publication):
    """Bind the ordered publication to its immutable inputs, never to scheduler state."""
    return _bound_runs(root, publication, plan=None)


def _bound_runs(root, publication, plan):
    segments = publication.get("segments")
    if (
        publication.get("status") != "passed"
        or not isinstance(segments, list)
        or not segments
    ):
        raise ValueError("Expected a published, nonempty batch")
    if any(
        not isinstance(s, dict) or not isinstance(s.get("recording"), str)
        for s in segments
    ):
        raise ValueError("Expected a recording path for every batch segment")
    runs = [inside(root, spec["recording"]) for spec in segments]
    if len(set(runs)) != len(runs):
        raise ValueError("Duplicate recording in batch")
    if "format" not in publication and not _job_batch(root):
        return runs
    check(
        publication.get("format") == CAPTURE_BATCH_FORMAT,
        f"Expected {CAPTURE_BATCH_FORMAT} publication",
    )
    if plan is None:
        plan = read_plan(root, published=True)
    if "pool" in plan and plan["pool"]["instances"] != publication.get("instances"):
        raise ValueError("Published instances differ from frozen plan")
    if "instances" in publication:
        validate_instances(publication["instances"])
    if publication.get("plan_sha256") != plan["plan_sha256"]:
        raise ValueError("Batch plan_sha256 mismatch")
    if len(segments) != len(plan["jobs"]):
        raise ValueError("Batch segment count differs from plan")
    if type(publication.get("total_frames")) is not int or publication[
        "total_frames"
    ] != sum(job["frames"] for job in plan["jobs"]):
        raise ValueError("Batch total_frames mismatch")
    for job, spec, run in zip(plan["jobs"], segments, runs, strict=True):
        job_id, attempt = job["job_id"], spec.get("attempt")
        for key in ("job_id", "config_sha256", "frames"):
            if spec.get(key) != job[key]:
                raise ValueError(f"{job_id}: {key} differs from batch plan")
        check(
            type(attempt) is int and 1 <= attempt <= plan["max_attempts"],
            f"{job_id}: invalid attempt",
        )
        check_attempt_endpoint(
            plan, publication.get("instances"), job_id, attempt, spec
        )
        relative = attempt_path(job, attempt) / run.name
        if (
            not run.name.startswith("record_")
            or spec["recording"] != relative.as_posix()
            or run != root / relative
        ):
            raise ValueError(f"{job_id}: recording is outside its declared attempt")
        if (
            any(
                type(spec.get(k)) is not int
                for k in ("frames", "first_frame", "last_frame", "seed")
            )
            or not isinstance(spec.get("decoded"), dict)
            or any(type(n) is not int or n < 1 for n in spec["decoded"].values())
        ):
            raise ValueError(f"{job_id}: invalid recording summary")
    return runs


def _discovered_batch(root):
    manifest = root / PUBLICATION_NAME
    if not manifest.is_file():
        return []
    publication = read_publication(root)
    if publication.get("status") != "passed":
        return []
    runs = published_runs(root, publication)
    for spec, run in zip(publication["segments"], runs, strict=True):
        meta = json.loads((run / "dataset_info.json").read_bytes())
        if not (run / "master_index.csv").is_file() or meta.get("status") != "complete":
            raise ValueError(f"Incomplete recording in batch manifest: {run}")
        if publication.get("format") == CAPTURE_BATCH_FORMAT:
            evidence = source_summary(meta)
            check(
                not evidence or inside(run, SOURCE_INDEX).is_file(),
                f"Missing frame sources in published run: {run}",
            )
            if ("capture_endpoint" in meta) != ("capture_endpoint" in spec) or any(
                spec.get(field) != value for field, value in evidence.items()
            ):
                raise ValueError(f"Frame source differs from batch publication: {run}")
            digest = file_sha256(inside(run, "capture.yaml"))
            counts, decoded = {}, Counter()
            for key, sensor in meta["sensors"].items():
                counts[f"{sensor['parent']}/{key.rsplit('/', 1)[-1]}"] = spec["frames"]
                decoded[sensor["type"]] += spec["frames"]
            if (
                digest != spec["config_sha256"]
                or digest != meta["config_sha256"]
                or _identity_errors(run, meta)
                or meta["traffic_seed"] != spec["seed"]
                or meta["complete_frame_groups"] != spec["frames"]
                or meta["last_complete_frame"] != spec["last_frame"]
                or spec["first_frame"] + (spec["frames"] - 1) * meta["frame_step"]
                != spec["last_frame"]
                or counts != meta["sensor_observations"]
                or dict(decoded) != spec["decoded"]
            ):
                raise ValueError(f"Recording differs from batch publication: {run}")
    return runs


def discover_recordings(directory):
    """List complete runs. A finished batch manifest selects its production takes."""
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise ValueError(f"Recording directory does not exist: {directory}")
    # A caller can point directly at jobs/, a retry, or even a complete but
    # rejected recording. The enclosing batch is still the publication boundary.
    for ancestor in directory.parents:
        if _job_batch(ancestor):
            return [
                run
                for run in _discovered_batch(ancestor)
                if run.is_relative_to(directory)
            ]
    recordings = set()
    for parent, dirs, files in os.walk(directory):
        root = Path(parent)
        if PUBLICATION_NAME in files:
            published = _discovered_batch(root)
            if published or _job_batch(root):
                dirs.clear()
                recordings.update(published)
        elif ("batch_plan.json" in files or "jobs" in dirs) and _job_batch(root):
            dirs.clear()
        elif "dataset_info.json" in files:
            dirs.clear()
            if (root / "master_index.csv").is_file() and json.loads(
                (root / "dataset_info.json").read_text()
            ).get("status", "complete") == "complete":
                recordings.add(root)
        dirs[:] = [
            name for name in dirs if not name.startswith(".") and name != "preflight"
        ]
    return sorted(recordings)
