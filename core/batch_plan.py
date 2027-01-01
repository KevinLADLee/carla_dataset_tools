"""Freeze an ordered set of self-contained capture requests for a serial or parallel batch."""

import base64
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from config.config_manager import ConfigManager, ConfigValidationError
from core import check
from core.frame_sources import file_sha256, validate_instances

_PLAN, _INIT = "batch_plan.json", ".batch_init.json"


def attempt_path(job, number):
    """Relative directory derived only from an already validated frozen job."""
    return Path(job["config"]).parent / f"attempt-{number:03d}"


def _sync_directory(directory):
    fd = os.open(directory, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_bytes(path, data, *, prefix=None, sync_dir=True):
    prefix = prefix or f".{path.name.lstrip('.')}-"
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=prefix, delete=False
    ) as stream:
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(stream.name, path)
            if sync_dir:
                _sync_directory(path.parent)
        finally:
            Path(stream.name).unlink(missing_ok=True)


def atomic_json(path: Path, value):
    """Publish one durable JSON document in an existing directory."""
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    _atomic_bytes(path, (text + "\n").encode("utf-8"))


class _StandaloneConfig(ConfigManager):
    def _load_route_file(self, filename, path):
        raise ConfigValidationError(
            f"{path}.from_file is not self-contained. Freeze the route with tools/config_capture.py first."
        )


def _job(index, path, source, *, published_hash=None):
    if not path.is_file():
        raise ValueError(f"{path}: capture YAML must be a regular file")
    try:
        request = _StandaloneConfig().load_request(path, expected_hash=published_hash)
    except ConfigValidationError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    config = request.config
    recording = config["recording"]
    steps, job_id = recording["frame_total"], f"job-{index:06d}"
    job = dict(
        job_id=job_id,
        source=source,
        config=f"jobs/{job_id}/capture.yaml",
        config_sha256=request.sha256,
        frames=1 + (steps - 1) // recording["frame_step"],
        simulation_seconds=steps * config["world_settings"]["fixed_delta_seconds"],
        map=recording["map"],
        weather=recording.get("weather"),
    )
    return job, request.source_bytes


def _digest(plan):
    payload = json.dumps(plan, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _regular_path(path):
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"{path}: expected a regular file, refusing symlinks")
    return path


def _check_attempts(value):
    check(type(value) is int and value >= 1, "max_attempts must be a positive integer")


def _validate_header(plan):
    if not isinstance(plan, dict) or set(plan) - {"pool"} != {
        "version",
        "max_attempts",
        "jobs",
        "plan_sha256",
    }:
        raise ValueError("Invalid batch plan")
    if "pool" in plan:
        pool = plan["pool"]
        if (
            not isinstance(pool, dict)
            or set(pool) != {"instances", "launch_server", "limits"}
            or pool["launch_server"] not in (None, "capture", "stock")
            or not isinstance(pool["limits"], dict)
        ):
            raise ValueError("Invalid parallel capture plan")
        validate_instances(pool["instances"])
    check(
        plan["plan_sha256"]
        == _digest({k: v for k, v in plan.items() if k != "plan_sha256"}),
        "Batch plan hash mismatch",
    )
    if type(plan["version"]) is not int or plan["version"] != 1:
        raise ValueError("Unsupported batch plan version")
    _check_attempts(plan["max_attempts"])
    check(
        isinstance(plan["jobs"], list) and plan["jobs"],
        "At least one capture YAML is required to create a batch",
    )
    for index, job in enumerate(plan["jobs"], 1):
        name = f"job-{index:06d}"
        if (
            not isinstance(job, dict)
            or job.get("job_id") != name
            or job.get("config") != f"jobs/{name}/capture.yaml"
            or not isinstance(job.get("source"), str)
            or not Path(job["source"]).is_absolute()
            or not isinstance(job.get("config_sha256"), str)
        ):
            raise ValueError(f"{name}: invalid batch job or config path")


def _snapshots(root, plan, archives=None, *, published=False):
    """Write missing snapshots only before publication. Never repair committed data."""
    for index, job in enumerate(plan["jobs"], 1):
        path = root / job["config"]
        for directory in (root / "jobs", path.parent):
            if directory.is_symlink():
                raise ValueError(f"{directory}: refusing symlink in batch path")
            if archives is not None and not directory.exists():
                directory.mkdir()
                _sync_directory(directory.parent)
        if archives is not None and any(path.parent.glob("attempt-*")):
            raise ValueError(
                f"{path.parent}: existing attempts without a committed plan"
            )
        if not _regular_path(path).exists():
            if archives is None:
                raise ValueError(f"{path}: missing frozen configuration")
            digest = job["config_sha256"]
            if not isinstance(archives, dict) or not isinstance(
                archives.get(digest), str
            ):
                raise ValueError(f"{path}: missing initialization data")
            data = base64.b64decode(archives[digest], validate=True)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"{path}: initialization hash mismatch")
            _atomic_bytes(path, data)
        expected, _ = _job(
            index,
            path,
            job["source"],
            published_hash=job["config_sha256"] if published else None,
        )
        check(
            _digest(expected) == _digest(job),
            f"{path}: frozen configuration hash or metadata mismatch",
        )


def read_plan(root: Path, *, published=False) -> dict:
    """Allow archived request fields only for offline reading of published takes."""
    plan = json.loads(_regular_path(root / _PLAN).read_bytes())
    _validate_header(plan)
    _snapshots(root, plan, published=published)
    return plan


def _match_request(plan, configs, max_attempts):
    check(
        max_attempts is None or max_attempts == plan["max_attempts"],
        "Cannot change max_attempts on resume",
    )
    if configs:
        if len(configs) != len(plan["jobs"]):
            raise ValueError("Batch configuration count changed")
        for job, path in zip(plan["jobs"], configs):
            if not path.is_file():
                raise ValueError(f"{path}: capture YAML must be a regular file")
            if file_sha256(path) != job["config_sha256"]:
                raise ValueError(
                    f"{job['job_id']}: configuration hash or order changed"
                )


def initial_reservation(root: Path):
    """Read pool constraints and temporary serial defaults before taking endpoint locks."""
    journal = _regular_path(root / _INIT)
    pending = json.loads(journal.read_bytes()) if journal.exists() else {}
    check(
        isinstance(pending, dict) and (not pending or "plan" in pending),
        "Invalid batch initialization journal",
    )
    path = _regular_path(root / _PLAN)
    plan = json.loads(path.read_bytes()) if path.exists() else pending.get("plan")
    if plan is None:
        return None, {}
    _validate_header(plan)
    if pending and pending["plan"] != plan:
        raise ValueError("Batch initialization journal differs from committed plan")
    return plan.get("pool"), pending.get("serial", {})


def open_plan(
    root: Path,
    configs: list[Path],
    max_attempts: int | None = None,
    *,
    pool=None,
    serial=None,
) -> dict:
    """Create or resume a plan while the caller holds the batch directory lock."""
    if max_attempts is not None:
        _check_attempts(max_attempts)
    if _regular_path(root / _PLAN).exists():
        plan = read_plan(root)
        _match_request(plan, configs, max_attempts)
        return plan
    # The temporary journal preserves the exact original bytes across interruptions
    # between snapshot writes. No recorder may run before batch_plan.json is visible.
    journal = _regular_path(root / _INIT)
    if journal.exists():
        if (root / "batch_state.json").exists() or (
            root / "batch_acceptance.json"
        ).exists():
            raise ValueError(f"{root}: existing batch results without a committed plan")
        pending = json.loads(journal.read_bytes())
        if not isinstance(pending, dict) or set(pending) - {"serial"} != {
            "plan",
            "archives",
        }:
            raise ValueError("Invalid batch initialization journal")
        plan, archives = pending["plan"], pending["archives"]
        _validate_header(plan)
        _match_request(plan, configs, max_attempts)
    else:
        # A SIGKILL during the very first atomic write can leave an uncommitted
        # tempfile. It cannot contain recorder output and is never used as input.
        if any(
            p.is_symlink()
            or not p.is_file()
            or not re.fullmatch(r"\.batch_init\.json-[a-z0-9_]{8}", p.name)
            for p in root.iterdir()
        ):
            raise ValueError(f"{root}: new batch requires an empty directory")
        jobs, archives = [], {}
        for index, path in enumerate(configs, 1):
            job, data = _job(index, path, str(path.resolve()))
            jobs.append(job)
            archives[job["config_sha256"]] = base64.b64encode(data).decode("ascii")
        plan = {"version": 1, "max_attempts": max_attempts or 2, "jobs": jobs}
        if pool is not None:
            plan["pool"] = pool
        plan["plan_sha256"] = _digest(plan)
        _validate_header(plan)
        pending = {"plan": plan, "archives": archives}
        if serial is not None:
            pending["serial"] = serial
        atomic_json(journal, pending)
    _snapshots(root, plan, archives)
    atomic_json(root / _PLAN, plan)
    # Serial server settings are mutable on resume, so keep them out of the
    # immutable plan hash. Retire the journal once batch_state.json owns them.
    if "serial" not in pending:
        finish_initialization(root)
    return plan


def finish_initialization(root):
    journal = _regular_path(root / _INIT)
    if journal.exists():
        journal.unlink()
        _sync_directory(root)
