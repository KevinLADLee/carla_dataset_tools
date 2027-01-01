"""Inspect and recover the durable job ledger. No endpoint or process operations."""

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from core import check
from core.batch_plan import attempt_path
from core.frame_sources import check_attempt_endpoint
from core.index_checkpoint import recover_interrupted


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def read_json(path):
    if path.is_symlink():
        raise ValueError(f"Refusing symlink: {path}")
    return json.loads(path.read_bytes())


def recording(output):
    paths = list(output.glob("record_*"))
    if not paths:
        return None
    if len(paths) != 1 or paths[0].is_symlink() or not paths[0].is_dir():
        raise ValueError(f"{output}: ambiguous recording")
    return paths[0]


def batch_status(root):
    """Read the last persisted heartbeat, without reserving a port or starting a job."""
    state = read_json(Path(root) / "batch_state.json")
    state["counts"] = Counter(job["status"] for job in state["jobs"])
    return state


def job_status(attempts, max_attempts):
    """The same decision applies at child exit and when replaying the ledger."""
    if not attempts:
        return "pending"
    last = attempts[-1]
    if last["status"] in ("failed", "partial"):
        if type(last["retryable"]) is not bool:
            raise ValueError("Invalid retry decision")
        return (
            "retrying"
            if last["retryable"] and len(attempts) < max_attempts
            else "failed"
        )
    if last["status"] not in ("running", "complete"):
        raise ValueError(f"Unknown attempt status: {last['status']}")
    return last["status"]


def load_state(root, plan):
    path = root / "batch_state.json"
    if path.exists():
        state = read_json(path)
    else:
        jobs = [
            dict(job_id=item["job_id"], status="pending", attempts=[], recording=None)
            for item in plan["jobs"]
        ]
        state = dict(
            version=1,
            plan_sha256=plan["plan_sha256"],
            status="pending",
            started_at=now(),
            jobs=jobs,
        )
    if (
        state["version"] != 1
        or state["plan_sha256"] != plan["plan_sha256"]
        or state["status"] not in ("pending", "running", "paused", "failed", "complete")
    ):
        raise ValueError("Batch state and plan do not match")
    known = set()
    for spec, job in zip(plan["jobs"], state["jobs"], strict=True):
        name, attempts = spec["job_id"], job["attempts"]
        check(
            job["job_id"] == name and len(attempts) <= plan["max_attempts"],
            f"{name}: invalid job or attempt count",
        )
        for number, attempt in enumerate(attempts, 1):
            check_attempt_endpoint(plan, state.get("instances"), name, number, attempt)
            output = root / attempt_path(spec, number)
            if (
                attempt["attempt"] != number
                or attempt["output"] != str(output.relative_to(root))
                or output.is_symlink()
                or (output.exists() and not output.is_dir())
            ):
                raise ValueError(f"{name}: invalid attempt path or number")
            known.add(output)
            if number < len(attempts) and (
                attempt["status"] not in ("failed", "partial")
                or attempt.get("retryable") is not True
            ):
                raise ValueError(f"{name}: unexpected extra attempt")
        check(
            job["status"] == job_status(attempts, plan["max_attempts"]),
            f"{name}: inconsistent job status",
        )
    if set(root.glob("jobs/*/attempt-*")) - known:
        raise ValueError(
            "Untracked attempt directory. Refusing to duplicate recordings."
        )
    return state


def retryable(meta):
    """Config and validation failures are terminal. Runtime interruptions have a finite budget."""
    if meta.get("failure_type") in (
        "ConfigValidationError",
        "ValueError",
        "FileNotFoundError",
        "PermissionError",
        "TypeError",
        "KeyError",
    ):
        return False
    message = (meta.get("failure_reason") or "").lower()
    return meta.get("failure_type") in (
        "TimeoutError",
        "InterruptedError",
        "ConnectionError",
        "ConnectionResetError",
        "ConnectionRefusedError",
        "BrokenPipeError",
    ) or any(
        token in message
        for token in (
            "timeout",
            "time-out",
            "timed out",
            "connection",
            "rpc error",
            "server exited",
            "recording interrupted",
            "resource temporarily unavailable",
            "input/output error",
            "stale file handle",
        )
    )


def unstarted(root, attempt):
    # Reuse a reserved attempt (even with a budget of one) when we crashed
    # before launch. Locks exclude a recorder that may still be writing.
    if "pid" in attempt or attempt.get("exit_code") is not None:
        return False
    output = root / attempt["output"]
    files = list(output.iterdir()) if output.exists() else []
    log = output / "recorder.log"
    return not files or (
        files == [log]
        and not log.is_symlink()
        and log.is_file()
        and not log.stat().st_size
    )


def final_manifest(root, attempt):
    path = recording(root / attempt["output"])
    if path is None:
        return None, {}
    attempt["recording"] = str(path.relative_to(root))
    if not (path / "dataset_info.json").is_file():
        return path, {}
    meta = read_json(path / "dataset_info.json")
    if not isinstance(meta, dict) or meta.get("status") not in (
        "running",
        "complete",
        "partial",
        "failed",
    ):
        raise ValueError("Invalid recording status")
    if meta["status"] == "running" and "index_checkpoint" in meta:
        meta = recover_interrupted(path)
    return path, meta
