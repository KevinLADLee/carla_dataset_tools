"""Single owner of all job transitions, child processes and batch publication."""

import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from core import check
from core.batch_plan import atomic_json, attempt_path, finish_initialization, open_plan
from core.frame_sources import batch_token
from core.publication import (
    PUBLICATION_NAME,
    accepted_segment,
    build_publication,
    read_publication,
)
from core.verification import verify_recording

from .dispatch import DispatchQueue
from .runtime import ROOT, BatchOptions, exclusive
from .state import (
    final_manifest,
    job_status,
    load_state,
    now,
    read_json,
    recording,
    retryable,
    unstarted,
)


def reachable(instance):
    """A failed external server must not burn through the queue's retry budget."""
    try:
        with socket.create_connection(
            (instance["host"], instance["port"]), timeout=0.25
        ):
            return True
    except OSError:
        return False


class Scheduler:
    def __init__(self, root, plan, runtime, locks, command_factory=None):
        self.root = root
        self.plan = plan
        self.runtime = runtime
        self.locks = locks
        self.command_factory = command_factory
        self.state = load_state(root, plan)
        if runtime.instances:
            self.state["instances"] = runtime.instances
        self.publication = root / PUBLICATION_NAME
        self.stop_signal = None
        self.segments = {}

    def request_stop(self, signum, frame):
        self.stop_signal = signum

    def save(self, status="running", error=None):
        self.state.update(
            status=status, heartbeat=now(), scheduler_pid=os.getpid(), error=error
        )
        self.state.update(self.runtime.settings)
        atomic_json(self.root / "batch_state.json", self.state)
        if error:
            print(f"Batch {status}: {error}", file=sys.stderr)

    def check_run(self, spec, attempt, path):
        return accepted_segment(
            self.root,
            path,
            spec,
            attempt,
            verify_recording(path, self.root / spec["config"]),
        )

    def finish(self, spec, job, *, recovered=False):
        """The commit marker on disk settles an attempt even if wait() never returned."""
        attempt = job["attempts"][-1]
        try:
            path, meta = final_manifest(self.root, attempt)
        except (ValueError, KeyError, TypeError) as exc:
            # A rejected new attempt must not strand independent jobs. A damaged
            # previously accepted recording is handled separately in reconcile().
            meta = dict(
                status="failed", failure_type="ValueError", failure_reason=str(exc)
            )
        status = meta.get("status")
        error = meta.get("failure_reason") or attempt.get("error")
        exit_code = attempt["exit_code"]
        retry = False
        if status == "complete":
            try:
                check(
                    exit_code in (None, 0),
                    f"Recorder exited {exit_code} despite complete manifest",
                )
                segment = self.check_run(spec, attempt, path)
            except ValueError as exc:
                error, status = str(exc), "failed"
            else:
                self.segments[job["job_id"]] = segment
                job["recording"] = segment["recording"]
        elif status in ("partial", "failed"):
            retry = retryable(meta)
        else:
            # No terminal record. A crash during recovery must not consume a
            # reserved retry simply because we never observed the child's exit.
            retry = (
                (recovered and exit_code is None)
                or (exit_code or 0) < 0
                or status == "running"
            )
            status = "failed"
            if not error:
                error = f"No final manifest, recorder exit {exit_code}. See {attempt['log']}"
        attempt.update(
            status=status,
            recovered=recovered,
            error=error,
            retryable=retry,
            complete_frame_groups=meta.get("complete_frame_groups", 0),
            ended_at=now(),
        )
        job["status"] = job_status(job["attempts"], self.plan["max_attempts"])
        self.save()
        print(job["job_id"], attempt["attempt"], job["status"], error or "", flush=True)

    def capture(self, spec, job, instance):
        reserved = job["status"] == "running"
        number = len(job["attempts"]) + (0 if reserved else 1)
        relative = attempt_path(spec, number)
        output, endpoint = self.root / relative, None
        if instance:
            endpoint = dict(
                instance, token=batch_token(self.plan, job["job_id"], number)
            )
        target = self.runtime.target(output, endpoint)
        config = self.root / spec["config"]
        command = (
            self.command_factory(config, target)
            if self.command_factory
            else target.command(config)
        )
        check(
            isinstance(command, (list, tuple)) and command,
            "Expected a nonempty recorder argument list",
        )
        command = [os.fsdecode(arg) for arg in command]
        attempt = dict(
            attempt=number,
            status="running",
            output=str(relative),
            log=str(relative / "recorder.log"),
            started_at=now(),
            exit_code=None,
            recording=None,
            complete_frame_groups=0,
            command=command,
        )
        if endpoint:
            attempt["capture_endpoint"] = endpoint
        if reserved:
            job["attempts"][-1] = attempt
        else:
            job["attempts"].append(attempt)
        job["status"] = "running"
        self.save()
        output.mkdir(exist_ok=reserved)
        with (self.root / attempt["log"]).open("ab" if reserved else "xb") as log:
            try:
                child = subprocess.Popen(
                    command,
                    cwd=ROOT,
                    pass_fds=self.locks,
                    start_new_session=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            except OSError as exc:
                attempt["error"] = str(exc)
                self.finish(spec, job)
                return None
        attempt["pid"] = child.pid
        self.save()
        return child

    def progress(self, job):
        attempt = job["attempts"][-1]
        path = recording(self.root / attempt["output"])
        if path and (path / "dataset_info.json").is_file():
            try:
                meta = read_json(path / "dataset_info.json")
                committed = meta["complete_frame_groups"]
            except (ValueError, KeyError, TypeError):
                # Finish checking the manifest once the child exits.
                return
            attempt.update(
                recording=str(path.relative_to(self.root)),
                complete_frame_groups=committed,
            )

    def reconcile(self):
        published = self.publication.exists()
        for spec, job in zip(self.plan["jobs"], self.state["jobs"]):
            if job["status"] == "complete":
                attempt = job["attempts"][-1]
                path = recording(self.root / attempt["output"])
                if (
                    not path
                    or str(path.relative_to(self.root)) != job["recording"]
                    or attempt["recording"] != job["recording"]
                ):
                    raise ValueError(
                        f"{job['job_id']}: completed recording missing or changed"
                    )
                self.segments[job["job_id"]] = self.check_run(spec, attempt, path)
            elif published or self.state["status"] == "complete":
                raise ValueError("Published batch contains unfinished tasks")
            elif job["status"] == "running":
                if not unstarted(self.root, job["attempts"][-1]):
                    self.finish(spec, job, recovered=True)

    def _collect(self, queue, active):
        for slot, (child, spec, job) in list(active.items()):
            code = child.poll()
            if code is None:
                continue
            del active[slot]
            job["attempts"][-1]["exit_code"] = code
            self.save()
            self.finish(spec, job)
            if job["status"] == "retrying":
                queue.retry(spec, job, slot, time.monotonic())

    def _launch_ready(self, queue, active, clock):
        for slot, instance, index in queue.ready(active, clock):
            if self.stop_signal:
                break
            # A serial slot has no parallel capture token, but still depends on
            # its external server. Pause before spending a retry while it is down.
            endpoint = instance or self.runtime.settings["server"]
            if not self.runtime.server.launch_server and not reachable(endpoint):
                queue.unavailable[slot] = clock + 1
                continue
            spec, job = queue.pending[index]
            needed = queue.required_gib(
                spec, sum(s["simulation_seconds"] for _, s, _ in active.values())
            )
            if shutil.disk_usage(self.root).free < needed * 2**30:
                if active:
                    break
                return f"Insufficient free disk space for {job['job_id']} ({needed:.3f} GiB)"
            queue.pending.pop(index)
            child = self.capture(spec, job, instance)
            if child is not None:
                active[slot] = (child, spec, job)
                queue.next_start = clock + self.runtime.limits["start_interval"]
        if queue.pending and not active and queue.offline(clock):
            return (
                "No reachable CARLA instance. Restore a server and resume this batch."
            )

    def dispatch(self):
        """Only this loop changes job state. Each slot owns at most one recorder."""
        queue = DispatchQueue(
            self.runtime,
            zip(self.plan["jobs"], self.state["jobs"], strict=True),
            time.monotonic(),
        )
        active = {}
        heartbeat = 0
        while active or queue.pending:
            self._collect(queue, active)
            clock = time.monotonic()
            if active and clock >= heartbeat:
                for _, _, job in active.values():
                    self.progress(job)
                self.save()
                heartbeat = clock + 1
            if not active and self.stop_signal and queue.pending:
                self.save("paused", signal.Signals(self.stop_signal).name)
                return 128 + self.stop_signal
            error = self._launch_ready(queue, active, clock)
            if error:
                self.save("paused", error)
                return 1
            if active or queue.pending:
                time.sleep(0.05)
        return 0

    def run(self):
        self.reconcile()
        code = self.dispatch()
        if code:
            return code
        if len(self.segments) != len(self.plan["jobs"]):
            self.save("failed", "One or more jobs failed")
            return 1
        result = build_publication(self.root, self.plan, self.segments)
        if self.publication.exists():
            check(
                read_publication(self.root) == result,
                "Published batch differs from verified recordings",
            )
        else:
            atomic_json(self.publication, result)
        if self.state["status"] != "complete":
            self.save("complete")
        return 0


def run_batch(
    output,
    configs=(),
    *,
    options=BatchOptions(),
    handle_signals=False,
    command_factory=None,
):
    """Submit or resume a batch. Set handle_signals on the main thread to request graceful interruption."""
    root = Path(output).resolve()
    root.mkdir(exist_ok=True, parents=True)
    with exclusive(root, options) as (runtime, locks), ExitStack() as signals:
        pool = None
        if runtime.instances:
            pool = dict(
                instances=runtime.instances,
                launch_server=runtime.server.launch_server,
                limits=runtime.limits,
            )
        plan = open_plan(
            root,
            list(map(Path, configs)),
            options.max_attempts,
            pool=pool,
            serial=runtime.settings if pool is None else None,
        )
        check(
            bool(runtime.instances) == ("pool" in plan),
            "Cannot switch between parallel and serial capture on resume",
        )
        scheduler = Scheduler(root, plan, runtime, locks, command_factory)
        if pool is None and not (root / "batch_state.json").exists():
            scheduler.state.update(runtime.settings)
            atomic_json(root / "batch_state.json", scheduler.state)
        finish_initialization(root)
        if handle_signals:
            for sig in (signal.SIGINT, signal.SIGTERM):
                signals.callback(
                    signal.signal, sig, signal.signal(sig, scheduler.request_stop)
                )
        return scheduler.run()
