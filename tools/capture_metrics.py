"""Monitor a single CARLA recorder without importing its dependencies.

    python tools/capture_metrics.py --output audit/metrics.json --data-dir takes \
        -- .venv/bin/python -u data_recorder.py --profile simple --output-root takes

Use a dedicated data directory. Disk usage includes its entire tree at exit.
The JSONL trace samples the client process and whole GPUs, including other jobs.
"""

import argparse
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

SAVED = re.compile(rb"Data saved \(frame (\d+)\), cost (\d+)\.(\d{3}(?:\d{3})?)s")


def p95_ms(histogram_us):
    """Nearest rank in integer microseconds, reported in milliseconds."""
    rank = math.ceil(histogram_us.total() * 0.95)
    for us in sorted(histogram_us):
        rank -= histogram_us[us]
        if rank <= 0:
            return us / 1000
    return None


def gpu_memory():
    try:
        rows = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
        return {
            index.strip(): int(mib)
            for index, mib in (row.split(",") for row in rows.splitlines())
        }
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}


def sample(pid, started, stop, interval, trace, metrics):
    """Sample off the log drain path so a slow GPU query never stalls capture."""
    status = Path(f"/proc/{pid}/status")
    while not stop.is_set():
        try:
            fields = {
                key: int(value.split()[0])
                for key, _, value in (
                    line.partition(":") for line in status.read_text().splitlines()
                )
                if key in ("VmRSS", "VmHWM")
            }
        except (OSError, ValueError, IndexError):
            fields = {}
        row = dict(
            wall_seconds=round(time.monotonic() - started, 3),
            saved_frames=metrics["saved_frames"],
            last_frame=metrics["last_frame"],
            client_rss_kib=fields.get("VmRSS"),
        )
        if "VmHWM" in fields:
            metrics["client_peak_rss_kib"] = max(
                metrics["client_peak_rss_kib"] or 0, fields["VmHWM"]
            )
        row["gpu_mib_by_device"] = gpu_memory()
        peaks = metrics["gpu_peak_mib_by_device"]
        for index, mib in row["gpu_mib_by_device"].items():
            peaks[index] = max(peaks.get(index, 0), mib)
        if trace:
            try:
                with trace.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row) + "\n")
            except OSError as exc:
                metrics["trace_error"] = str(exc)
                trace = None
        stop.wait(interval)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--data-dir", type=Path, help="Dedicated capture root for final disk usage"
    )
    parser.add_argument(
        "--interval", type=float, default=5, help="Sample interval in seconds"
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command[:1] != ["--"] or len(args.command) < 2:
        parser.error("specify -- followed by the recorder command")
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("interval must be finite and positive")
    trace = args.output.with_suffix(".samples.jsonl")
    metrics = dict(
        saved_frames=0,
        last_frame=None,
        client_peak_rss_kib=None,
        gpu_peak_mib_by_device={},
        gpu_scope="whole device, sampled",
        interval_seconds=args.interval,
        disk_allocated_bytes=None,
        trace=trace.name,
    )
    try:
        trace.parent.mkdir(parents=True, exist_ok=True)
        trace.write_bytes(b"")
    except OSError as exc:
        metrics["trace_error"] = str(exc)
        trace = None
    histogram_us, stop = Counter(), threading.Event()
    started = time.monotonic()
    with subprocess.Popen(args.command[1:], stdout=subprocess.PIPE) as child:
        # Preserve the recorder's graceful shutdown and partial-index handling.
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda number, frame: child.send_signal(number))
        worker = threading.Thread(
            target=sample,
            args=(child.pid, started, stop, args.interval, trace, metrics),
        )
        worker.start()
        try:
            for line in child.stdout:
                # A full log disk or closed pipe must not close the child's
                # stdout. Bypass Python's buffer so exit won't retry a failed
                # flush and replace the recorder's exit code with 120.
                if "stdout_error" not in metrics:
                    try:
                        pending = memoryview(line)
                        while pending:
                            written = os.write(sys.stdout.fileno(), pending)
                            if not written:
                                raise OSError("No progress forwarding recorder stdout")
                            pending = pending[written:]
                    except OSError as exc:
                        metrics["stdout_error"] = str(exc)
                match = SAVED.search(line)
                if match:
                    frame, seconds, fraction = match.groups()
                    histogram_us[
                        int(seconds) * 1_000_000 + int(fraction.ljust(6, b"0"))
                    ] += 1
                    metrics.update(
                        saved_frames=metrics["saved_frames"] + 1, last_frame=int(frame)
                    )
            code = child.wait()
            metrics.update(
                wall_seconds=time.monotonic() - started,
                exit_code=code,
                save_p95_ms=p95_ms(histogram_us),
            )
        finally:
            stop.set()
            worker.join()
    if args.data_dir:
        try:
            usage = subprocess.check_output(
                ["du", "-s", "-B1", "--", str(args.data_dir)], stderr=subprocess.DEVNULL
            )
            metrics["disk_allocated_bytes"] = int(usage.split()[0])
        except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
            metrics["disk_error"] = str(exc)
    try:
        args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"Cannot write capture metrics: {exc}", file=sys.stderr)
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    sys.exit(main())
