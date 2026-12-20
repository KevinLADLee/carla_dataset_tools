"""Sample a dedicated batch experiment's descendants and whole-device VRAM on Linux."""
import json
from pathlib import Path
import statistics
import threading
import time

import psutil

from tools.capture_metrics import gpu_memory


MIB = 1024 ** 2


def summarize(rows, interval):
    report = dict(sample_count=len(rows), interval_seconds=interval, trace='resources.jsonl',
                  scope='Harness descendants (excluding harness) and whole-device GPU memory')
    for field in ('rss', 'pss', 'server_rss', 'client_rss'):
        values = [row[field + '_mib'] for row in rows if row[field + '_mib'] is not None]
        report[field + '_samples'] = len(values)
        report['peak_' + field + '_mib'] = max(values, default=None)
        report['mean_' + field + '_mib'] = statistics.fmean(values) if values else None
    devices = {key for row in rows for key in row['gpu_mib_by_device']}
    gpu = {key: [r['gpu_mib_by_device'][key] for r in rows if key in r['gpu_mib_by_device']]
           for key in sorted(devices)}
    report['gpu_samples_by_device'] = {k: len(v) for k, v in gpu.items()}
    report['gpu_peak_mib_by_device'] = {k: max(v) for k, v in gpu.items()}
    report['gpu_mean_mib_by_device'] = {k: statistics.fmean(v) for k, v in gpu.items()}
    return report


class ResourceSampler:
    """Use around the scheduler lifetime, after launching the dedicated servers."""

    def __init__(self, root, interval=1.0):
        self.root = Path(root).resolve()
        self.interval = interval
        self.parent = psutil.Process()
        self.known = {}
        self.stop = threading.Event()
        self.summary = None
        self.error = None

    def _processes(self):
        # psutil's process identity includes birth time. Keep a handle even if
        # the scheduler dies and reparenting moves a recorder out of the tree.
        for proc in self.parent.children(recursive=True):
            self.known[proc.pid] = proc
        # A recorder can also be orphaned between samples before we ever saw it.
        for proc in psutil.process_iter(['cmdline']):
            if proc.pid in self.known:
                continue
            args = proc.info['cmdline'] or []
            if '--output-root' in args and any(a.endswith('data_recorder.py') for a in args):
                targets = args[args.index('--output-root') + 1:]
                if targets and Path(targets[0]).is_relative_to(self.root):
                    self.known[proc.pid] = proc
        live = {}
        for pid, proc in list(self.known.items()):
            try:
                if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
                    del self.known[pid]
                    continue
                role = 'server' if any('CarlaUnreal' in arg for arg in proc.cmdline()) else 'client'
                born = proc.create_time()
                try:
                    info = proc.memory_full_info()
                except psutil.AccessDenied:
                    info = proc.memory_info()
                pss = getattr(info, 'pss', None)
                live[pid] = dict(role=role, created_at=born, rss_mib=info.rss / MIB,
                                 pss_mib=pss / MIB if pss is not None else None)
            except (psutil.NoSuchProcess, ProcessLookupError):
                del self.known[pid]
        return live

    def _sample(self):
        elapsed = time.monotonic() - self.start
        stamp = time.time()
        live = self._processes()
        values = list(live.values())
        pss = [p['pss_mib'] for p in values]
        return dict(elapsed_seconds=elapsed, timestamp=stamp, processes=live,
                    rss_mib=sum(p['rss_mib'] for p in values),
                    server_rss_mib=sum(p['rss_mib'] for p in values if p['role'] == 'server'),
                    client_rss_mib=sum(p['rss_mib'] for p in values if p['role'] == 'client'),
                    pss_mib=sum(pss) if None not in pss else None,
                    gpu_mib_by_device=gpu_memory())

    def _monitor(self):
        try:
            deadline = self.start + self.interval
            while not self.stop.wait(max(0, deadline - time.monotonic())):
                self._write()
                deadline += self.interval
                if deadline < time.monotonic():
                    deadline = time.monotonic() + self.interval
        except Exception as exc:
            self.error = exc

    def _write(self):
        self.stream.write(json.dumps(self._sample()) + '\n')
        self.stream.flush()

    def __enter__(self):
        self.start = time.monotonic()
        self.stream = (self.root / 'resources.jsonl').open('x')
        try:
            self._write()
            self.thread = threading.Thread(target=self._monitor, daemon=True)
            self.thread.start()
        except BaseException:
            self.stream.close()
            raise
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop.set()
        self.thread.join()
        self.stream.close()
        with (self.root / 'resources.jsonl').open() as trace:
            self.summary = summarize([json.loads(line) for line in trace], self.interval)
        if self.error:
            self.summary['error'] = repr(self.error)
        (self.root / 'resources.json').write_text(json.dumps(self.summary, indent=2) + '\n')
        if self.error and not exc:
            raise self.error
