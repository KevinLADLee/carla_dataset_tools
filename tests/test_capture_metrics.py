"""Run the capture monitor on tiny offline commands. No CARLA or GPU required."""
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import capture_metrics


class CaptureMetricsTests(unittest.TestCase):
    def test_p95_nearest_rank_counts_repeated_durations(self):
        self.assertIsNone(capture_metrics.p95_ms(Counter()))
        self.assertEqual(capture_metrics.p95_ms(Counter({1001: 1, 7: 19})), .007)
        self.assertEqual(capture_metrics.p95_ms(Counter({1001: 2, 7: 18})), 1.001)

    def test_whole_device_gpu_samples_and_unavailable_telemetry(self):
        with patch('tools.capture_metrics.subprocess.check_output') as smi:
            smi.return_value = '0, 4412\n1, 151\n'
            self.assertEqual(capture_metrics.gpu_memory(), {'0': 4412, '1': 151})
            smi.return_value = '0, [N/A]\n'
            self.assertEqual(capture_metrics.gpu_memory(), {})
            smi.side_effect = FileNotFoundError()
            self.assertEqual(capture_metrics.gpu_memory(), {})

    def run_monitor(self, output, command, *options, stdout=subprocess.PIPE):
        # Keep the GPU utility out of PATH, even on workstations with a driver.
        return subprocess.run(
            [sys.executable, capture_metrics.__file__, '--output', output, '--interval', '.02',
             *options, '--', sys.executable, '-u', '-c', command],
            stdout=stdout, stderr=subprocess.PIPE, timeout=10, env=dict(os.environ, PATH=str(output.parent)))

    def test_trace_log_passthrough_disk_and_failed_recorder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'du').symlink_to(shutil.which('du'))
            data = root / 'take'
            data.mkdir()
            (data / 'capture.yaml').write_bytes(b'0' * 16384)
            output = root / 'metrics.json'
            line = ('2026-12-15 12:01:32 - __main__ - INFO - Data saved (frame 413), cost 1.013s\n'
                    '2026-12-15 12:01:32 - __main__ - INFO - Data saved (frame 414), cost 1.013467s')
            result = self.run_monitor(
                output, f'import sys,time; print({line!r}); print("oops",file=sys.stderr); '
                'time.sleep(.20); sys.exit(17)', '--data-dir', data)
            self.assertEqual(result.returncode, 17)
            self.assertEqual(result.stdout, (line + '\n').encode())
            self.assertEqual(result.stderr, b'oops\n')
            report = json.loads(output.read_text())
            self.assertEqual(report['exit_code'], 17)
            self.assertEqual(report['saved_frames'], 2)
            self.assertEqual(report['last_frame'], 414)
            self.assertEqual(report['save_p95_ms'], 1013.467)
            self.assertGreaterEqual(report['wall_seconds'], .20)
            self.assertGreater(report['client_peak_rss_kib'], 0)
            self.assertGreater(report['disk_allocated_bytes'], 0)
            self.assertEqual(report['gpu_peak_mib_by_device'], {})
            rows = [json.loads(line) for line in (root / report['trace']).read_text().splitlines()]
            self.assertTrue(any(r['last_frame'] == 414 and r['client_rss_kib'] for r in rows))

    def test_metrics_write_failure_does_not_change_recorder_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            occupied = Path(tmp) / 'full'
            occupied.touch()
            result = self.run_monitor(occupied / 'metrics.json', 'print("finished")')
            self.assertEqual(result.returncode, 0)
            self.assertEqual(result.stdout, b'finished\n')
            self.assertIn(b'Cannot write capture metrics', result.stderr)

    @unittest.skipUnless(Path('/dev/full').is_char_device(), 'Requires /dev/full')
    def test_full_stdout_still_drains_logs_and_preserves_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp, open('/dev/full', 'ab', buffering=0) as full:
            output = Path(tmp) / 'metrics.json'
            result = self.run_monitor(
                output, 'import sys; print("log\\n" * 65536); '
                'print("Data saved (frame 777), cost 0.014592s"); sys.exit(19)', stdout=full)
            self.assertEqual(result.returncode, 19, result.stderr)
            report = json.loads(output.read_text())
            self.assertTrue(report['stdout_error'])
            self.assertEqual(report['exit_code'], 19)
            self.assertEqual(report['last_frame'], 777)
            self.assertEqual(report['save_p95_ms'], 14.592)
