"""Resource sampling and reparenting without a running CARLA server or NVIDIA GPU."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import psutil

from tests.parallel_metrics import MIB, ResourceSampler, summarize


class ParallelMetricsTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(TemporaryDirectory())
        self.root = Path(temp).resolve()
        self.sampler = ResourceSampler(self.root)
        self.sampler.start = 0
        self.sampler.parent = Mock()
        self.sampler.parent.children.return_value = []
        self.processes = self.enterContext(patch('tests.parallel_metrics.psutil.process_iter', return_value=[]))
        self.gpu = self.enterContext(patch('tests.parallel_metrics.gpu_memory', return_value={'0': 512}))

    @staticmethod
    def process(pid, argv, rss, pss):
        proc = Mock(pid=pid, info={'cmdline': argv})
        proc.cmdline.return_value = argv
        proc.status.return_value = psutil.STATUS_SLEEPING
        proc.create_time.return_value = 123.5
        proc.memory_full_info.return_value = Mock(rss=rss * MIB, pss=pss * MIB)
        return proc

    def test_simultaneous_peak_and_missing_telemetry(self):
        server = self.process(1, ['/app/CarlaUnreal-Linux-Shipping'], 100, 80)
        client = self.process(2, ['python', 'tools/capture_batch.py'], 20, 15)
        self.sampler.parent.children.return_value = [server, client]
        sample1 = self.sampler._sample()
        server.memory_full_info.side_effect = psutil.AccessDenied(1)
        server.memory_info.return_value = Mock(spec=['rss'], rss=30 * MIB)
        client.memory_full_info.return_value = Mock(rss=80 * MIB, pss=70 * MIB)
        self.gpu.return_value = {}
        sample2 = self.sampler._sample()
        self.assertIsNone(sample2['pss_mib'])
        report = summarize([sample1, sample2], 1)
        self.assertEqual(report['peak_rss_mib'], 120)
        self.assertEqual(report['mean_rss_mib'], 115)
        self.assertEqual(report['peak_server_rss_mib'], 100)
        self.assertEqual(report['peak_client_rss_mib'], 80)
        self.assertEqual(report['pss_samples'], 1)
        self.assertEqual(report['peak_pss_mib'], 95)
        self.assertEqual(report['gpu_samples_by_device'], {'0': 1})
        self.assertEqual(report['gpu_mean_mib_by_device'], {'0': 512})

    def test_orphan_kept_until_process_identity_expires(self):
        recorder = self.process(3, ['python', 'data_recorder.py'], 170, 150)
        self.sampler.parent.children.side_effect = [[recorder], [], []]
        samples = [self.sampler._sample(), self.sampler._sample()]
        self.assertEqual([r['rss_mib'] for r in samples], [170, 170])
        self.assertEqual(samples[1]['processes'][3]['created_at'], 123.5)
        recorder.is_running.return_value = False  # psutil detects a reused PID
        self.assertEqual(self.sampler._sample()['processes'], {})
        self.assertFalse(self.sampler.known)

    def test_orphan_between_samples_matched_by_exact_output_tree(self):
        args = ['python', '/app/data_recorder.py', '--output-root']
        ours = self.process(101, args + [str(self.root / 'batch/jobs')], 190, 180)
        neighbor = self.process(102, args + [str(self.root) + '-other/batch'], 200, 190)
        gone = self.process(103, args + [str(self.root / 'old')], 40, 35)
        gone.memory_full_info.side_effect = psutil.NoSuchProcess(103)
        self.processes.return_value = [ours, neighbor, gone]
        self.assertEqual(set(self.sampler._sample()['processes']), {101})

    def test_context_flushes_files_even_on_exception(self):
        with subprocess.Popen(['sleep', '10']) as child:
            try:
                with self.assertRaisesRegex(RuntimeError, 'experiment stopped'):
                    with ResourceSampler(self.root) as sampler:
                        raise RuntimeError('experiment stopped')
                report = json.loads((self.root / 'resources.json').read_text())
                trace = [json.loads(line) for line in (self.root / report['trace']).read_text().splitlines()]
                self.assertEqual(report, sampler.summary)
                self.assertEqual(report['sample_count'], len(trace))
                self.assertIn(str(child.pid), trace[0]['processes'])
                self.assertGreater(report['peak_rss_mib'], 0)
                self.assertEqual(report['gpu_peak_mib_by_device'], {'0': 512})
                with self.assertRaises(FileExistsError), ResourceSampler(self.root):
                    self.fail('Existing trace was truncated')
            finally:
                child.terminate()
