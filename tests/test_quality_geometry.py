"""Offline contracts for first-frame identity evidence."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.quality import reappearance


ROOT = Path(__file__).resolve().parents[1]


class QualityGeometryTests(unittest.TestCase):
    def test_import_without_recorder_tests_simulator_or_preview(self):
        script = """
import sys
sys.path.insert(0, sys.argv[1])
for module in ('tests', 'carla', 'open3d', 'recorder', 'data_recorder',
               'tools.preview_recording', 'tools._preview_layout', 'imageio_ffmpeg'):
    sys.modules[module] = None
from tools.quality.reappearance import audit, audit_stream_clocks
"""
        subprocess.run([sys.executable, '-I', '-c', script, ROOT], check=True)

    def test_geometry_requires_recorded_rays_and_continuous_frames(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            config = (ROOT / 'config/examples/town10hd_flow.yaml').read_bytes()
            (root / 'capture.yaml').write_bytes(config)
            manifest = root / 'dataset_info.json'
            meta = dict(status='complete', server_version='1.0', client_version='1.0',
                        config_sha256=hashlib.sha256(config).hexdigest())
            manifest.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, 'Missing visibility probes'):
                reappearance.audit(root)
            meta.update(visibility_reference='visibility_rays.jsonl',
                        visibility_probes=[['ego_vehicle/instance_front', 'delivery_van']])
            manifest.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, 'Missing visibility rays'):
                reappearance.audit(root)
            (root / 'visibility_rays.jsonl').touch()
            ini = reappearance.VISIBILITY.read_bytes()
            (root / 'Engine.ini').write_bytes(ini)
            meta['renderer'] = dict(mode='capture', sha256=hashlib.sha256(ini).hexdigest())
            manifest.write_text(json.dumps(meta))
            (root / 'render_server.json').write_text(json.dumps(meta['renderer']))
            (root / 'master_index.csv').write_text('frame,timestamp\n101,5.05\n103,5.10\n')
            with self.assertRaisesRegex(ValueError, 'Unexpected master frames'):
                reappearance.audit(root, expected_frames=2)
            self.assertFalse((root / 'reappearance.json').exists())

    def test_clock_check_rejects_duplicate_reordered_and_shifted_samples(self):
        config = dict(actors=[dict(name='ego_vehicle', sensors=[dict(name='hss_lidar')])])
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / 'ego_vehicle/hss_lidar/poses.csv'
            path.parent.mkdir(parents=True)
            data = 'frame,timestamp\n20,1.00\n21,1.05\n'
            (root / 'master_index.csv').write_text(data)
            path.write_text(data)
            clocks = reappearance.audit_stream_clocks(root, config=config)
            self.assertEqual(clocks['hss_lidar']['samples'], 2)
            for rows in ('20,1.00\n20,1.00', '21,1.05\n20,1.00', '20,1.00\n21,1.10'):
                with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, 'hss_lidar failed'):
                    path.write_text('frame,timestamp\n' + rows)
                    reappearance.audit_stream_clocks(root, config=config)
