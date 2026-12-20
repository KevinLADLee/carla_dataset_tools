import hashlib
from collections import Counter, defaultdict
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from recorder import render_server
from recorder.visibility_reference import VisibilityReference
from tests.validate_render_reappearance import add_camera_votes, bind_frame, transitions
from tools.town10hd_batch import capture, complete_run


class ManagedRenderTests(unittest.TestCase):
    def test_multiview_binding_rejects_overlap_and_counts_distinct_frames(self):
        codes, evidence = {}, defaultdict(Counter)
        for _ in range(3):
            proposals = defaultdict(set)
            add_camera_votes({1780: ['van', 'sedan']}, proposals)
            add_camera_votes({1780: ['sedan']}, proposals)
            bind_frame(proposals, codes, evidence)
        self.assertEqual(codes, {'sedan': 1780})
        for _ in range(2):
            bind_frame({'van': {1708}}, codes, evidence)
        self.assertNotIn('van', codes)
        bind_frame({'van': {1708}}, codes, evidence)
        self.assertEqual(codes, {'van': 1708, 'sedan': 1780})
        for _ in range(4):
            bind_frame({'van': {1780}, 'third': {1708}}, codes, evidence)
        self.assertNotIn('third', codes)
        self.assertEqual(codes['van'], 1708)

    def test_visibility_reference_cannot_publish_rays_across_world_ticks(self):
        reference = VisibilityReference.__new__(VisibilityReference)
        reference.views = {}
        reference.stream = StringIO()
        reference.world = Mock()
        reference.world.get_snapshot.return_value.frame = 42
        snapshot = Mock(frame=41)
        with self.assertRaisesRegex(RuntimeError, '41 to 42'):
            reference.observe(snapshot)
        self.assertEqual(reference.stream.getvalue(), '')

    def test_capture_and_stock_archive_only_their_own_engine_ini(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'CarlaUnreal.sh').touch()
            with (patch.dict(os.environ, CARLA_ROOT=temp),
                  patch.object(render_server.tempfile, 'gettempdir', return_value=temp),
                  patch.object(render_server.socket, 'socket'),
                  patch.object(render_server.socket, 'create_connection'),
                  patch.object(render_server.carla, 'Client') as client,
                  patch.object(render_server.subprocess, 'Popen') as popen,
                  patch.object(render_server, 'stop_process_group') as stop):
                client.return_value.get_server_version.return_value = '1.0'
                popen.return_value.poll.return_value = None
                popen.return_value.pid = 9876
                for mode, content in [('capture', render_server.VISIBILITY.read_bytes()),
                                      ('stock', b'[SystemSettings]\n')]:
                    folder = root / mode
                    folder.mkdir()
                    with render_server.launch(folder, '127.0.0.1', 3100, mode) as info:
                        self.assertEqual(info, json.loads((folder / 'render_server.json').read_text()))
                        self.assertEqual(info['launcher_pid'], 9876)
                        self.assertEqual(info['sha256'], hashlib.sha256(content).hexdigest())
                        userdir = Path(next(v.split('=', 1)[1] for v in info['arguments'] if v.startswith('-UserDir=')))
                        self.assertEqual((userdir / 'Saved/Config/Linux/Engine.ini').read_bytes(), content)
                        self.assertEqual((folder / 'Engine.ini').read_bytes(), content)
                    self.assertFalse(userdir.exists())
                client.return_value.get_server_version.return_value = '0.9.16'
                with self.assertRaisesRegex(RuntimeError, 'Expected CARLA 1.0'):
                    with render_server.launch(root, '127.0.0.1', 3100, 'capture'):
                        self.fail('A mismatched server cannot own a recording')
                self.assertEqual(stop.call_count, 3)

    def test_managed_batch_can_only_resume_matching_archived_settings(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / 'record_1'
            folder.mkdir()
            digest = hashlib.sha256(b'yaml').hexdigest()
            manifest = dict(status='complete', config_sha256=digest)
            def save():
                (folder / 'dataset_info.json').write_text(json.dumps(manifest))
            save()
            (folder / 'capture.yaml').write_bytes(b'yaml')
            ini = render_server.VISIBILITY.read_bytes()
            renderer = dict(mode='capture', sha256=hashlib.sha256(ini).hexdigest())
            self.assertIsNone(complete_run(root, digest, renderer=renderer))
            manifest['renderer'] = dict(mode='stock', sha256='other')
            save()
            self.assertIsNone(complete_run(root, digest, renderer=renderer))
            manifest['renderer'] = renderer
            save()
            (folder / 'Engine.ini').write_bytes(ini)
            self.assertEqual(complete_run(root, digest, renderer=renderer), folder)
            (folder / 'Engine.ini').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Archived renderer'):
                complete_run(root, digest, renderer=renderer)

    def test_first_return_has_no_grace_frame(self):
        states = ['visible', 'blocked', 'blocked', 'blocked', 'uncertain', 'visible', 'visible']
        for pixels, delay in [([10, 0, 0, 0, 0, 0, 12], 1), ([10, 0, 0, 0, 3, 7, 12], -1)]:
            rows = [dict(frame=i, geometry=state, instance=71, pixels=n, image_pixels=n,
                         camera='front', target='walker', kind='pedestrian', actor_id=43, labelled_hits=2)
                    for i, (state, n) in enumerate(zip(states, pixels))]
            event, = transitions(rows)
            self.assertEqual(event['before'], 0)
            self.assertEqual(event['complete_hidden_ticks'], 3)
            self.assertEqual(event['first_geometry'], 5)
            self.assertEqual(event['delay_ticks'], delay)
            self.assertEqual(event['pixels_on_reappearance'], pixels[5])
            rows[2]['geometry'] = 'outside'
            self.assertEqual(transitions(rows), [])

    def test_batch_forwards_launch_mode_and_reuses_the_completed_segment(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = b'scenario'
            digest = hashlib.sha256(source).hexdigest()
            ini = render_server.VISIBILITY.read_bytes()
            renderer = dict(mode='capture', sha256=hashlib.sha256(ini).hexdigest())

            def record(argv, **kwargs):
                self.assertEqual(argv[-2:], ['--launch-server', 'capture'])
                folder = root / 'record_smoke'
                folder.mkdir()
                (folder / 'Engine.ini').write_bytes(ini)
                (folder / 'capture.yaml').write_bytes((root / 'input.yaml').read_bytes())
                (folder / 'dataset_info.json').write_text(json.dumps(
                    dict(status='complete', config_sha256=digest, renderer=renderer)))
                return Mock(returncode=0)

            with patch('tools.town10hd_batch.subprocess.run', side_effect=record) as run:
                for _ in range(2):
                    self.assertEqual(capture(root, source, digest, 'localhost', 3100, renderer), root / 'record_smoke')
                run.assert_called_once()
