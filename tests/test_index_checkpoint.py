"""Crash boundaries and bounded index memory, independent of the CARLA server."""
import errno
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from config.config_manager import ConfigManager, ConfigValidationError
from core.index_checkpoint import recording_lock, recover_interrupted, verify_checkpoint
from core.recording_index import LabelFrames, table
from core.types import WorldLabels
from recorder.index_manager import IndexManager
from recorder.world import WorldActor
from tools.preview_recording import Recording


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / 'dataset_info.json'
        self.config = dict(recording=dict(frame_step=2, frame_total=9, index_segment_frames=2),
                           world_settings=dict(synchronous_mode=True, fixed_delta_seconds=.05),
                           actors=[dict(type='vehicle.test', name='ego',
                                        sensors=[dict(name='front', type='sensor.camera.rgb')])])
        self.index = IndexManager(str(self.root), self.config)
        self.index.publish_run(status='running')

    def read(self):
        meta = json.loads(self.manifest.read_bytes())
        verify_checkpoint(self.root, meta)
        return meta

    def emit(self, frame):
        self.index.collect_frame_info(frame, frame / 20, {
            'ego': {'type': 'vehicle', 'sensors': {'front': {'file': f'{frame:010d}.png'}}},
            'world': {'type': 'world', 'objects_count': 1, 'file': f'{frame:010d}.pkl'}})

    def test_incremental_buffers_cross_segment_clock_and_short_tail(self):
        for i in range(5):
            self.emit(100 + 2*i)
            meta = self.read()
            self.assertEqual(meta['complete_frame_groups'], (i+1)//2 * 2)
            self.assertEqual(len(self.index.master_index_data), (i+1) % 2)
            self.assertEqual(len(self.index.world_index_data), (i+1) % 2)
            if i == 1:
                with self.assertRaisesRegex(ValueError, 'expected 2 world steps'):
                    self.emit(106)
                with self.assertRaisesRegex(ValueError, 'without all'):
                    self.index.publish_run(status='complete')
        self.index.finalize()
        self.index.finalize()
        self.index.publish_run(status='complete')
        meta = self.read()
        self.assertEqual(meta['index_checkpoint']['segments'], 3)
        self.assertEqual(meta['sensor_observations'], {'ego/front': 5})
        self.assertAlmostEqual(meta['duration_seconds'], .4)
        for name in meta['index_checkpoint']['files']:
            self.assertEqual([int(row['frame']) for row in table(self.root / name)], list(range(100, 110, 2)))

    def test_failed_append_does_not_retry_or_publish_uncommitted_groups(self):
        for frame in (100, 102, 104):
            self.emit(frame)
        original = self.index._append_rows

        def fail(relative, rows):
            if relative.endswith('objects_index.csv'):
                raise OSError(errno.ENOSPC, 'disk full')
            return original(relative, rows)

        with patch.object(self.index, '_append_rows', side_effect=fail):
            with self.assertRaisesRegex(OSError, 'disk full'):
                self.emit(106)
            self.index.finalize()
        self.index.publish_run(status='partial', failure_reason='disk full')
        meta = self.read()
        self.assertEqual(meta['last_complete_frame'], 102)
        self.assertEqual(meta['sensor_observations'], {'ego/front': 2})
        self.assertEqual(len(table(self.root / 'ego/sensor_index.csv')), 4)
        self.assertEqual(len(Recording(self.root).indices), 2)
        with self.assertRaisesRegex(RuntimeError, 'refusing additional'):
            self.emit(108)

    def test_orphan_after_all_appends_exposes_only_committed_prefix(self):
        for frame in (100, 102, 104):
            self.emit(frame)
        with patch('core.index_checkpoint.os.replace', side_effect=OSError('interrupted')):
            with self.assertRaisesRegex(OSError, 'interrupted'):
                self.emit(106)
        self.assertEqual(self.read()['last_complete_frame'], 102)
        poses = self.root / 'ego/front/poses.csv'
        poses.parent.mkdir()
        poses.write_bytes((self.root / 'master_index.csv').read_bytes())
        for path in self.root.rglob('*.csv'):
            with path.open('ab') as stream:
                stream.write(b'108,\xc3')
        with recording_lock(self.root), self.assertRaisesRegex(RuntimeError, 'Active recorder'):
            recover_interrupted(self.root)
        self.assertEqual(recover_interrupted(self.root)['status'], 'partial')
        self.assertEqual(len(Recording(self.root).frames), 2)
        frames = LabelFrames(self.root, 'ego', ['front'], world=True)
        for source in (frames.clock, frames.poses['front'], frames.index, frames.world):
            self.assertEqual(list(source), [100, 102])
        with self.assertRaisesRegex(ValueError, 'interrupted'):
            recover_interrupted(self.root)

    def test_corrupt_prefix_blocks_recovery_and_preserves_metadata(self):
        self.emit(100)
        self.emit(102)
        before = self.manifest.read_bytes()
        path = self.root / 'master_index.csv'
        data = path.read_bytes()
        for bad, error in [(data[:-1], 'truncated'), (data.replace(b'100', b'101'), 'hash mismatch')]:
            path.write_bytes(bad)
            with self.assertRaisesRegex(ValueError, error):
                recover_interrupted(self.root)
            self.assertEqual(self.manifest.read_bytes(), before)

    def test_empty_orphan_is_failed_and_complete_run_is_protected(self):
        self.assertEqual(recover_interrupted(self.root)['status'], 'failed')
        self.index.publish_run(status='running')
        for frame in range(100, 110, 2):
            self.emit(frame)
        self.index.finalize()
        self.index.publish_run(status='complete')
        with self.assertRaisesRegex(ValueError, 'interrupted'):
            recover_interrupted(self.root)
        with (self.root / 'master_index.csv').open('ab') as stream:
            stream.write(b'112,')
        with self.assertRaisesRegex(ValueError, 'unexpected tail'):
            self.read()

    def test_empty_world_writes_readable_snapshot(self):
        world = Mock()
        world.get_environment_objects.return_value = []
        world.get_actors.return_value = []
        actor = WorldActor(0, world, str(self.root))
        result = actor.save_to_disk(22, 1.1)
        with (Path(actor.save_dir) / result['file']).open('rb') as stream:
            self.assertEqual(WorldLabels(stream).load(), [])

    def test_segment_size_must_be_a_positive_integer(self):
        for size in (True, 0, -1, .5, '100'):
            with self.assertRaisesRegex(ConfigValidationError, 'index_segment_frames'):
                ConfigManager()._validate_recording_settings(
                    dict(self.config['recording'], map='Town01_Opt', index_segment_frames=size), 'test')
