"""Carry pre-encoding digests through committed indices without decoding the payloads."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from config.sensor_catalog import RT_DISTANCE
from core.recording_reader import Observation, RecordingReader
from recorder.index_manager import IndexManager
from tests.test_recording_reader import table


class DistanceIndexTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.clock = [dict(frame=f, timestamp=f / 20) for f in (71, 72)]
        actors = []
        for i, name in enumerate(('ego', 'peer')):
            sensor = dict(name='distance', type=RT_DISTANCE, spawn_point={})
            actors.append(dict(type='vehicle.tesla.model3', name=name, spawn_point=i, sensors=[sensor]))
            folder = self.root / name / 'distance'
            folder.mkdir(parents=True)
            meta = dict(sensor_type=RT_DISTANCE, sensor_id='distance', parent_actor=name)
            (folder / 'sensor_metadata.json').write_text(json.dumps(meta))
            table(folder.parent / 'vehicle_status.csv', self.clock)
            table(folder / 'poses.csv', [dict(r, x=i, y=0, z=1, roll=0, pitch=0, yaw=0) for r in self.clock])
        config = dict(actors=actors, recording=dict(map='Town10HD_Opt', frame_total=2, frame_step=1,
                                                   index_segment_frames=1),
                      world_settings=dict(synchronous_mode=True, fixed_delta_seconds=.05,
                                          substepping=True, max_substep_delta_time=.01, max_substeps=10))
        source = json.dumps(config).encode()
        (self.root / 'capture.yaml').write_bytes(source)
        self.index = IndexManager(str(self.root), config)
        self.index.publish_run(status='running', client_version='1.0', server_version='1.0',
                               requested_world_steps=2, config_sha256=hashlib.sha256(source).hexdigest())

    def record(self, *, legacy=False):
        expected = {}
        for clock in self.clock:
            frame = clock['frame']
            actors = {}
            for actor in ('ego', 'peer'):
                # The index treats the encoded file as opaque.
                saved = dict(file=f'{frame:010d}.npy' if legacy else f'{frame:010d}.bin')
                (self.root / actor / 'distance' / saved['file']).touch()
                if not legacy:
                    saved['raw_sha256'] = hashlib.sha256(f'{actor}/{frame}'.encode()).hexdigest()
                    expected[actor, frame] = saved['raw_sha256']
                actors[actor] = dict(type='vehicle', sensors=dict(distance=saved))
            self.index.collect_frame_info(frame, clock['timestamp'], actors)
        self.index.finalize()
        self.index.publish_run(status='complete')
        return RecordingReader(self.root), expected

    def test_same_sensor_name_per_actor_across_checkpoints(self):
        run, expected = self.record()
        self.assertEqual(run.manifest['index_checkpoint']['segments'], 2)
        for group in run.frame_groups(world=False):
            for actor, rig in group.actors.items():
                digest = expected[actor, group.frame]
                self.assertEqual(rig.sensor_index['distance_raw_sha256'], digest)
                self.assertEqual(rig.observations['distance'].raw_sha256, digest)
        sample = run.read(72, 'peer', 'distance', world=False)
        self.assertEqual(sample.observations['distance'].raw_sha256, expected['peer', 72])
        path = self.root / 'peer/sensor_index.csv'
        path.write_bytes(path.read_bytes().replace(expected['peer', 72].encode(), b'0' * 64))
        with self.assertRaisesRegex(ValueError, 'checkpoint hash mismatch'):
            RecordingReader(self.root)

    def test_legacy_index_and_observation_without_digest(self):
        run, _ = self.record(legacy=True)
        for group in run.frame_groups(world=False):
            for rig in group.actors.values():
                self.assertNotIn('distance_raw_sha256', rig.sensor_index)
                obs = rig.observations['distance']
                self.assertIsNone(obs.raw_sha256)
                self.assertEqual(obs, Observation(obs.path, obs.pose, None, None))
