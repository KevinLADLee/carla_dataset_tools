"""Verify sampled identities against two world snapshots and a real streamed sensor fixture."""
import hashlib
import json
import pickle
import unittest

from config.config_manager import walker_name
from core.geometry import Location, Rotation, Transform
from core.types import ObjectLabel
from core.verification import verify_recording
from core.verification.population import population_ids
from tests import test_verify_recording
from tests.test_recording_reader import table


class PopulationVerifyTests(unittest.TestCase):
    def setUp(self):
        fixture = test_verify_recording.VerifyRecordingTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.root, self.meta = fixture.root, fixture.meta
        self.cfg = json.loads(fixture.archive.read_bytes())
        # The replacement world index below intentionally bypasses checkpoint hashing.
        del self.meta['index_checkpoint']
        origin = dict(x=0, y=0, z=0)
        self.cfg['actors'][0]['spawn_point'] = origin
        self.cfg['other_vehicles'] = dict(count=1, spawn_points=[5], radius_m=10, seed=0)
        self.meta.update(traffic_seed=0, background_vehicles=dict(requested=2, spawned=2))
        fixed = dict(actor_id=8, spawn_index=5, random=False, blueprint='vehicle.tesla.model3',
                     start=dict(x=-40, y=0, z=0))
        self.car = dict(fixed, actor_id=9, spawn_index=15, random=True, start=dict(x=6, y=8, z=2))
        self.meta['background_traffic'] = dict(seed=0, radius_m=10, origin=origin, attempts=3, actors=[fixed, self.car])
        self.cfg['recording']['seed'] = 17
        self.cfg['pedestrians'] = dict(count=1, radius_m=5)
        self.walker = dict(actor_id=10, controller_id=11, blueprint='walker.pedestrian.0050', speed_mps=1.4,
                           start=dict(x=3, y=4, z=1), goal=dict(x=12, y=10, z=1))
        self.tracks = self.root / 'pedestrian_tracks.csv'
        self.meta['pedestrians'] = dict(
            requested=1, spawned=1, attempts=1, seed=17, radius_m=5, trajectory_file=self.tracks.name,
            origin=origin, actors={walker_name(0): self.walker})
        self.world = self.root / 'others.world_0'
        self.frames = [dict(frame=10, timestamp=1.), dict(frame=12, timestamp=1.1)]
        self.people = [dict(row, name=walker_name(0), actor_id=10, x=3 + i / 10, y=4, z=1, roll=0, pitch=0, yaw=0)
                       for i, row in enumerate(self.frames)]
        table(self.tracks, self.people)
        self.write_world()

    def write_world(self, last_id=9):
        world = []
        for i, row in enumerate(self.frames):
            filename = f"{row['frame']:010}.pkl"
            labels = [ObjectLabel(**row, label_type=kind, carla_id=actor_id, bounding_box=None,
                                  transform=Transform(Location(*xyz), Rotation()))
                      for kind, actor_id, xyz in [('vehicle', 7, (0, 0, 0)), ('vehicle', 8, (-40, 0, 0)),
                                                  ('vehicle', last_id if i else 9, (6 + i, 8, 2)),
                                                  ('vehicle', 2**40, (20, 0, 0)),
                                                  ('pedestrian', 10, (3 + i / 10, 4, 1))]]
            (self.world / filename).write_bytes(pickle.dumps(labels))
            world.append(dict(row, pkl_file=filename, object_count=len(labels)))
        table(self.world / 'objects_index.csv', world)

    def verify(self, passed=False):
        source = json.dumps(self.cfg).encode()
        (self.root / 'capture.yaml').write_bytes(source)
        self.meta['config_sha256'] = hashlib.sha256(source).hexdigest()
        (self.root / 'dataset_info.json').write_text(json.dumps(self.meta))
        result = verify_recording(self.root)
        self.assertEqual(result['passed'], passed, result)
        return result

    def test_mixed_traffic_allows_fixed_points_outside_the_sampling_radius(self):
        report = self.verify(passed=True)
        self.assertEqual(report['seed'], 0)
        self.assertEqual(report['background_vehicle_ids'], [8, 9])
        self.assertEqual(report['pedestrian_ids'], {walker_name(0): 10})
        self.assertEqual(report['pedestrians'], dict(requested=1, spawned=1, seed=17))
        self.assertEqual(report['verified_frame_groups'], 2)
        del self.meta['traffic_seed']
        self.assertIn('traffic seed', self.verify()['error'])

    def test_explicit_crossing_can_coexist_with_random_walkers(self):
        crossing = dict(name='cross', start=dict(x=-20, y=4, z=1), goal=dict(x=-20, y=-2, z=1),
                        speed_mps=1.3, blueprint='walker.pedestrian.0050')
        self.cfg['pedestrians']['crossings'] = [crossing]
        meta = self.meta['pedestrians']
        meta.update(requested=2, spawned=2)
        meta['actors']['cross'] = dict(crossing, actor_id=12, controller_id=13)
        self.assertEqual(population_ids(self.cfg, self.meta, {})[1], {walker_name(0): 10, 'cross': 12})
        meta['actors']['cross']['goal'] = crossing['start']
        with self.assertRaisesRegex(ValueError, 'crossing differs'):
            population_ids(self.cfg, self.meta, {})

    def test_invalid_spawn_roster_or_settings(self):
        for target, changes in [
            (self.car, dict(actor_id=7, spawn_index=5, blueprint='walker.pedestrian.0050', random=False,
                            start=dict(x=10.1, y=0, z=0))),
            (self.meta['background_traffic'], dict(attempts=1, radius_m=11, seed=True, origin=dict(x=1, y=0, z=0))),
            (self.meta['pedestrians'], dict(attempts=0, spawned=0, seed=0, requested=2, radius_m=False)),
            (self.walker, dict(controller_id=10, actor_id=9, blueprint='vehicle.tesla.model3', speed_mps=0,
                               start=dict(x=5, y=1, z=1), goal=self.walker['start'])),
        ]:
            for key, value in changes.items():
                with self.subTest(key=key, value=value):
                    old = target[key]
                    target[key] = value
                    self.assertEqual(self.verify()['verified_frame_groups'], 0)
                    target[key] = old
        del self.meta['background_traffic']
        self.assertIn('Missing background_traffic', self.verify()['error'])

    def test_world_actor_loss_or_duplicate_is_not_hidden_by_static_vehicles(self):
        for replacement in (8, 99):
            self.write_world(last_id=replacement)
            result = self.verify()
            self.assertEqual(result['last_verified_frame'], 10)
            self.assertIn('frame 12', result['error'])
        self.car['actor_id'] = 2**40
        self.assertIn('Invalid traffic actor', self.verify()['error'])

    def test_random_track_must_match_world_time_identity_and_pose(self):
        for change in ({'actor_id': 11}, {'timestamp': 1.15}, {'x': 3.5}, {'name': 'unexpected'}):
            table(self.tracks, [self.people[0], self.people[1] | change])
            result = self.verify()
            self.assertIn('frame 12', result['error'])
            self.assertEqual(result['verified_frame_groups'], 1)

    def test_zero_walkers_needs_no_manifest_or_trajectory(self):
        self.cfg['pedestrians']['count'] = 0
        self.assertIn('Unexpected pedestrians', self.verify()['error'])
        del self.meta['pedestrians']
        self.assertIn('Unlisted pedestrian tracks', self.verify()['error'])
        self.tracks.unlink()
        self.assertEqual(self.verify(passed=True)['pedestrian_ids'], {})

    def test_old_counts_only_archive_cannot_use_static_vehicles_to_cover_missing_actors(self):
        del self.cfg['pedestrians'], self.meta['pedestrians'], self.meta['background_traffic']
        self.tracks.unlink()
        self.cfg['other_vehicles'] = dict(count=2)
        self.meta['traffic_seed'] = 17
        self.assertNotIn('background_vehicle_ids', self.verify(passed=True))
        self.cfg['other_vehicles']['count'] = 3
        self.meta['background_vehicles'] = dict(requested=3, spawned=3)
        self.assertIn('fewer than 4 vehicles', self.verify()['error'])
