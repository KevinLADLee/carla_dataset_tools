"""Exercise the official walker lifecycle without advancing a live simulation."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import carla

from config.traffic import pedestrian_population, walker_name
from recorder.pedestrians import location
from recorder.traffic_flow import TrafficFlow
from recorder.walker_sampling import WalkerSampler


class WalkerPopulationTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.path = Path(self.stack.enter_context(TemporaryDirectory()))
        self.origin = carla.Location(40, -25, 0)
        self.world = Mock()
        road_map = self.world.get_map.return_value
        road_map.get_crosswalks.return_value = []
        self.sites = [SimpleNamespace(id=i, is_junction=False, lane_width=2.,
                                      transform=carla.Transform(carla.Location(40 + 4*i, -25, 0)))
                      for i in range(12)]
        road_map.generate_waypoints.return_value = self.sites
        road_map.get_waypoint.side_effect = lambda point, **kwargs: self.sites[round((point.x-40)/4)]
        self.world.ground_projection.side_effect = lambda point, distance: SimpleNamespace(
            location=carla.Location(point.x, point.y, .1), label=carla.CityObjectLabel.Sidewalks)
        self.blueprints = [Mock(id='walker.pedestrian.0050'), Mock(id='walker.pedestrian.0051')]
        for bp in self.blueprints:
            bp.get_attribute.return_value.recommended_values = ['0', '1.5', '3']
        lib = self.world.get_blueprint_library.return_value
        lib.filter.return_value = self.blueprints
        lib.find.side_effect = lambda name: Mock(id=name)
        self.world.try_spawn_actor.side_effect = self.spawn
        self.world.spawn_actor.side_effect = self.spawn
        self.actors = []
        self.publish = Mock()

    def spawn(self, bp, transform, attach_to=None):
        self.assertEqual(bp.id == 'controller.ai.walker', attach_to is not None)
        actor = Mock(id=len(self.actors) + 1, type_id=bp.id)
        self.actors.append(actor)
        return actor

    def flow(self, **spec):
        config = dict(recording=dict(seed=17), pedestrians=spec)
        return TrafficFlow(self.world, config, self.path, self.stack, self.stack)

    def test_zero_without_crossings_is_idle(self):
        flow = self.flow(count=0)
        flow.spawn_walkers(self.publish)
        self.world.get_map.assert_not_called()
        self.world.tick.assert_not_called()
        self.publish.assert_not_called()
        self.assertEqual(list(self.path.iterdir()), [])

    def test_interleaved_samplers_keep_the_original_draw_sequence(self):
        population = pedestrian_population(dict(pedestrians=dict(count=3, radius_m=16, seed=17)))
        library = self.world.get_blueprint_library()

        def draws():
            sampler = WalkerSampler(self.world, self.world.get_map(), population)
            for start, goal, bp in sampler.candidates(library, self.origin):
                yield start.x, goal.x, bp.id

        first, replay = draws(), draws()
        for start, goal in [(56., 52.), (44., 84.), (48., 56.)]:
            expected = start, goal, 'walker.pedestrian.0051'
            self.assertEqual(next(first), expected)
            self.assertEqual(next(replay), expected)
        self.world.try_spawn_actor.assert_not_called()
        self.world.spawn_actor.assert_not_called()
        self.world.tick.assert_not_called()

    def test_seeds_and_selection_are_independent_of_backend_order(self):
        def plan(index, **spec):
            self.path = self.path / str(index)
            self.path.mkdir()
            self.actors.clear()
            flow = self.flow(count=3, radius_m=16, **spec)
            flow.spawn_walkers(self.publish, origin=self.origin)
            meta = flow.crossings.metadata
            self.assertEqual(meta['sampling'], 'sidewalk')
            self.assertEqual((meta['attempts'], meta['spawned'], meta['requested']), (3, 3, 3))
            self.assertEqual(meta['origin'], dict(x=40, y=25, z=0))
            self.assertEqual(meta['seed'], spec.get('seed', 17))
            self.world.set_pedestrians_seed.assert_called_with(meta['seed'])
            self.world.set_pedestrians_cross_factor.assert_called_with(.2)
            for i, (name, actor) in enumerate(meta['actors'].items()):
                self.assertEqual(name, walker_name(i))
                self.assertEqual(actor['start']['y'], 25)
                self.assertLessEqual(abs(actor['start']['x'] - 40), 16)
                self.assertAlmostEqual(actor['start']['z'], 1.15, places=5)
                self.assertEqual(actor['speed_mps'], 1.5)
                self.assertNotEqual(actor['start']['x'], actor['goal']['x'])
            return meta['actors']

        first = plan(0)
        self.sites.reverse()
        self.blueprints.reverse()
        self.assertEqual(first, plan(1))
        self.assertNotEqual(first, plan(2, seed=0))
        self.world.get_random_location_from_navigation.assert_not_called()

    def test_generated_and_explicit_walkers_share_one_warmup_and_handle_arrival_differently(self):
        fixed = dict(name='crossing', blueprint='walker.pedestrian.0050', speed_mps=1.6,
                     start=dict(x=4, y=5, z=1), goal=dict(x=4, y=15, z=1))
        flow = self.flow(count=1, crossings=[fixed], cross_factor=1)
        flow.spawn_walkers(self.publish, origin=self.origin)
        meta = self.publish.call_args.kwargs['pedestrians']
        self.assertEqual((meta['requested'], meta['spawned'], meta['attempts']), (2, 2, 1))
        fixed_actor, fixed_ai, roaming, roaming_ai = self.actors
        self.world.set_pedestrians_cross_factor.assert_called_once_with(1)
        positions = {a['actor_id']: location(a['goal']) for a in meta['actors'].values()}
        snapshot = Mock(frame=20)
        snapshot.find.side_effect = lambda key: Mock(get_transform=lambda: carla.Transform(positions[key]))
        flow.observe(snapshot, save=False)
        fixed_ai.set_max_speed.assert_called_with(0.)
        self.assertIn(fixed_actor.id, flow.crossings.arrived)
        self.assertNotIn(roaming.id, flow.crossings.arrived)
        self.assertEqual(roaming_ai.go_to_location.call_count, 2)
        self.assertNotEqual(positions[roaming.id], roaming_ai.go_to_location.call_args.args[0])
        self.assertEqual(location(meta['actors'][walker_name(0)]['goal']), positions[roaming.id])
        roaming_ai.set_max_speed.assert_called_once_with(1.5)
        self.world.tick.assert_called_once()
        self.stack.close()
        for controller in (fixed_ai, roaming_ai):
            controller.start.assert_called_once()
            controller.stop.assert_called_once()
        for actor in self.actors:
            actor.destroy.assert_called_once()

    def test_out_of_range_never_spawns_and_failure_counts_are_published(self):
        flow = self.flow(count=1, radius_m=1)
        with self.assertRaisesRegex(RuntimeError, 'requested 1.*spawned 0'):
            flow.spawn_walkers(self.publish, origin=carla.Location())
        self.world.try_spawn_actor.assert_not_called()
        self.world.tick.assert_not_called()
        self.assertEqual(self.publish.call_args.kwargs['pedestrians']['spawned'], 0)

    def test_unsafe_ground_is_skipped_before_spawning(self):
        self.world.ground_projection.side_effect = [
            None, SimpleNamespace(label=carla.CityObjectLabel.Roads),
            SimpleNamespace(label=carla.CityObjectLabel.Sidewalks, location=carla.Location(44, -25, .1))]
        flow = self.flow(count=1, radius_m=8)
        flow.spawn_walkers(self.publish, origin=self.origin)
        self.assertEqual(self.world.ground_projection.call_count, 3)
        self.world.try_spawn_actor.assert_called_once()
        self.assertEqual(flow.crossings.metadata['attempts'], 1)

    def test_controller_failure_releases_the_unattached_random_walker(self):
        self.world.spawn_actor.side_effect = RuntimeError('no controller')
        flow = self.flow(count=1)
        with self.assertRaisesRegex(RuntimeError, 'no controller'):
            flow.spawn_walkers(self.publish)
        self.stack.close()
        self.actors[0].destroy.assert_called_once()
        self.world.tick.assert_not_called()
        self.assertEqual(flow.crossings.metadata['spawned'], 0)

    def test_collision_retries_and_partial_population_cleanup(self):
        def collide(bp, transform):
            if self.world.try_spawn_actor.call_count == 2:
                return self.spawn(bp, transform)
            return None
        self.world.try_spawn_actor.side_effect = collide
        flow = self.flow(count=2, radius_m=8)
        with self.assertRaisesRegex(RuntimeError, 'requested 2.*spawned 1'):
            flow.spawn_walkers(self.publish, origin=self.origin)
        self.assertEqual(flow.crossings.metadata['attempts'], 3)
        self.stack.close()
        self.assertEqual(len(self.actors), 2)
        for actor in self.actors:
            actor.destroy.assert_called_once()

    def test_navigation_fallback_rejects_absent_and_distant_points(self):
        self.sites.clear()
        self.world.get_random_location_from_navigation.side_effect = [
            None, carla.Location(), self.origin, self.origin, carla.Location(15, -25, 0)]
        flow = self.flow(count=1, radius_m=5)
        flow.spawn_walkers(self.publish, origin=self.origin)
        self.assertEqual(flow.crossings.metadata['sampling'], 'navigation')
        self.world.try_spawn_actor.assert_called_once()
        self.world.ground_projection.assert_not_called()

    def test_no_navigation_exhausts_a_finite_budget(self):
        self.sites.clear()
        self.world.get_random_location_from_navigation.return_value = None
        with self.assertRaisesRegex(RuntimeError, 'requested 1.*spawned 0'):
            self.flow(count=1).spawn_walkers(self.publish)
        self.assertEqual(self.world.get_random_location_from_navigation.call_count, 128)
        self.world.try_spawn_actor.assert_not_called()
