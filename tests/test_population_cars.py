"""Exercise the CARLA background spawn plan, collision retries and Traffic Manager handoff."""
import random
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import carla

from recorder.actor_factory import ActorFactory
from recorder.actor_tree import ActorTree


def response(actor_id=None, error=''):
    return SimpleNamespace(actor_id=actor_id, error=error)


class BackgroundCarsTests(unittest.TestCase):
    def setUp(self):
        self.world = Mock()
        self.points = [carla.Transform(carla.Location(*p)) for p in (
            (10, -20, 0), (13, -24, 9), (11, -22, .5), (10, -23, .5), (16, -20, 0), (90, -20, 0))]
        self.world.get_map.return_value.get_spawn_points.return_value = self.points
        self.blueprints = [Mock(id='vehicle.van'), Mock(id='vehicle.sedan')]
        self.world.get_blueprint_library.return_value.filter.return_value = self.blueprints
        self.client = Mock()
        self.enterContext(patch('carla.command.SpawnActor', side_effect=lambda *args: args))
        self.autopilot = self.enterContext(patch('carla.command.SetAutopilot'))
        self.ego = dict(type='vehicle.tesla.model3', name='ego', spawn_point=0, sensors=[])
        self.world.get_actor.side_effect = lambda i: Mock(id=i, type_id='vehicle.sedan')

    def tree(self, **traffic):
        config = dict(actors=[self.ego], recording=dict(seed=17), other_vehicles=traffic)
        tree = ActorTree(self.world, config, '.')
        self.addCleanup(tree.destroy)
        return tree

    def test_radius_is_horizontal_and_does_not_move_fixed_cars(self):
        tree = self.tree(count=3, spawn_points=[5], radius_m=5, seed=0)
        self.client.apply_batch_sync.return_value = [response(i) for i in range(10, 15)]
        tree.init(self.client, 4123)
        roster = tree.background_roster()
        self.assertEqual(roster['origin'], dict(x=10, y=20, z=0))
        self.assertEqual((roster['seed'], roster['radius_m'], roster['attempts']), (0, 5, 4))
        fixed, *sampled = roster['actors']
        self.assertFalse(fixed['random'])
        self.assertEqual((fixed['spawn_index'], fixed['actor_id']), (5, 11))
        self.assertEqual({a['spawn_index'] for a in sampled}, {1, 2, 3})
        self.assertTrue(all(a['random'] and a['blueprint'] == 'vehicle.sedan' for a in sampled))
        edge = next(a for a in sampled if a['spawn_index'] == 1)
        self.assertEqual(edge['start'], dict(x=13, y=24, z=9))
        self.assertTrue(all(cmd['use_autopilot'] for cmd in tree.spawn_commands[1:]))

    def test_seed_and_full_map_preserve_fixed_then_random_draw_order(self):
        factory = ActorFactory(self.world)
        traffic = dict(count=2, spawn_points=[2])
        commands = factory.create_other_vehicle_spawn_commands(traffic, [self.points[0]], seed=17)
        rng = random.Random(17)
        fixed = rng.choice(self.blueprints)
        locations = [1, 3, 4, 5]
        rng.shuffle(locations)
        expected = [(2, fixed)] + [(i, rng.choice(self.blueprints)) for i in locations[:2]]
        self.assertEqual([(c['spawn_index'], c['blueprint']) for c in commands], expected)
        plan = factory.prepare_spawn_commands(dict(actors=[self.ego], recording=dict(seed=17), other_vehicles=traffic))
        self.assertEqual([(c['spawn_index'], c['blueprint']) for c in plan.commands[1:]], expected)
        self.assertEqual([i for i, _ in plan.background_reserve], locations[2:])

    def test_another_plan_cannot_overwrite_a_pending_retry_or_its_origin(self):
        tree = self.tree(count=1, radius_m=5)
        tree.prepare_spawn_commands()
        original = tree.spawn_plan.commands[1]['spawn_index']
        fallback, transform = tree.spawn_plan.background_reserve[0]
        anchor = tree.spawn_origin
        anchor.x = 90
        self.assertEqual(tree.spawn_origin, self.points[0].location)
        with self.assertRaises(AttributeError):
            tree.spawn_origin = anchor
        other = tree.actor_factory.prepare_spawn_commands(
            dict(actors=[dict(self.ego, spawn_point=5)], other_vehicles=dict(count=1, spawn_points=[1, 2, 3])))
        self.assertEqual(other.origin, self.points[5].location)
        (other_fallback, _), = other.background_reserve
        self.assertIn(other_fallback, (0, 4))
        self.assertNotEqual(fallback, other_fallback)
        self.client.apply_batch_sync.return_value = [response(10), response(error='occupied')]
        self.world.try_spawn_actor.return_value = Mock(id=11, type_id='vehicle.sedan')
        tree.build_actor_nodes(tree.spawn_actors_batch(self.client, 4123))
        self.world.try_spawn_actor.assert_called_once_with(tree.spawn_commands[1]['blueprint'], transform)
        self.assertEqual(tree.spawn_plan.commands[1]['spawn_index'], original)
        self.assertEqual(tree.background_roster()['actors'][0]['spawn_index'], fallback)
        self.assertEqual(tree.background_roster()['origin'], dict(x=10, y=20, z=0))

    def test_failed_parent_or_sensor_preserves_successful_background_roster(self):
        self.ego['sensors'] = [dict(name='front', type='sensor.camera.rgb', spawn_point={})]
        for batch, error in [
                ([[response(error='collision'), response(11)]], 'configured vehicle'),
                ([[response(10), response(11)], [response(error='camera')]], 'sensor')]:
            with self.subTest(error=error):
                tree = self.tree(count=1)
                self.client.apply_batch_sync.side_effect = batch
                with self.assertRaisesRegex(RuntimeError, error):
                    tree.init(self.client, 4123)
                self.assertEqual(tree.background_roster()['actors'][0]['actor_id'], 11)

    def test_preflight_failure_leaves_zero_attempts_and_no_invented_anchor(self):
        tree = self.tree(count=1, spawn_points=[10], radius_m=5)
        with self.assertRaisesRegex(ValueError, 'index 10'):
            tree.init(self.client, 4123)
        self.assertIsNone(tree.spawn_origin)
        self.assertEqual(tree.background_roster(), dict(seed=17, radius_m=5, origin=None, attempts=0, actors=[]))

    def test_zero_or_no_eligible_points_never_expands_radius(self):
        for count in (0, 2):
            with self.subTest(count=count):
                tree = self.tree(count=count, radius_m=1)
                self.client.apply_batch_sync.return_value = [response(10)]
                tree.init(self.client, 4123)
                roster = tree.background_roster()
                self.assertEqual((roster['attempts'], roster['actors']), (0, []))
                self.assertEqual(roster['seed'], 17)
                self.assertEqual(len(tree.spawn_commands), 1)
                self.world.try_spawn_actor.assert_not_called()

    def test_full_map_without_a_capture_actor_has_no_synthetic_origin(self):
        tree = ActorTree(self.world, dict(actors=[], other_vehicles=dict(count=1)), '.')
        self.addCleanup(tree.destroy)
        self.client.apply_batch_sync.return_value = [response(10)]
        tree.init(self.client, 4123)
        self.assertIsNone(tree.background_roster()['origin'])

    def test_first_rig_can_be_virtual_and_fixed_background_points_cannot_move(self):
        tree = self.tree(count=1, spawn_points=[5], radius_m=5)
        tree.config['actors'] = [dict(type='infrastructure', name='rsu', spawn_point=dict(x=10, y=20)),
                                 dict(self.ego, spawn_point=4)]
        self.client.apply_batch_sync.return_value = [response(10), response(error='occupied'), response(12)]
        tree.init(self.client, 4123)
        self.world.try_spawn_actor.assert_not_called()
        roster = tree.background_roster()
        self.assertEqual(roster['origin'], dict(x=10, y=20, z=0))
        self.assertEqual(roster['attempts'], 2)
        actor, = roster['actors']
        self.assertIn(actor['spawn_index'], (0, 1, 2, 3))
        self.assertTrue(actor['random'])

    def test_random_collision_retries_only_unused_points_then_hands_off_to_tm(self):
        tree = self.tree(count=1, radius_m=5)
        car = Mock(id=21, type_id='vehicle.sedan')
        self.client.apply_batch_sync.return_value = [response(10), response(error='collision')]
        self.world.try_spawn_actor.side_effect = [None, car]
        tree.init(self.client, 4123)
        self.client.apply_batch_sync.assert_called_once()
        self.world.tick.assert_not_called()
        original = self.client.apply_batch_sync.call_args.args[0][1][1]
        retries = [c.args[1] for c in self.world.try_spawn_actor.call_args_list]
        self.assertEqual({self.points.index(t) for t in [original, *retries]}, {1, 2, 3})
        roster = tree.background_roster()
        self.assertEqual(roster['attempts'], 3)
        actor, = roster['actors']
        self.assertEqual((actor['actor_id'], actor['spawn_index']), (21, self.points.index(retries[-1])))
        self.client.apply_batch_sync.return_value = [response(10), response(21)]
        self.assertEqual(tree.enable_autopilot_batch(self.client, 4123, {}), 0)
        self.assertEqual(tree.enable_autopilot_batch(self.client, 4123), 2)
        self.autopilot.assert_any_call(car, True, 4123)
        self.doCleanups()
        car.destroy.assert_called_once()

    def test_exhausted_pool_cannot_retry_fixed_spawns_or_leave_the_radius(self):
        tree = self.tree(count=2, spawn_points=[5], radius_m=5)
        self.client.apply_batch_sync.return_value = [response(10)] + [response(error='occupied')] * 3
        self.world.try_spawn_actor.return_value = None
        tree.init(self.client, 4123)
        self.world.try_spawn_actor.assert_called_once()
        self.assertEqual(tree.vehicle_counts()['background'], 0)
        self.assertEqual(tree.background_roster()['attempts'], 4)
        self.assertEqual(tree.background_roster()['actors'], [])

    def test_tm_rejection_of_a_requested_background_vehicle_is_fatal(self):
        tree = self.tree(count=1)
        self.client.apply_batch_sync.return_value = [response(10), response(11)]
        tree.init(self.client, 4123)
        self.client.apply_batch_sync.return_value = [response(10), response(error='unavailable')]
        with self.assertRaisesRegex(RuntimeError, 'other_vehicle.*11.*unavailable'):
            tree.enable_autopilot_batch(self.client, 4123, tree.vehicle_nodes_map)
        self.client.apply_batch_sync.return_value = [response(10)]
        with self.assertRaisesRegex(RuntimeError, '2 autopilot responses'):
            tree.enable_autopilot_batch(self.client, 4123, tree.vehicle_nodes_map)
