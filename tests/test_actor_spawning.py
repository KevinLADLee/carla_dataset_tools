"""Exercise the CARLA batch protocol with real transforms and simulated responses."""

from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import carla

from recorder.actor_factory import NodeType
from recorder.actor_tree import ActorTree


def response(actor_id=None, error=''):
    return SimpleNamespace(actor_id=actor_id, error=error)


class ActorSpawningTests(unittest.TestCase):
    def setUp(self):
        self.world = Mock()
        self.world.get_map.return_value.get_spawn_points.return_value = [
            carla.Transform(carla.Location(x=i)) for i in range(3)
        ]
        self.world.get_blueprint_library.return_value.find.side_effect = lambda name: Mock(id=name)
        self.client = Mock()
        self.enterContext(patch('carla.command.SpawnActor', side_effect=lambda *args: args))
        radio = dict(type='sensor.other.v2x_custom', name='radio', spawn_point=dict(x=2))
        self.rsu = dict(type='infrastructure', name='rsu', spawn_point=dict(x=10, yaw=90), sensors=[radio])
        self.ego = dict(type='vehicle.tesla.model3', name='ego', spawn_point=1, sensors=[deepcopy(radio)])

    def tree(self, *actors):
        tree = ActorTree(self.world, dict(actors=list(actors)), '.')
        self.addCleanup(tree.destroy)
        return tree

    def test_interleaved_virtual_and_real_parents_mount_and_register_custom_radios(self):
        tree = self.tree(self.rsu, self.ego)
        original = deepcopy(tree.config)
        vehicle = Mock(type_id=self.ego['type'])
        sensors = [Mock(type_id='sensor.other.v2x_custom') for _ in range(2)]
        self.world.get_actor.side_effect = {11: vehicle, 12: sensors[0], 13: sensors[1]}.__getitem__
        self.client.apply_batch_sync.side_effect = [[response(11)], [response(12), response(13)]]
        tree.init(self.client, 8000)
        self.assertEqual(original, tree.config)
        self.world.spawn_actor.assert_not_called()
        parents, mounts = (call.args for call in self.client.apply_batch_sync.call_args_list)
        self.assertTrue(parents[1] and mounts[1])
        self.assertEqual(len(parents[0]), 1)
        mobile, fixed = mounts[0]
        self.assertIs(mobile[2], vehicle)
        self.assertAlmostEqual(mobile[1].location.x, 2)
        self.assertEqual(len(fixed), 2)
        self.assertAlmostEqual(fixed[1].location.x, 10)
        self.assertAlmostEqual(fixed[1].location.y, -2)
        self.assertEqual(tree.root.get_actor().uid, 0)
        self.assertEqual([node.get_node_type() for node in tree.node_list],
                         [NodeType.VEHICLE, NodeType.INFRASTRUCTURE, NodeType.SENSOR, NodeType.SENSOR,
                          NodeType.WORLD])
        for index, name, sensor in [(0, 'rsu', sensors[1]), (1, 'ego', sensors[0])]:
            parent = tree.vehicle_nodes_map[index].get_actor()
            self.assertEqual(parent.name, name)
            radio, = parent.v2x_custom_sensors
            self.assertIs(radio.parent, parent)
            self.assertIs(radio.carla_actor, sensor)

    def test_failed_v2x_transmission_stops_the_tick_for_vehicles_and_rsus(self):
        for actor in (self.ego, self.rsu):
            with self.subTest(actor=actor['name']):
                tree = self.tree(actor)
                vehicle = Mock(type_id=self.ego['type'])
                vehicle.get_transform.return_value = carla.Transform()
                radio = Mock(type_id='sensor.other.v2x_custom')
                radio.send.side_effect = RuntimeError('radio disconnected')
                self.world.get_actor.side_effect = {11: vehicle, 12: radio}.__getitem__
                self.client.apply_batch_sync.side_effect = [
                    [response(11)] if actor is self.ego else [], [response(12)]]
                tree.init(self.client, 8000)
                with self.assertRaisesRegex(RuntimeError, actor['name'] + '/radio.*radio disconnected'):
                    tree.tick_controller()
                radio.send.assert_called_once()

    def test_illegal_infrastructure_cam_rejected_before_spawning_any_vehicle(self):
        self.rsu['sensors'][0]['type'] = 'sensor.other.v2x'
        tree = self.tree(self.ego, self.rsu)
        with self.assertRaisesRegex(RuntimeError, 'rsu.*sensor.other.v2x'):
            tree.init(self.client, 8000)
        self.client.apply_batch_sync.assert_not_called()

    def test_surviving_sensor_joins_cleanup_even_when_earlier_mount_fails(self):
        tree = ActorTree(self.world, dict(actors=[self.ego, self.rsu]), '.')
        vehicle = Mock(type_id=self.ego['type'])
        radio = Mock(type_id='sensor.other.v2x_custom')
        self.world.get_actor.side_effect = [vehicle, radio]
        self.client.apply_batch_sync.side_effect = [[response(11)], [response(error='failed'), response(12)]]
        try:
            with self.assertRaisesRegex(RuntimeError, 'ego/radio: failed'):
                tree.init(self.client, 8000)
        finally:
            tree.destroy()
        vehicle.destroy.assert_called_once_with()
        radio.destroy.assert_called_once_with()

    def test_virtual_only_setup_keeps_initial_tick_and_skips_empty_sensor_batch(self):
        tree = self.tree(dict(self.rsu, sensors=[]))
        self.client.apply_batch_sync.return_value = []
        tree.init(self.client, 8000)
        self.client.apply_batch_sync.assert_called_once_with([], True)
        self.assertEqual(tree.vehicle_nodes_map[0].get_actor().name, 'rsu')
