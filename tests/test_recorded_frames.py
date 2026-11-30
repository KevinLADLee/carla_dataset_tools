import copy
import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import carla

from recorder.actor_factory import ActorFactory, Node
from recorder.actor_tree import ActorTree
from recorder.index_manager import IndexManager
from recorder.sensor import Sensor


class RecordedFrameTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name

    def sensor(self):
        actor = Mock(type_id='sensor.camera.rgb')
        actor.get_transform.return_value = carla.Transform()
        sensor = Sensor(1, 'front', self.directory, SimpleNamespace(uid=0), actor)
        sensor.save_to_disk_impl = Mock(return_value={'success': True, 'file': '0000000010.png'})
        return sensor

    def tree(self):
        tree = ActorTree(Mock(), base_save_dir=self.directory)
        self.addCleanup(tree.destroy)
        return tree

    def test_queue_discards_stale_frames_and_rejects_future_frames(self):
        sensor = self.sensor()
        for frame in [8, 10, 12]:
            sensor.queue.put(SimpleNamespace(frame=frame, timestamp=frame * 0.05,
                                            transform=carla.Transform(carla.Location(x=12))))
        sensor.save_to_disk(10, 0.5)
        self.assertEqual(sensor.save_to_disk_impl.call_args.args[1].frame, 10)
        with self.assertRaisesRegex(RuntimeError, 'expected frame 11, received 12'):
            sensor.save_to_disk(11, 0.55)
        sensor.save_to_disk_impl.assert_called_once()
        with (Path(sensor.save_dir) / 'poses.csv').open() as stream:
            row, = csv.DictReader(stream)
            self.assertEqual((row['frame'], float(row['x'])), ('10', 12.0))

    def test_mismatched_measurement_timestamp_rejected_before_write(self):
        sensor = self.sensor()
        sensor.queue.put(SimpleNamespace(frame=10, timestamp=0.4, transform=carla.Transform()))
        with self.assertRaisesRegex(RuntimeError, 'frame 10: measurement timestamp'):
            sensor.save_to_disk(10, 0.5)
        sensor.save_to_disk_impl.assert_not_called()

    def test_pose_write_failure_propagates(self):
        sensor = self.sensor()
        sensor.queue.put(SimpleNamespace(frame=10, timestamp=0.5, transform=carla.Transform()))
        with patch('recorder.sensor.safe_append_to_csv', return_value={'success': False, 'error': 'disk full'}):
            with self.assertRaisesRegex(OSError, 'front frame 10: disk full'):
                sensor.save_to_disk(10, 0.5)
        self.assertTrue(sensor.is_first_frame())

    def test_vehicle_spawn_command_preserves_configuration_for_index_and_replay(self):
        info = {'type': 'vehicle.tesla.model3', 'name': 'ego', 'spawn_point': {'x': 4, 'yaw': 20}}
        original = copy.deepcopy(info)
        command = ActorFactory(Mock(), self.directory).create_vehicle_spawn_command(info)
        self.assertEqual(command['vehicle_name'], 'ego')
        self.assertEqual(info, original)

    def test_same_sensor_name_on_two_vehicles_is_indexed_under_its_parent(self):
        tree = self.tree()
        for name in ['ego', 'second']:
            sensor = Mock()
            sensor.name = 'front'
            sensor.parent.name = name
            node = Mock()
            node.get_actor.return_value = sensor
            node.tick_data_saving.return_value = {'name': 'front', 'type': 'sensor', 'file': name + '.png'}
            tree.node_list.append(node)
        result = tree.tick_data_saving(10, 0.5)
        for name in ['ego', 'second']:
            self.assertEqual(result[name]['sensors']['front']['file'], name + '.png')

    def test_requested_sensor_spawn_failure_names_the_parent_and_sensor(self):
        tree = self.tree()
        parent = Node(SimpleNamespace(name='ego'))
        result = {
            'all_responses': [SimpleNamespace(error='spawn failed')],
            'sensor_info_list': [(0, 0, {'sensor_name': 'front'}, parent)],
        }
        with self.assertRaisesRegex(RuntimeError, 'ego/front: spawn failed'):
            tree.build_sensor_nodes(result, {0: parent})

    @patch('carla.command.SetAutopilot')
    def test_autopilot_failure_only_aborts_for_a_configured_vehicle(self, _command):
        tree = self.tree()
        node = Node(SimpleNamespace(carla_actor=SimpleNamespace(id=12)))
        client = Mock()
        client.apply_batch_sync.return_value = [SimpleNamespace(error='unavailable')]
        tree.spawn_commands = [{'type': 'other_vehicle', 'use_autopilot': True}]
        self.assertEqual(tree.enable_autopilot_batch(client, 8000, {0: node}), 0)
        tree.spawn_commands = [{'type': 'vehicle', 'vehicle_name': 'ego', 'use_autopilot': True}]
        with self.assertRaisesRegex(RuntimeError, 'ego .*unavailable'):
            tree.enable_autopilot_batch(client, 8000, {0: node})

    def test_index_collection_failure_keeps_all_indices_at_last_complete_frame(self):
        index = IndexManager(self.directory, {})
        saved = {'ego': {'type': 'vehicle'}, 'world': {'type': 'world'}}
        index.collect_frame_info(10, 0.5, saved)
        saved['second'] = {'type': 'vehicle', 'sensors': None}
        with self.assertRaises(AttributeError):
            index.collect_frame_info(11, 0.55, saved)
        self.assertEqual([row['frame'] for row in index.master_index_data], [10])
        self.assertEqual([row['frame'] for row in index.world_index_data], [10])
        self.assertEqual([row['frame'] for row in index.actor_index_data['ego']], [10])
        self.assertNotIn('second', index.actor_index_data)
