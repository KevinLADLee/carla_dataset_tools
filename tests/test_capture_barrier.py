"""S1 capture checks at the worker-to-index boundary, without a running server."""
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import carla

from core.csv_utils import safe_append_to_csv
from recorder.actor_factory import Node, NodeType
from recorder.actor_tree import ActorTree
from recorder.sensor import Sensor
from recorder.vehicle import Vehicle


class CaptureBarrierTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.tree = ActorTree(Mock(), base_save_dir=temp.name)
        self.addCleanup(self.tree.destroy)

    def sensor(self, name):
        actor = Mock(type_id='sensor.camera.rgb', attributes={})
        sensor = Sensor(1, 'front', str(self.root / name), SimpleNamespace(name=name, uid=1), actor)
        self.tree.node_list.append(Node(sensor, NodeType.SENSOR))
        return sensor, actor.listen.call_args.args[0]

    def test_queue_depth_counts_only_selected_frames_and_survives_dequeue(self):
        left, emit_left = self.sensor('ego')
        right, emit_right = self.sensor('other')
        self.tree.begin_sensor_warmup(.05, 3)
        emit_left(SimpleNamespace(frame=3))
        self.tree.world.get_snapshot.return_value.frame = 4
        self.tree.begin_sampling(2)
        emit_left(SimpleNamespace(frame=4))
        emit_left(SimpleNamespace(frame=6))
        self.assertEqual(self.tree.sensor_queue_peaks(), {'ego/front': 0, 'other/front': 0})
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(emit_left, [SimpleNamespace(frame=5)] * left.queue.maxsize))
            consumer = pool.submit(right.next_measurement, 1)
            emit_right(SimpleNamespace(frame=5))
            self.assertEqual(consumer.result().frame, 5)
        for _ in range(left.queue.maxsize):
            left.next_measurement(0)
        self.assertEqual(self.tree.sensor_queue_peaks(), {'ego/front': 8, 'other/front': 1})

    def test_worker_barrier_rejects_missing_and_misaligned_results(self):
        for kind, result in (
            (NodeType.WORLD, None),
            (NodeType.WORLD, {'type': 'world', 'name': 'test', 'file': '0000000004.pkl'}),
            (NodeType.VEHICLE, {'type': 'vehicle', 'name': 'test', 'vehicle_state': {'frame': 5, 'timestamp': 1}}),
            (NodeType.SENSOR, {'type': 'sensor', 'name': 'test', 'file': '0000000005.png'}),
            (NodeType.SENSOR, {'type': 'sensor', 'name': 'test', 'success': False, 'error': 'no space'}),
        ):
            with self.subTest(kind=kind, result=result), self.assertLogs('recorder.actor_tree', 'ERROR'):
                actor = SimpleNamespace(name='test', parent=None, save_to_disk=Mock(return_value=result))
                self.tree.node_list = [Node(actor, kind)]
                with self.assertRaisesRegex(RuntimeError, 'frame 5: test'):
                    self.tree.tick_data_saving(5, .25)

    def test_sensor_error_reaches_recorder_with_actor_name_and_frame(self):
        sensor, emit = self.sensor('ego')
        sensor.save_to_disk_impl = Mock(return_value={'success': False, 'error': 'disk full'})
        emit(SimpleNamespace(frame=5, timestamp=.25, transform=carla.Transform()))
        with self.assertLogs('recorder.actor_tree', 'ERROR'), self.assertRaisesRegex(
                RuntimeError, 'frame 5: ego/front: .*disk full'):
            self.tree.tick_data_saving(5, .25)
        self.assertTrue(sensor.is_first_frame())
        self.assertFalse((Path(sensor.save_dir) / 'poses.csv').exists())

    def test_vehicle_first_write_failure_and_disappearing_status(self):
        actor = Mock(type_id='vehicle.test')
        actor.get_transform.return_value = carla.Transform()
        actor.get_velocity.return_value = actor.get_acceleration.return_value = carla.Vector3D()
        actor.get_control.return_value = carla.VehicleControl()
        vehicle = Vehicle(1, 'ego', str(self.root), actor)
        vehicle.save_vehicle_info = Mock()
        self.tree.node_list.append(Node(vehicle, NodeType.VEHICLE))
        with patch('recorder.vehicle.safe_append_to_csv', return_value={'success': False, 'error': 'disk full'}):
            with self.assertLogs(level='ERROR'), self.assertRaisesRegex(RuntimeError, 'disk full'):
                self.tree.tick_data_saving(5, .25)
        self.assertTrue(vehicle.first_tick)
        self.tree.tick_data_saving(5, .25)
        self.tree.tick_data_saving(6, .30)
        table = self.root / 'ego/vehicle_status.csv'
        self.assertEqual(len(table.read_text().splitlines()), 3)
        table.unlink()
        with self.assertLogs(level='ERROR'), self.assertRaisesRegex(RuntimeError, 'frame 7: ego.*vehicle_status.csv'):
            self.tree.tick_data_saving(7, .35)
        self.assertFalse(table.exists())

    def test_pose_csv_writes_do_not_clobber_siblings_or_append_after_truncation(self):
        sibling = self.root / '.write_test'
        sibling.write_text('owned by someone else')
        table = self.root / 'poses.csv'
        self.assertTrue(safe_append_to_csv(table, ['frame'], {'frame': 5}, True)['success'])
        self.assertEqual(sibling.read_text(), 'owned by someone else')
        table.write_text('')
        with self.assertLogs(level='ERROR'):
            result = safe_append_to_csv(table, ['frame'], {'frame': 6}, False)
        self.assertFalse(result['success'])
        self.assertEqual(table.read_text(), '')
