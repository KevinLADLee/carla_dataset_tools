"""Frame barriers exercise the callback installed on the CARLA sensor."""
import gc
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import weakref

from recorder.actor_factory import Node, NodeType
from recorder.actor_tree import ActorTree
from recorder.sensor import Sensor


def stream(tick, kind='sensor.camera.rgb'):
    actor = Mock(type_id=kind, attributes={'sensor_tick': str(tick)})
    sensor = Sensor(1, 'probe', '.', None, actor)
    callback = actor.listen.call_args.args[0]
    return sensor, lambda frame: callback(SimpleNamespace(frame=frame))


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.tree = ActorTree.__new__(ActorTree)
        self.tree.world = Mock()
        self.tree.world.get_snapshot.return_value.frame = 106
        self.tree.node_list = []

    def attach(self, *args):
        sensor, emit = stream(*args)
        self.tree.node_list.append(Node(sensor, NodeType.SENSOR))
        return sensor, emit

    def test_first_common_tick_from_observed_phases_and_skip_late_images(self):
        sensors = [self.attach(tick) for tick in (.1, .15, .2)]
        self.assertEqual(self.tree.begin_sensor_warmup(.05, 3), 5)
        for (sensor, emit), first in zip(sensors, (103, 104, 105)):
            emit(first)
            self.assertTrue(sensor.queue.empty())
        # 113 is the first tick >=107 congruent to 1 modulo 2, 3 and 4.
        self.assertEqual(self.tree.begin_sampling(12), 6)
        self.assertEqual(self.tree.world.tick.call_count, 6)
        for sensor, emit in sensors:
            for frame in range(101, 126):
                emit(frame)
            self.assertEqual([sensor.next_measurement(0).frame for _ in range(2)], [113, 125])
            self.assertTrue(sensor.queue.empty())

    def test_incompatible_phases_stop_before_first_recorded_tick(self):
        _, a = self.attach(.1)
        _, b = self.attach(.2)
        self.tree.begin_sensor_warmup(.05, 6)
        a(103)
        b(104)
        with self.assertRaisesRegex(RuntimeError, 'No common'):
            self.tree.begin_sampling(4)
        self.tree.world.tick.assert_not_called()

    def test_native_period_must_divide_saved_interval(self):
        self.attach(.15)
        self.tree.begin_sensor_warmup(.05, 3)
        with self.assertRaisesRegex(RuntimeError, 'period 3'):
            self.tree.begin_sampling(4)

    def test_event_sensor_needs_no_pre_roll_packet_and_overflow_is_fatal(self):
        sensor, emit = self.attach(.2, 'sensor.other.v2x_custom')
        self.assertEqual(self.tree.begin_sensor_warmup(.05, 0), 0)
        self.assertEqual(self.tree.begin_sampling(1), 0)
        self.assertGreater(sensor.queue.maxsize, 0)
        for _ in range(sensor.queue.maxsize + 1):
            emit(107)
        with self.assertRaisesRegex(RuntimeError, 'overflow at frame 107'):
            sensor.next_measurement(0)

    def test_native_listener_does_not_retain_sensor(self):
        sensor, emit = stream(0)
        ref = weakref.ref(sensor)
        del sensor
        gc.collect()
        self.assertIsNone(ref())
        emit(99)
