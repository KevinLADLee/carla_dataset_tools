"""Exercise CARLA 1.0 route selection and agent control without a live simulator."""

import unittest
from unittest.mock import Mock, patch

import carla
import networkx as nx

from config.config_manager import ConfigManager, ConfigValidationError
from recorder.actor_factory import ActorFactory
from recorder.agents.navigation.basic_agent import BasicAgent
from recorder.agents.navigation.behavior_agent import BehaviorAgent
from recorder.agents.navigation.constant_velocity_agent import ConstantVelocityAgent
from recorder.agents.navigation.local_planner import RoadOption
from recorder.vehicle import Vehicle


class NavigationTests(unittest.TestCase):
    def setUp(self):
        self.vehicle = Mock(type_id="vehicle.tesla.model3")
        self.vehicle.get_velocity.return_value = carla.Vector3D(x=5)
        self.vehicle.get_speed_limit.return_value = 30
        self.vehicle.get_control.return_value = carla.VehicleControl()
        self.vehicle.get_location.return_value = carla.Location()
        self.world = self.vehicle.get_world.return_value
        self.world.get_settings.return_value.fixed_delta_seconds = 0.1
        self.world.get_actors.return_value.filter.return_value = []
        self.map = Mock(spec=carla.Map, name="Town02_Opt")
        self.map.name = "Town02_Opt"
        self.map.get_topology.return_value = []
        self.map.get_spawn_points.return_value = [carla.Transform()]
        self.world.get_map.return_value = self.map

    def test_disabled_route_enables_tm_even_with_file_or_waypoints(self):
        inline = ConfigManager().resolve_route({"from_file": "Town02_example_route.yaml"})
        for route in (inline, {"from_file": "Town02_example_route.yaml"}, {}):
            with self.subTest(route=route), patch("recorder.vehicle.BasicAgent") as agent:
                command = ActorFactory(self.world).create_vehicle_spawn_command({
                    "name": "ego", "type": self.vehicle.type_id, "spawn_point": 0,
                    "route": dict(route, mode="disabled"),
                })
                self.assertTrue(command["use_autopilot"])
                self.assertIsNone(command["route_config"])
                Vehicle(1, "ego", ".", self.vehicle, command["route_config"]).control_step()
                agent.assert_not_called()
                self.vehicle.apply_control.assert_not_called()

    def test_strict_routes_require_an_unambiguous_source_on_the_right_map(self):
        source = {"from_file": "Town02_example_route.yaml"}
        manager = ConfigManager()
        for invalid in ({}, {"mode": "strict"}, dict(source, waypoints=[])):
            with self.subTest(invalid=invalid), self.assertRaises(ConfigValidationError):
                manager.resolve_route(invalid)
        with self.assertRaisesRegex(ConfigValidationError, "Town02_Opt.*Town01_Opt"):
            manager.resolve_route(source, map_name="Town01_Opt")

    @patch("recorder.vehicle.BasicAgent")
    def test_loop_reuses_the_compiled_plan_after_reaching_the_end(self, agent_class):
        route = ConfigManager().resolve_route({"from_file": "Town02_example_route.yaml", "loop": True})
        agent = agent_class.return_value
        planner = agent.get_global_planner.return_value
        planner.trace_route.side_effect = lambda start, end: [start, end]
        vehicle = Vehicle(1, "ego", ".", self.vehicle, route)
        plan = agent.set_global_plan.call_args.args[0]
        self.assertEqual(plan[0], plan[-1])
        self.assertEqual(len(plan), len(route["waypoints"]) + 1)
        agent.done.side_effect = [False, True]
        vehicle.control_step()
        vehicle.control_step()
        self.assertEqual(planner.trace_route.call_count, len(route["waypoints"]))
        self.assertEqual(agent.set_global_plan.call_count, 2)
        agent.set_global_plan.assert_called_with(plan)
        self.assertEqual(self.vehicle.apply_control.call_count, 2)

    def test_agent_stops_after_destination_and_uses_simulation_timestep(self):
        agent = BehaviorAgent(self.vehicle)
        agent.set_global_plan([])
        self.assertEqual(agent.run_step().brake, 1.0)
        controller = agent.get_local_planner()._vehicle_controller
        self.assertEqual(controller._lat_controller._dt, 0.1)
        self.assertEqual(controller._lon_controller._dt, 0.1)

    def test_vehicle_exports_the_navigation_agent_class(self):
        from recorder.vehicle import BasicAgent as VehicleAgent
        self.assertIs(VehicleAgent, BasicAgent)

    def test_agent_options_and_world_timestep_are_isolated(self):
        options = {"dt": 0.025, "max_brake": 0.85, "detection_speed_ratio": 2}
        agent = BasicAgent(self.vehicle, target_speed=42, opt_dict=options)
        self.assertEqual(options, {"dt": 0.025, "max_brake": 0.85, "detection_speed_ratio": 2})
        self.assertEqual(agent._speed_ratio, 2)
        self.assertEqual(agent._max_brake, 0.85)
        planner = agent.get_local_planner()
        self.assertEqual(planner._target_speed, 42)
        self.assertEqual(planner._vehicle_controller._lat_controller._dt, 0.025)
        self.assertEqual(planner._vehicle_controller._lon_controller._dt, 0.025)
        self.assertEqual(BasicAgent(self.vehicle).get_local_planner()._dt, 0.1)

    def test_empty_queue_and_dead_end_do_not_generate_waypoints(self):
        agent = BasicAgent(self.vehicle)
        planner = agent.get_local_planner()
        planner.set_global_plan([], stop_waypoint_creation=False)
        self.assertEqual(planner.run_step().brake, 1.0)
        self.assertFalse(planner.get_plan())
        waypoint = Mock(spec=carla.Waypoint)
        waypoint.next.return_value = []
        self.assertEqual(BasicAgent._generate_lane_change_path(waypoint), [])
        self.map.get_waypoint.return_value = None
        with self.assertRaises(nx.NetworkXNoPath):
            agent.get_global_planner().trace_route(carla.Location(), carla.Location(x=1))

    def test_constant_velocity_starts_and_restarts_in_meters_per_second(self):
        agent = ConstantVelocityAgent(self.vehicle, target_speed=36)
        agent.stop_constant_velocity()
        agent.restart_constant_velocity()
        speeds = [call.args[0].x for call in self.vehicle.enable_constant_velocity.call_args_list]
        self.assertEqual(speeds, [10, 10])

    def test_tailgating_keeps_the_destination_and_handles_missing_neighbors(self):
        agent = BehaviorAgent(self.vehicle)
        waypoint = Mock(spec=carla.Waypoint, lane_id=-1)
        waypoint.right_lane_marking.lane_change = carla.LaneChange.Both
        waypoint.get_right_waypoint.return_value = None
        waypoint.left_lane_marking.lane_change = carla.LaneChange.Both
        waypoint.get_left_waypoint.return_value = Mock(lane_id=-2, lane_type=carla.LaneType.Driving)
        destination = Mock(spec=carla.Waypoint)
        original = [(destination, RoadOption.LANEFOLLOW)]
        agent.set_global_plan(original)
        agent._vehicle_obstacle_detected = Mock(side_effect=[(True, self.vehicle, 4), (False, None, -1)])
        change = [(waypoint, RoadOption.CHANGELANELEFT)]
        agent._generate_lane_change_path = Mock(return_value=change)
        agent.trace_route = Mock(return_value=original)
        agent._tailgating(waypoint, [self.vehicle])
        agent.trace_route.assert_called_once_with(waypoint, destination)
        self.assertEqual(list(agent.get_local_planner().get_plan()), change + original)

    def test_failed_lane_change_preserves_the_current_plan(self):
        agent = BasicAgent(self.vehicle)
        original = list(agent.get_local_planner().get_plan())
        with patch.object(agent, "_generate_lane_change_path", return_value=[]):
            agent.lane_change("right")
        self.assertEqual(list(agent.get_local_planner().get_plan()), original)
        with self.assertRaises(nx.NetworkXNoPath):
            agent.get_global_planner().trace_route(carla.Location(), carla.Location(x=1))
