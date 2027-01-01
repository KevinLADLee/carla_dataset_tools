# Copyright (c) 2018-2020 CVC.
# SPDX-License-Identifier: MIT
"""Route following with traffic light and vehicle detection."""

from functools import partial

import carla
from shapely.geometry import Polygon

from agents.navigation.basic_agent import BasicAgent as Driver
from agents.tools.hints import ObstacleDetectionResult
from agents.tools.misc import is_within_distance

from .global_route_planner import GlobalRoutePlanner
from .local_planner import LocalPlanner, resolve_map
from .local_planner import RoadOption as RoadOption


class BasicAgent(Driver):
    """Follow random or planned routes, respecting red lights and vehicles but ignoring stop signs."""

    def __init__(
        self, vehicle, target_speed=20, opt_dict=None, map_inst=None, grp_inst=None
    ):
        """Set speed in km/h. Optionally reuse a map and router and override local planner settings."""
        self._vehicle, self._world = vehicle, vehicle.get_world()
        self._map, self._last_traffic_light = resolve_map(self._world, map_inst), None
        options = dict(opt_dict or {}, target_speed=target_speed)
        defaults = dict(
            ignore_traffic_lights=False,
            ignore_stop_signs=False,
            ignore_vehicles=False,
            use_bbs_detection=False,
            sampling_resolution=2.0,
            base_tlight_threshold=5.0,
            base_vehicle_threshold=5.0,
            max_brake=0.5,
            offset=0,
        )
        for key, default in defaults.items():
            setattr(self, "_" + key, options.get(key, default))
        self._target_speed = target_speed
        self._speed_ratio = options.get("detection_speed_ratio", 1)
        self._local_planner = LocalPlanner(vehicle, options, self._map)
        if grp_inst and not isinstance(grp_inst, GlobalRoutePlanner):
            print("Warning: Ignoring the given map as it is not a 'carla.Map'")
            grp_inst = None
        self._global_planner = grp_inst or GlobalRoutePlanner(
            self._map, self._sampling_resolution
        )
        self._lights_list = self._world.get_actors().filter("*traffic_light*")
        self._lights_map = {}  # Traffic light ID to trigger waypoint

    def lane_change(
        self, direction, same_lane_time=0, other_lane_time=0, lane_change_time=2
    ):
        """Change left or right, with approach, crossing and departure times in seconds."""
        speed = self._vehicle.get_velocity().length()
        path = self._generate_lane_change_path(
            self._map.get_waypoint(self._vehicle.get_location()),
            direction,
            same_lane_time * speed,
            other_lane_time * speed,
            lane_change_time * speed,
            False,
            1,
            self._sampling_resolution,
        )
        if path:
            self.set_global_plan(path)
        else:
            print("WARNING: Ignoring the lane change as no path was found")

    # Keep CARLA Location.distance at both detection sites. The upstream
    # helper uses a different precision and adds epsilon even for a zero gap.
    def _vehicle_obstacle_detected(
        self,
        vehicle_list=None,
        max_distance=None,
        up_angle_th=90,
        low_angle_th=0,
        lane_offset=0,
    ):
        """Look for blocking vehicles along the current route or the specified adjacent lane."""

        def get_route_polygon():
            vertices = []

            def add_edges(location, transform):
                right = transform.get_right_vector()
                for offset in (self._offset + extent.y, self._offset - extent.y):
                    point = location + carla.Location(
                        offset * right.x, offset * right.y
                    )
                    vertices.append([point.x, point.y, point.z])

            add_edges(ego_location, ego_transform)
            for wp, _ in self._local_planner.get_plan():
                if ego_location.distance(wp.transform.location) > max_distance:
                    break
                add_edges(wp.transform.location, wp.transform)
            return Polygon(vertices) if len(vertices) >= 3 else None

        clear = ObstacleDetectionResult(False, None, -1)
        if self._ignore_vehicles:
            return clear
        if vehicle_list is None:
            vehicle_list = self._world.get_actors().filter("*vehicle*")
        if len(vehicle_list) == 0:
            return clear
        if not max_distance:
            max_distance = self._base_vehicle_threshold
        ego_transform = self._vehicle.get_transform()
        ego_location = ego_transform.location
        ego_wpt = self._map.get_waypoint(ego_location)
        if ego_wpt.lane_id < 0:
            lane_offset = -lane_offset
        extent = self._vehicle.bounding_box.extent
        ego_transform.location += carla.Location(
            extent.x * ego_transform.get_forward_vector()
        )
        crosses_lane = abs(self._offset) + extent.y > ego_wpt.lane_width / 2
        use_bbs = self._use_bbs_detection or crosses_lane or ego_wpt.is_junction
        route_polygon = get_route_polygon()

        def lane(wp):
            return wp.road_id, wp.lane_id + lane_offset

        for vehicle in vehicle_list:
            if vehicle.id == self._vehicle.id:
                continue
            target = vehicle.get_transform()
            if target.location.distance(ego_location) > max_distance:
                continue
            wp = self._map.get_waypoint(target.location, lane_type=carla.LaneType.Any)
            # Use the whole bounding box at junctions and when the offset crosses lanes.
            if (use_bbs or wp.is_junction) and route_polygon:
                box = vehicle.bounding_box
                vertices = box.get_world_vertices(vehicle.get_transform())
                polygon = Polygon([(v.x, v.y, v.z) for v in vertices])
                if not route_polygon.intersects(polygon):
                    continue
                distance = vehicle.get_location().distance(ego_location)
            else:
                target_lane = wp.road_id, wp.lane_id
                if lane(ego_wpt) != target_lane:
                    planner = self._local_planner
                    upcoming, _ = planner.get_incoming_waypoint_and_direction(steps=3)
                    if not upcoming or lane(upcoming) != target_lane:
                        continue
                # Measure from the ego front to the rear of the target.
                forward = target.get_forward_vector()
                length = vehicle.bounding_box.extent.x
                rear = carla.Location(x=length * forward.x, y=length * forward.y)
                target.location -= rear
                angles = [low_angle_th, up_angle_th]
                if not is_within_distance(target, ego_transform, max_distance, angles):
                    continue
                distance = target.location.distance(ego_transform.location)
            return ObstacleDetectionResult(True, vehicle, distance)
        return clear

    # The 1.0 planner's path builder takes no agent state. Bind its unused
    # receiver so callers can still plan from a waypoint before creating an agent.
    _generate_lane_change_path = staticmethod(
        partial(Driver._generate_lane_change_path, None)
    )
