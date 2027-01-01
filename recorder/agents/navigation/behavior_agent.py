# Copyright (c) 2018-2020 CVC.
# SPDX-License-Identifier: MIT
"""Speed and lane choices based on nearby vehicles, walkers and traffic lights."""

import carla
from networkx import NetworkXNoPath

from agents.navigation.behavior_agent import BehaviorAgent as TrafficBehavior
from agents.tools.misc import get_speed

from .basic_agent import BasicAgent


class BehaviorAgent(TrafficBehavior, BasicAgent):
    """Use the recorder's planners and handle missing lanes and disconnected detours."""

    def _tailgating(self, waypoint, vehicle_list):
        """Prefer the right lane when making room for a faster vehicle behind us."""
        distance = max(self._behavior.min_proximity_threshold, self._speed_limit / 2)
        behind, vehicle, _ = self._vehicle_obstacle_detected(
            vehicle_list, distance, up_angle_th=180, low_angle_th=160
        )
        if not behind or self._speed >= get_speed(vehicle):
            return
        lanes = (
            ("right", 1, carla.LaneChange.Right),
            ("left", -1, carla.LaneChange.Left),
        )
        for direction, offset, flag in lanes:
            marking = getattr(waypoint, f"{direction}_lane_marking")
            adjacent = getattr(waypoint, f"get_{direction}_waypoint")()
            if not marking or not marking.lane_change & flag or adjacent is None:
                continue
            if (
                waypoint.lane_id * adjacent.lane_id <= 0
                or adjacent.lane_type != carla.LaneType.Driving
            ):
                continue
            blocked, _, _ = self._vehicle_obstacle_detected(
                vehicle_list, distance, up_angle_th=180, lane_offset=offset
            )
            if not blocked and self._evade_tailgater(waypoint, direction):
                return

    def _evade_tailgater(self, waypoint, direction):
        """Follow the CARLA 1.0 lane-change maneuver, then resume toward the original destination."""
        plan = self._local_planner.get_plan()
        if not plan:
            return False
        destination, speed = plan[-1][0], self._vehicle.get_velocity().length()
        change = self._generate_lane_change_path(
            waypoint,
            direction,
            distance_same_lane=0,
            distance_other_lane=max(3 * speed, 10),
            lane_change_distance=max(2 * speed, 10),
            check=False,
            step_distance=self._sampling_resolution,
        )
        if not change:
            return False
        try:
            continuation = self.trace_route(change[-1][0], destination)
        except NetworkXNoPath:
            return False
        if not continuation:
            return False
        self.set_global_plan(change + continuation)
        self._behavior.tailgate_counter = 200
        return True
