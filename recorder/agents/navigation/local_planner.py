# Copyright (c) 2018-2020 CVC.
# SPDX-License-Identifier: MIT
import random

import carla

from agents.navigation import local_planner as upstream

RoadOption = upstream.RoadOption


def resolve_map(world, map_inst):
    if map_inst:
        if isinstance(map_inst, carla.Map):
            return map_inst
        print("Warning: Ignoring the given map as it is not a 'carla.Map'")
    return world.get_map()


class LocalPlanner(upstream.LocalPlanner):
    """Use the actual simulation timestep and the recorder's longitudinal tuning."""

    def __init__(self, vehicle, opt_dict=None, map_inst=None):
        settings = dict(opt_dict or {})
        dt = settings["dt"] = (
            settings.get("dt")
            or vehicle.get_world().get_settings().fixed_delta_seconds
            or 0.05
        )
        settings.setdefault(
            "lateral_control_dict", dict(K_P=1.95, K_I=0.05, K_D=0.2, dt=dt)
        )
        settings.setdefault(
            "longitudinal_control_dict", dict(K_P=1.0, K_I=0.05, K_D=0, dt=dt)
        )
        super().__init__(vehicle, settings, map_inst)

    def _compute_next_waypoints(self, k=1):
        queue = self._waypoints_queue
        if not queue:
            return
        for _ in range(min(queue.maxlen - len(queue), k)):
            current = queue[-1][0]
            candidates = list(current.next(self._sampling_radius))
            if not candidates:
                break
            if len(candidates) == 1:
                queue.append((candidates[0], RoadOption.LANEFOLLOW))
            else:
                options = _retrieve_options(candidates, current)
                option = random.choice(options)
                queue.append((candidates[options.index(option)], option))


def _retrieve_options(list_waypoints, current_waypoint):
    """Look three metres into each branch so the turn is apparent even at junction entry."""
    options = []
    for waypoint in list_waypoints:
        ahead = waypoint.next(3.0)
        options.append(
            upstream._compute_connection(
                current_waypoint, ahead[0] if ahead else waypoint
            )
        )
    return options
