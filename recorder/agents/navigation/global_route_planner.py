# Copyright (c) 2018-2020 CVC.
# SPDX-License-Identifier: MIT
"""A* routing over CARLA road segments and legal lane changes."""

import networkx as nx

from agents.navigation import global_route_planner as upstream

RoadOption = upstream.RoadOption


class GlobalRoutePlanner(upstream.GlobalRoutePlanner):
    """Report disconnected roads even when the map has no nearby waypoint."""

    def _localize(self, location):
        wp = self._wmap.get_waypoint(location)
        if wp is None:
            return None
        try:
            return self._road_id_to_edge[wp.road_id][wp.section_id][wp.lane_id]
        except KeyError:
            return None

    def _path_search(self, origin, destination):
        start, end = self._localize(origin), self._localize(destination)
        if start is None or end is None:
            raise nx.NetworkXNoPath(
                f"No road topology connecting {origin} to {destination}"
            )
        route = nx.astar_path(
            self._graph,
            start[0],
            end[0],
            heuristic=self._distance_heuristic,
            weight="length",
        )
        route.append(end[1])
        return route
