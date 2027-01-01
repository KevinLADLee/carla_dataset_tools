import math
import random

import carla


def _sidewalks(road_map):
    # The server's random navmesh points may use a different RNG from set_pedestrians_seed.
    points = {}
    for road in road_map.generate_waypoints(4.0):
        if road.is_junction:
            continue
        side = road_map.get_waypoint(
            road.transform.location, lane_type=carla.LaneType.Sidewalk
        )
        if side and not side.is_junction and side.lane_width >= 1.2:
            points[side.id] = side.transform.location
    return [points[k] for k in sorted(points)]


class WalkerSampler:
    """Sample in CARLA coordinates. The spawn radius does not constrain destinations."""

    def __init__(self, world, road_map, population):
        self.world = world
        self.population = population
        self.rng = random.Random(population.seed)
        self.points = _sidewalks(road_map)
        self.source = "sidewalk" if self.points else "navigation"

    def destination(self, start):
        for _ in range(16):
            goal = (
                self.rng.choice(self.points)
                if self.points
                else self.world.get_random_location_from_navigation()
            )
            if goal is None:
                continue
            if math.hypot(goal.x - start.x, goal.y - start.y) >= 3.0:
                return goal
        raise RuntimeError("pedestrians: no distinct navigation destination available")

    def candidates(self, library, origin):
        if self.population.radius_m is not None and origin is None:
            raise ValueError("pedestrians.radius_m requires a spawn origin")
        blueprints = sorted(library.filter("walker.pedestrian.*"), key=lambda bp: bp.id)
        if not blueprints:
            raise RuntimeError("No walker.pedestrian.* blueprints available")
        remaining = self.points.copy()
        self.rng.shuffle(remaining)
        limit = max(128, self.population.count * 32)
        for _ in range(len(remaining) if remaining else limit):
            point = (
                remaining.pop()
                if remaining
                else self.world.get_random_location_from_navigation()
            )
            if point is None or not self.population.contains(point.x, point.y, origin):
                continue
            if self.points:
                # OpenDRIVE elevation may differ from the physical pavement.
                hit = self.world.ground_projection(
                    carla.Location(point.x, point.y, point.z + 2.0), 4.0
                )
                if not hit or hit.label != carla.CityObjectLabel.Sidewalks:
                    continue
                point = hit.location
            start = carla.Location(point.x, point.y, point.z + 1.05)
            # Existing seeds draw the destination before the blueprint.
            yield start, self.destination(start), self.rng.choice(blueprints)
            limit -= 1
            if not limit:
                return
