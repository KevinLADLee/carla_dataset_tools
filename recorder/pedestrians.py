"""Fixed crossings and roaming walkers share one controller lifecycle and clock."""

import csv
import math
from pathlib import Path

import carla

from config.traffic import DEFAULT_CROSS_FACTOR, pedestrian_population, walker_name
from core.geometry import POSE_FIELDS
from param import FRAME_TIMEOUT_SECONDS
from recorder.carla_transform import carla_transform_to_transform, xyz
from recorder.walker_sampling import WalkerSampler


def location(point):
    return carla.Location(x=point["x"], y=-point["y"], z=point["z"])


class Crossings:
    def __init__(
        self, world, spec, directory, cleanup, *, actor_cleanup=None, population=None
    ):
        self.world, self.map = world, world.get_map()
        self.population = population or pedestrian_population({"pedestrians": spec})
        self.cross_factor = spec.get("cross_factor", DEFAULT_CROSS_FACTOR)
        self.directory, self.cleanup = Path(directory), cleanup
        self.actor_cleanup = actor_cleanup if actor_cleanup is not None else cleanup
        self.walkers, self.arrived = [], set()
        polygons, polygon = [], []
        for point in self.map.get_crosswalks():
            xy = [point.x, -point.y]
            if polygon and math.dist(xy, polygon[0]) < 0.02:
                polygons.append(polygon)
                polygon = []
            else:
                polygon.append(xy)
        self.fixed = spec.get("crossings", [])
        self.metadata = {
            "requested": self.population.requested,
            "actors": {},
            "map_crosswalks_xy": polygons,
            "trajectory_file": "pedestrian_tracks.csv",
        }

    @property
    def actors(self):
        return {plan["name"]: walker for plan, walker, _ in self.walkers}

    def _attach(self, plan, walker, controller_bp):
        self.actor_cleanup.callback(walker.destroy)
        controller = self.world.spawn_actor(
            controller_bp, carla.Transform(), attach_to=walker
        )
        self.actor_cleanup.callback(controller.destroy)
        self.walkers.append((plan, walker, controller))
        info = dict(
            actor_id=walker.id, controller_id=controller.id, blueprint=walker.type_id
        )
        if self.population.count:
            info.update(
                start=plan["start"], goal=plan["goal"], speed_mps=plan["speed_mps"]
            )
            self.metadata["spawned"] = len(self.walkers)
        self.metadata["actors"][plan["name"]] = info

    def _spawn_random(self, lib, controller_bp, origin):
        self.sampler = WalkerSampler(self.world, self.map, self.population)
        self.metadata["sampling"], spawned = self.sampler.source, 0
        for start, goal, bp in self.sampler.candidates(lib, origin):
            speeds = (
                bp.get_attribute("speed").recommended_values
                if bp.has_attribute("speed")
                else []
            )
            speed = float(speeds[1]) if len(speeds) > 1 else 1.4
            self.metadata["attempts"] += 1
            walker = self.world.try_spawn_actor(bp, carla.Transform(start))
            if walker is not None:
                plan = dict(
                    name=walker_name(spawned),
                    start=xyz(start),
                    goal=xyz(goal),
                    speed_mps=speed,
                    roam=True,
                )
                self._attach(plan, walker, controller_bp)
                spawned += 1
                if spawned == self.population.count:
                    return
        raise RuntimeError(
            f"pedestrians: requested {self.population.count} random walkers, spawned {spawned} "
            f"within radius_m={self.population.radius_m} after {self.metadata['attempts']} spawn attempts"
        )

    def spawn(self, *, origin=None):
        if self.population.count:
            self.metadata.update(
                seed=self.population.seed,
                origin=xyz(origin) if origin is not None else None,
                radius_m=self.population.radius_m,
                attempts=0,
                spawned=0,
            )
        self.world.set_pedestrians_seed(self.population.seed)
        self.world.set_pedestrians_cross_factor(self.cross_factor)
        lib = self.world.get_blueprint_library()
        controller_bp = lib.find("controller.ai.walker")
        for crossing in self.fixed:
            name = crossing["name"]
            try:
                bp = lib.find(crossing["blueprint"])
                walker = self.world.spawn_actor(
                    bp, carla.Transform(location(crossing["start"]))
                )
                self._attach(crossing, walker, controller_bp)
            except (RuntimeError, IndexError) as exc:
                raise RuntimeError(f"Failed to spawn pedestrian {name}: {exc}") from exc
        if self.population.count:
            self._spawn_random(lib, controller_bp, origin)
        self.world.tick(seconds=FRAME_TIMEOUT_SECONDS)
        for crossing, walker, controller in self.walkers:
            controller.start()
            self.actor_cleanup.callback(controller.stop)
            controller.go_to_location(location(crossing["goal"]))
            controller.set_max_speed(crossing["speed_mps"])
        path = self.directory / self.metadata["trajectory_file"]
        stream = self.cleanup.enter_context(path.open("x", newline="", buffering=1))
        fields = (
            "frame",
            "timestamp",
            "name",
            "actor_id",
            *POSE_FIELDS,
            "driving_lane",
            "arrived",
        )
        self.writer = csv.DictWriter(stream, fields)
        self.writer.writeheader()

    def observe(self, snapshot, save):
        for crossing, walker, controller in self.walkers:
            actor = snapshot.find(walker.id)
            if actor is None:
                raise RuntimeError(
                    f"Pedestrian {walker.id} missing at frame {snapshot.frame}"
                )
            transform = actor.get_transform()
            pose = carla_transform_to_transform(transform).to_dict()
            goal = crossing["goal"]
            distance = math.hypot(pose["x"] - goal["x"], pose["y"] - goal["y"])
            if crossing.get("roam"):
                if distance <= 1.0:
                    crossing["goal"] = xyz(self.sampler.destination(transform.location))
                    controller.go_to_location(location(crossing["goal"]))
            elif distance <= 0.5 and walker.id not in self.arrived:
                controller.set_max_speed(0.0)
                self.arrived.add(walker.id)
            if save:
                lane = self.map.get_waypoint(
                    transform.location,
                    project_to_road=False,
                    lane_type=carla.LaneType.Driving,
                )
                pose.update(
                    frame=snapshot.frame,
                    timestamp=snapshot.timestamp.elapsed_seconds,
                    name=crossing["name"],
                    actor_id=walker.id,
                    driving_lane=int(lane is not None),
                    arrived=int(walker.id in self.arrived),
                )
                self.writer.writerow(pose)
