import logging
import random
from dataclasses import dataclass
from enum import Enum
from itertools import count

import carla

from config import sensor_catalog as catalog
from config.config_manager import ConfigManager
from config.traffic import Population, vehicle_population
from recorder import camera
from recorder.carla_transform import create_spawn_point
from recorder.dvs_camera import DVSCamera
from recorder.gnss import GNSS
from recorder.imu import IMU
from recorder.infrastructure import Infrastructure
from recorder.lidar import Lidar, SemanticLidar
from recorder.radar import Radar
from recorder.v2x_sensor import CustomV2XSensor, V2XSensor
from recorder.vehicle import OtherVehicle, Vehicle
from recorder.world import WorldActor

logger = logging.getLogger(__name__)
SENSOR_WRITERS = {
    "sensor.camera.rgb": camera.RgbCamera,
    catalog.RT_RGB: camera.RayTracedLensCamera,
    catalog.RT_DISTANCE: camera.RayTracedLensDistanceCamera,
    catalog.RT_INSTANCE: camera.RayTracedLensInstanceCamera,
    "sensor.camera.depth": camera.DepthCamera,
    "sensor.camera.semantic_segmentation": camera.SemanticSegmentationCamera,
    "sensor.camera.instance_segmentation": camera.InstanceSegmentationCamera,
    "sensor.camera.optical_flow": camera.OpticalFlowCamera,
    "sensor.camera.dvs": DVSCamera,
    "sensor.lidar.ray_cast": Lidar,
    "sensor.lidar.hss_lidar": Lidar,
    "sensor.lidar.ray_cast_semantic": SemanticLidar,
    "sensor.other.radar": Radar,
    "sensor.other.imu": IMU,
    "sensor.other.gnss": GNSS,
    "sensor.other.v2x": V2XSensor,
    "sensor.other.v2x_custom": CustomV2XSensor,
}


class NodeType(Enum):
    DEFAULT, WORLD, VEHICLE, INFRASTRUCTURE, SENSOR, OTHER_VEHICLE = range(6)


class Node:
    def __init__(self, actor=None, node_type=NodeType.DEFAULT):
        self._actor, self._node_type, self._children_nodes = actor, node_type, []

    def add_child(self, node):
        self._children_nodes.append(node)

    def get_actor(self):
        return self._actor

    def get_children(self):
        return self._children_nodes

    def get_node_type(self):
        return self._node_type

    def destroy(self):
        for node in self._children_nodes:
            node.destroy()
        if self._actor is not None:
            self._actor.destroy()

    def tick_controller(self):
        if self._node_type in CONTROLLERS:
            self._actor.control_step()

    def tick_data_saving(self, frame_id, timestamp):
        if self._node_type in WRITERS or self._node_type == NodeType.INFRASTRUCTURE:
            return self._actor.save_to_disk(frame_id, timestamp, True)


# An RSU broadcasts V2X and writes metadata only. Its sensors write every frame.
CONTROLLERS = (NodeType.VEHICLE, NodeType.OTHER_VEHICLE, NodeType.INFRASTRUCTURE)
WRITERS = (NodeType.SENSOR, NodeType.VEHICLE, NodeType.WORLD)


@dataclass(frozen=True, slots=True)
class SpawnPlan:
    """One map-resolved request, including its ordered collision alternatives."""

    commands: tuple[dict, ...]
    origin: carla.Location | None
    vehicles: Population
    background_reserve: tuple[tuple[int, carla.Transform], ...]


class ActorFactory:
    def __init__(self, world: carla.World, base_save_dir=None):
        self._ids, self.world, self.base_save_dir = count(), world, base_save_dir
        self.blueprint_lib = world.get_blueprint_library()
        self.spawn_points = world.get_map().get_spawn_points()

    def generate_uid(self):
        return next(self._ids)

    def prepare_spawn_commands(self, config) -> SpawnPlan:
        fixed = config.get("other_vehicles", {}).get("spawn_points", ())
        count = len(self.spawn_points)

        def check(path, index):
            if isinstance(index, int) and not 0 <= index < count:
                raise ValueError(
                    f"{path}: index {index} is outside the map's {count} spawn points"
                )

        for i, actor in enumerate(config["actors"]):
            check(f"actors[{i}].spawn_point", actor["spawn_point"])
        for i, index in enumerate(fixed):
            check(f"other_vehicles.spawn_points[{i}]", index)
        commands = []
        for actor in config["actors"]:
            if actor["type"].startswith("vehicle."):
                command = self.create_vehicle_spawn_command
            elif actor["type"].startswith("infrastructure"):
                command = self.create_infrastructure_spawn_command
            else:
                raise ValueError(f"Unsupported actor type: {actor['type']}")
            commands.append(command(actor))
        origin = carla.Location(commands[0]["transform"].location) if commands else None
        vehicles, reserve = vehicle_population(config), ()
        if vehicles.requested:
            reserved = [
                cmd["transform"] for cmd in commands if cmd["type"] == "vehicle"
            ]
            traffic, reserve = self._sample_background(
                vehicles, fixed, reserved, origin, vehicles.seed
            )
            commands.extend(traffic)
        return SpawnPlan(tuple(commands), origin, vehicles, reserve)

    def _rig_command(self, actor_info, kind):
        name, point = actor_info.get("name", ""), actor_info["spawn_point"]
        if type(point) is int:
            transform = self.spawn_points[point]
        else:
            transform = create_spawn_point(**point)
        sensors = [
            self.create_sensor_spawn_command(sensor, name)
            for sensor in actor_info.get("sensors", [])
        ]
        return {
            "type": kind,
            f"{kind}_name": name,
            "transform": transform,
            "sensors": sensors,
        }

    def create_vehicle_spawn_command(self, actor_info):
        """Only vehicles without a route or parking constraint use Traffic Manager."""
        blueprint = self.blueprint_lib.find(actor_info["type"])
        route = None
        if "route" in actor_info:
            route = self._parse_route_config(actor_info["route"])
        return dict(
            self._rig_command(actor_info, "vehicle"),
            blueprint=blueprint,
            actor_info=actor_info,
            route_config=route,
            use_autopilot=route is None and not actor_info.get("parked", False),
        )

    def create_infrastructure_spawn_command(self, actor_info):
        types = (sensor["type"] for sensor in actor_info.get("sensors", []))
        if "sensor.other.v2x" in types:
            raise RuntimeError(
                f"Infrastructure '{actor_info.get('name', '')}' cannot use 'sensor.other.v2x' (V2X CAM). "
                "CAM requires vehicle dynamics. Use 'sensor.other.v2x_custom' for Infrastructure."
            )
        return self._rig_command(actor_info, "infrastructure")

    def _parse_route_config(self, route_info):
        """A disabled route uses Traffic Manager, just like a vehicle without a route."""
        map_name = self.world.get_map().name if "from_file" in route_info else None
        route = ConfigManager().resolve_route(route_info, map_name=map_name)
        if route.get("mode") != "disabled":
            return {"mode": "strict", "loop": False, **route}

    def create_sensor_spawn_command(self, sensor_info, parent_vehicle_name):
        kind = str(sensor_info.get("type"))
        name = sensor_info.get("name", "")
        label = f"Sensor {name} ({kind})"
        blueprint = self.blueprint_lib.find(kind)
        attributes = sensor_info
        if kind in catalog.RT_TYPES:
            attributes = catalog.rt_lens_attributes(sensor_info)
        for key, value in attributes.items():
            if key in ("type", "name", "spawn_point"):
                continue
            if not blueprint.has_attribute(key):
                raise ValueError(f"{label} has no attribute '{key}'")
            try:
                blueprint.set_attribute(key, str(value))
            except (ValueError, RuntimeError) as exc:
                raise ValueError(f"{label}: invalid {key}={value!r}") from exc
        return dict(
            type="sensor",
            sensor_type=kind,
            sensor_name=name,
            blueprint=blueprint,
            transform=create_spawn_point(**sensor_info["spawn_point"]),
            parent_vehicle_name=parent_vehicle_name,
            sensor_info=sensor_info,
        )

    def create_other_vehicle_spawn_commands(
        self, other_vehicles_info, reserved_transforms=(), seed=None, *, origin=None
    ):
        vehicles = vehicle_population({"other_vehicles": other_vehicles_info})
        fixed = other_vehicles_info.get("spawn_points", ())
        commands, _ = self._sample_background(
            vehicles, fixed, reserved_transforms, origin, seed
        )
        return commands

    def _sample_background(self, vehicles, fixed, reserved_transforms, origin, seed):
        """Draw fixed models before shuffling. Use the remaining order for retries."""
        rng = random if seed is None else random.Random(seed)
        blueprints = self.blueprint_lib.filter("vehicle.*")

        def command(index, sampled):
            return dict(
                type="other_vehicle",
                blueprint=rng.choice(blueprints),
                spawn_index=index,
                transform=self.spawn_points[index],
                use_autopilot=True,
                random=sampled,
            )

        commands, count = [command(i, False) for i in fixed], vehicles.count
        if not count:
            return commands, ()
        if vehicles.radius_m is not None and origin is None:
            raise ValueError(
                "other_vehicles.radius_m requires a capture actor as origin"
            )

        def position(point):
            return point.x, point.y, point.z

        occupied = {position(t.location) for t in reserved_transforms}
        occupied.update(position(cmd["transform"].location) for cmd in commands)
        available = []
        for i, point in enumerate(self.spawn_points):
            xyz = position(point.location)
            if xyz not in occupied and vehicles.contains(*xyz[:2], origin):
                available.append(i)
                occupied.add(xyz)
        if count > len(available):
            logger.warning(
                "Requested %d other_vehicles, limiting to %d available spawn points.",
                count,
                len(available),
            )
        rng.shuffle(available)
        commands.extend(command(i, True) for i in available[:count])
        return commands, tuple((i, self.spawn_points[i]) for i in available[count:])

    def create_world_node(self):
        world = WorldActor(self.generate_uid(), self.world, self.base_save_dir)
        return Node(world, NodeType.WORLD)

    def create_actor_node(self, cmd, carla_actor=None):
        kind = cmd["type"]
        if kind == "other_vehicle":
            actor = OtherVehicle(self.generate_uid(), "", "/tmp", carla_actor)
        elif kind in ("vehicle", "infrastructure"):
            args = self.generate_uid(), cmd[f"{kind}_name"], self.base_save_dir
            if kind == "vehicle":
                actor = Vehicle(*args, carla_actor, cmd["route_config"])
            else:
                actor = Infrastructure(*args, cmd["transform"])
        else:
            raise ValueError(f"Unsupported spawn command: {kind}")
        return Node(actor, NodeType[kind.upper()])

    def create_sensor_object(self, sensor_cmd, carla_sensor, parent_vehicle):
        kind = sensor_cmd["sensor_type"]
        if kind not in SENSOR_WRITERS:
            raise AttributeError(f"Unsupported sensor type: {kind}")
        writer = SENSOR_WRITERS[kind]
        name = sensor_cmd["sensor_name"]
        directory = parent_vehicle.get_save_dir()
        return writer(
            self.generate_uid(), name, directory, parent_vehicle, carla_sensor
        )
