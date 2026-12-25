"""Prepare CARLA 1.0 spawn commands and construct nodes for their responses."""

from dataclasses import dataclass
from enum import Enum
import logging
import random

import carla

from config.config_manager import ConfigManager
from config.sensor_catalog import RT_DISTANCE, RT_INSTANCE, RT_RGB, RT_TYPES, rt_lens_attributes
from config.traffic import Population, vehicle_population
from core.geometry import Location, Rotation, Transform
from recorder.carla_transform import transform_to_carla_transform
from recorder.camera import (
    DepthCamera, InstanceSegmentationCamera, OpticalFlowCamera, RayTracedLensCamera,
    RayTracedLensDistanceCamera, RayTracedLensInstanceCamera, RgbCamera, SemanticSegmentationCamera,
)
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
    'sensor.camera.rgb': RgbCamera,
    RT_RGB: RayTracedLensCamera,
    RT_DISTANCE: RayTracedLensDistanceCamera,
    RT_INSTANCE: RayTracedLensInstanceCamera,
    'sensor.camera.depth': DepthCamera,
    'sensor.camera.semantic_segmentation': SemanticSegmentationCamera,
    'sensor.camera.instance_segmentation': InstanceSegmentationCamera,
    'sensor.camera.optical_flow': OpticalFlowCamera,
    'sensor.camera.dvs': DVSCamera,
    'sensor.lidar.ray_cast': Lidar,
    'sensor.lidar.hss_lidar': Lidar,
    'sensor.lidar.ray_cast_semantic': SemanticLidar,
    'sensor.other.radar': Radar,
    'sensor.other.imu': IMU,
    'sensor.other.gnss': GNSS,
    'sensor.other.v2x': V2XSensor,
    'sensor.other.v2x_custom': CustomV2XSensor,
}


class NodeType(Enum):
    DEFAULT = 0
    WORLD = 1
    VEHICLE = 2
    INFRASTRUCTURE = 3
    SENSOR = 4
    OTHER_VEHICLE = 5


class Node:
    def __init__(self, actor=None, node_type=NodeType.DEFAULT):
        self._actor = actor
        self._node_type = node_type
        self._children_nodes = []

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
        if self._node_type in (NodeType.VEHICLE, NodeType.OTHER_VEHICLE, NodeType.INFRASTRUCTURE):
            self._actor.control_step()

    def tick_data_saving(self, frame_id, timestamp):
        if self._node_type in (NodeType.SENSOR, NodeType.VEHICLE, NodeType.WORLD, NodeType.INFRASTRUCTURE):
            return self._actor.save_to_disk(frame_id, timestamp, True)


def create_spawn_point(x=0., y=0., z=0., roll=0., pitch=0., yaw=0.):
    return transform_to_carla_transform(Transform(Location(x, y, z), Rotation(roll=roll, pitch=pitch, yaw=yaw)))


@dataclass(frozen=True, slots=True)
class SpawnPlan:
    """One map-resolved request, including its ordered collision alternatives."""
    commands: tuple[dict, ...]
    origin: carla.Location | None
    vehicles: Population
    background_reserve: tuple[tuple[int, carla.Transform], ...]


class ActorFactory:
    def __init__(self, world: carla.World, base_save_dir=None):
        self._uid_count = 0
        self.world = world
        self.blueprint_lib = world.get_blueprint_library()
        self.spawn_points = world.get_map().get_spawn_points()
        self.base_save_dir = base_save_dir

    def generate_uid(self):
        uid = self._uid_count
        self._uid_count += 1
        return uid

    def prepare_spawn_commands(self, config) -> SpawnPlan:
        """Resolve a named capture config against the map before spawning any actors."""
        background = config.get('other_vehicles', {})
        references = [(f'actors[{i}].spawn_point', actor['spawn_point'])
                      for i, actor in enumerate(config['actors'])]
        references.extend((f'other_vehicles.spawn_points[{i}]', index)
                          for i, index in enumerate(background.get('spawn_points', [])))
        count = len(self.spawn_points)
        for path, index in references:
            if isinstance(index, int) and not 0 <= index < count:
                raise ValueError(f"{path}: index {index} is outside the map's {count} spawn points")

        commands = []
        for actor in config['actors']:
            if actor['type'].startswith('vehicle.'):
                commands.append(self.create_vehicle_spawn_command(actor))
            elif actor['type'].startswith('infrastructure'):
                commands.append(self.create_infrastructure_spawn_command(actor))
            else:
                raise ValueError(f"Unsupported actor type: {actor['type']}")
        origin = carla.Location(commands[0]['transform'].location) if commands else None
        vehicles = vehicle_population(config)
        reserve = ()
        if vehicles.requested:
            reserved = [cmd['transform'] for cmd in commands if cmd['type'] == 'vehicle']
            traffic, reserve = self._sample_background(
                vehicles, background.get('spawn_points', ()), reserved, origin, random.Random(vehicles.seed))
            commands.extend(traffic)
        return SpawnPlan(tuple(commands), origin, vehicles, reserve)

    def _rig_command(self, actor_info, kind):
        """Vehicles and virtual rigs share pose conversion and relative sensor mounts."""
        name = actor_info.get('name', '')
        point = actor_info['spawn_point']
        transform = self.spawn_points[point] if type(point) is int else create_spawn_point(**point)
        sensors = [self.create_sensor_spawn_command(sensor, name) for sensor in actor_info.get('sensors', [])]
        return {'type': kind, f'{kind}_name': name, 'transform': transform, 'sensors': sensors}

    def create_vehicle_spawn_command(self, actor_info):
        """Only vehicles without a route or parking constraint use Traffic Manager."""
        blueprint = self.blueprint_lib.find(actor_info['type'])
        route = self._parse_route_config(actor_info['route']) if 'route' in actor_info else None
        return {
            **self._rig_command(actor_info, 'vehicle'),
            'blueprint': blueprint,
            'actor_info': actor_info,
            'route_config': route,
            'use_autopilot': route is None and not actor_info.get('parked', False),
        }

    def create_infrastructure_spawn_command(self, actor_info):
        """A virtual rig may transmit custom messages, but CAM needs vehicle dynamics."""
        if any(sensor['type'] == 'sensor.other.v2x' for sensor in actor_info.get('sensors', [])):
            raise RuntimeError(
                f"Infrastructure '{actor_info.get('name', '')}' cannot use 'sensor.other.v2x' (V2X CAM). "
                "CAM requires vehicle dynamics. Use 'sensor.other.v2x_custom' for Infrastructure."
            )
        return self._rig_command(actor_info, 'infrastructure')

    def _parse_route_config(self, route_info):
        """A disabled route uses Traffic Manager, just like a vehicle without a route."""
        map_name = self.world.get_map().name if 'from_file' in route_info else None
        route = ConfigManager().resolve_route(route_info, map_name=map_name)
        if route.get('mode') == 'disabled':
            return None
        return {'mode': 'strict', 'loop': False, **route}

    def create_sensor_spawn_command(self, sensor_info, parent_vehicle_name):
        """Configure the blueprint and retain the relative mount for either kind of parent."""
        sensor_type = str(sensor_info.get("type"))
        sensor_name = sensor_info.get("name", "")

        blueprint = self.blueprint_lib.find(sensor_type)

        attributes = rt_lens_attributes(sensor_info) if sensor_type in RT_TYPES else sensor_info
        for key, value in attributes.items():
            if key in ('type', 'name', 'spawn_point'):
                continue
            if not blueprint.has_attribute(key):
                raise ValueError(f"Sensor {sensor_name} ({sensor_type}) has no attribute '{key}'")
            try:
                blueprint.set_attribute(key, str(value))
            except (ValueError, RuntimeError) as exc:
                raise ValueError(f"Sensor {sensor_name} ({sensor_type}): invalid {key}={value!r}") from exc

        return {
            'type': 'sensor',
            'sensor_type': sensor_type,
            'sensor_name': sensor_name,
            'blueprint': blueprint,
            'transform': create_spawn_point(**sensor_info['spawn_point']),
            'parent_vehicle_name': parent_vehicle_name,
            'sensor_info': sensor_info,
        }

    def create_other_vehicle_spawn_commands(self, other_vehicles_info, reserved_transforms=(), seed=None, *, origin=None):
        """Prepare a standalone command list without retaining any sampling state."""
        vehicles = vehicle_population({'other_vehicles': other_vehicles_info})
        rng = random if seed is None else random.Random(seed)
        commands, _ = self._sample_background(
            vehicles, other_vehicles_info.get('spawn_points', ()), reserved_transforms, origin, rng)
        return commands

    def _sample_background(self, vehicles, fixed, reserved_transforms, origin, rng):
        """Draw fixed models before shuffling. Use the remaining order for retries."""
        blueprints = self.blueprint_lib.filter('vehicle.*')

        def command(index, sampled):
            return dict(type='other_vehicle', blueprint=rng.choice(blueprints), spawn_index=index,
                        transform=self.spawn_points[index], use_autopilot=True, random=sampled)

        commands = [command(i, False) for i in fixed]
        count = vehicles.count
        if not count:
            return commands, ()

        if vehicles.radius_m is not None and origin is None:
            raise ValueError('other_vehicles.radius_m requires a capture actor as origin')

        def position(transform):
            point = transform.location
            return point.x, point.y, point.z

        occupied = {position(t) for t in reserved_transforms}
        occupied.update(position(cmd['transform']) for cmd in commands)
        available = []
        for i, point in enumerate(self.spawn_points):
            x, y, z = position(point)
            if (x, y, z) in occupied or not vehicles.contains(x, y, origin):
                continue
            available.append(i)
            occupied.add((x, y, z))
        if count > len(available):
            logger.warning("Requested %d other_vehicles, limiting to %d available spawn points.",
                           count, len(available))
        rng.shuffle(available)
        commands.extend(command(i, True) for i in available[:count])
        return commands, tuple((i, self.spawn_points[i]) for i in available[count:])

    def create_world_node(self):
        world = WorldActor(uid=self.generate_uid(), carla_world=self.world, base_save_dir=self.base_save_dir)
        return Node(world, NodeType.WORLD)

    def create_actor_node(self, cmd, carla_actor=None):
        """Wrap an already spawned vehicle or construct a virtual roadside unit."""
        if cmd['type'] == 'infrastructure':
            actor = Infrastructure(uid=self.generate_uid(), name=cmd['infrastructure_name'],
                                   base_save_dir=self.base_save_dir, transform=cmd['transform'])
            return Node(actor, NodeType.INFRASTRUCTURE)
        if cmd['type'] == 'vehicle':
            actor = Vehicle(uid=self.generate_uid(), name=cmd['vehicle_name'], base_save_dir=self.base_save_dir,
                            carla_actor=carla_actor, route_config=cmd['route_config'])
            return Node(actor, NodeType.VEHICLE)
        if cmd['type'] == 'other_vehicle':
            actor = OtherVehicle(uid=self.generate_uid(), name='', base_save_dir='/tmp', carla_actor=carla_actor)
            return Node(actor, NodeType.OTHER_VEHICLE)
        raise ValueError(f"Unsupported spawn command: {cmd['type']}")

    def create_sensor_object(self, sensor_cmd, carla_sensor, parent_vehicle):
        """Attach the writer for a spawned CARLA sensor to its dataset directory."""
        sensor_type = sensor_cmd['sensor_type']
        if sensor_type not in SENSOR_WRITERS:
            raise AttributeError(f"Unsupported sensor type: {sensor_type}")
        return SENSOR_WRITERS[sensor_type](
            uid=self.generate_uid(),
            name=sensor_cmd['sensor_name'],
            base_save_dir=parent_vehicle.get_save_dir(),
            carla_actor=carla_sensor,
            parent=parent_vehicle,
        )
