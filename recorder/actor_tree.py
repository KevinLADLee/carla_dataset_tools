"""Own the CARLA actors, their attached writers and the per-frame save barrier."""

import logging
import math
import queue
from collections import Counter
from multiprocessing.dummy import Pool as ThreadPool

import carla
from carla import command

from config.config_manager import with_actor_names
from config.sensor_catalog import MESSAGE_TYPES
from config.traffic import vehicle_population
from param import FRAME_TIMEOUT_SECONDS
from recorder.actor_factory import WRITERS, ActorFactory, Node, NodeType
from recorder.carla_transform import xyz

logger = logging.getLogger(__name__)


class ActorTree:
    def __init__(self, world: carla.World, config=None, base_save_dir=None):
        self.world = world
        self.config = with_actor_names(config) if config is not None else None
        self.actor_factory = ActorFactory(world, base_save_dir)
        self.root, self.node_list, self.sensors = Node(), [], []
        self.thread_pool = ThreadPool(processes=4)
        self.spawn_plan = None
        self.spawn_commands = []
        self.vehicle_nodes_map = {}
        self.background_attempts = 0

    def vehicle_counts(self):
        counts = Counter(node.get_node_type() for node in self.node_list)
        return dict(
            configured=counts[NodeType.VEHICLE],
            background=counts[NodeType.OTHER_VEHICLE],
        )

    @property
    def spawn_origin(self):
        if (origin := getattr(self.spawn_plan, "origin", None)) is not None:
            return carla.Location(origin)

    def background_roster(self):
        """Archive spawn poses before vehicle stabilization or autonomous motion."""
        actors = []
        for index, node in self.vehicle_nodes_map.items():
            cmd = self.spawn_commands[index]
            if cmd["type"] != "other_vehicle":
                continue
            actor = node.get_actor().carla_actor
            entry = dict(actor_id=actor.id, blueprint=actor.type_id)
            entry["start"] = xyz(cmd["transform"].location)
            entry.update(spawn_index=cmd["spawn_index"], random=cmd["random"])
            actors.append(entry)
        anchor = self.spawn_origin
        if self.spawn_plan:
            vehicles = self.spawn_plan.vehicles
        else:
            vehicles = vehicle_population(self.config or {})
        return dict(
            seed=vehicles.seed,
            origin=xyz(anchor) if anchor is not None else None,
            radius_m=vehicles.radius_m,
            attempts=self.background_attempts,
            actors=actors,
        )

    def _sensor_actors(self):
        for node in self.node_list:
            if node.get_node_type() == NodeType.SENSOR:
                yield node.get_actor()

    def begin_sensor_warmup(self, delta, settle_ticks):
        self.sensors = list(self._sensor_actors())
        self.slow_sensors = []
        for sensor in self.sensors:
            sensor.begin_warmup()
            if sensor.sensor_type in MESSAGE_TYPES:
                continue
            tick = float(sensor.carla_actor.attributes.get("sensor_tick", 0))
            period = round(tick / delta)
            if period > 1:
                self.slow_sensors.append((sensor, period))
                # A sensor may start listening one tick after spawning.
                settle_ticks = max(settle_ticks, period + 1)
        return settle_ticks

    def sensor_queue_peaks(self):
        return {
            f"{sensor.parent.name}/{sensor.name}": sensor.queue.peak
            for sensor in self.sensors
        }

    def begin_sampling(self, step):
        """Align the first saved tick with measured CARLA callback phases."""
        phases = []
        for sensor, period in self.slow_sensors:
            if step % period:
                raise RuntimeError(
                    f"{sensor.name}: native period {period} cannot align with frame_step={step}"
                )
            phases.append((sensor.warmup_frame(), period))
        first = self.world.get_snapshot().frame + 1
        cycle = math.lcm(*(period for _, period in phases))
        for extra in range(cycle):
            if all((first + extra - frame) % period == 0 for frame, period in phases):
                break
        else:
            raise RuntimeError(
                f"No common sensor sampling phase for (frame, interval) {phases}"
            )
        for _ in range(extra):
            self.world.tick(seconds=FRAME_TIMEOUT_SECONDS)
        for sensor in self.sensors:
            sensor.begin_sampling(first + extra, step)
        return extra

    def init(self, client, tm_port):
        """Spawn parents before sensors. The caller enables autopilot after stabilization."""
        self.prepare_spawn_commands()
        self.build_actor_nodes(self.spawn_actors_batch(client, tm_port))
        nodes = self.vehicle_nodes_map
        self.build_sensor_nodes(self.spawn_sensors_batch(client, nodes), nodes)

    def prepare_spawn_commands(self):
        """Reserve UID 0 for the world and preflight the full plan before the first RPC batch."""
        self.root = self.actor_factory.create_world_node()
        self.spawn_plan = self.actor_factory.prepare_spawn_commands(self.config)
        # Keep the original plan intact when a collision changes a live command.
        self.spawn_commands = list(self.spawn_plan.commands)
        logger.info("Prepared %d spawn commands", len(self.spawn_commands))

    def spawn_actors_batch(self, client, tm_port):
        batch, indices, self.background_attempts = [], [], 0
        for index, cmd in enumerate(self.spawn_commands):
            if cmd["type"] in ("vehicle", "other_vehicle"):
                indices.append((index, len(batch)))
                batch.append(command.SpawnActor(cmd["blueprint"], cmd["transform"]))
                if cmd["type"] == "other_vehicle":
                    self.background_attempts += 1
        # This tick also occurs for a roadside-only capture.
        responses = client.apply_batch_sync(batch, True)
        return dict(all_responses=responses, vehicle_cmd_indices=indices)

    def _attach(self, parent, node):
        parent.add_child(node)
        self.node_list.append(node)

    def build_actor_nodes(self, spawn_result):
        """Track every successful sibling for cleanup before reporting spawn failures."""
        nodes = self.vehicle_nodes_map

        def attach(index, actor=None):
            cmd = self.spawn_commands[index]
            nodes[index] = self.actor_factory.create_actor_node(cmd, actor)
            self._attach(self.root, nodes[index])

        failed, retry = [], []
        for index, batch_index in spawn_result["vehicle_cmd_indices"]:
            response = spawn_result["all_responses"][batch_index]
            cmd = self.spawn_commands[index]
            if not response.error:
                attach(index, self.world.get_actor(response.actor_id))
            elif cmd["type"] == "vehicle":
                name = cmd["vehicle_name"] or cmd["blueprint"].id
                failed.append(f"{name}: {response.error}")
            else:
                action = "Skipping"
                if cmd.get("random"):
                    action = "Retrying"
                    retry.append(index)
                point = cmd.get("spawn_index", batch_index)
                logger.warning(
                    f"{action} background spawn at {point}: {response.error}"
                )
        if failed:
            raise RuntimeError(
                f"Failed to spawn configured vehicle(s): {', '.join(failed)}"
            )
        # Each fallback index is used at most once. Direct spawn returns the actor without ticking.
        reserve = iter(self.spawn_plan.background_reserve)
        for index in retry:
            cmd = self.spawn_commands[index]
            for point, transform in reserve:
                self.background_attempts += 1
                actor = self.world.try_spawn_actor(cmd["blueprint"], transform)
                if actor is not None:
                    self.spawn_commands[index] = dict(
                        cmd, transform=transform, spawn_index=point
                    )
                    attach(index, actor)
                    break
            else:
                logger.warning(
                    "No unused background spawn point remains for command %d", index
                )
        # Preserve UID and sensor batch order: vehicles first, then roadside units.
        for index, cmd in enumerate(self.spawn_commands):
            if cmd["type"] == "infrastructure":
                attach(index)
        logger.info("Built %d parent nodes", len(nodes))
        return nodes

    def spawn_sensors_batch(self, client, actor_nodes_map):
        """Vehicle mounts are relative. Virtual mounts need an absolute CARLA pose."""
        batch, mounts = [], []
        for index, node in actor_nodes_map.items():
            parent = node.get_actor()
            for sensor in self.spawn_commands[index].get("sensors", []):
                actor, transform = parent.get_carla_actor(), sensor["transform"]
                mounts.append((len(batch), index, sensor, node))
                mount = (transform, actor)
                if actor is None:
                    mount = (parent.sensor_world_transform(transform),)
                batch.append(command.SpawnActor(sensor["blueprint"], *mount))
        responses = client.apply_batch_sync(batch, True) if batch else []
        return dict(all_responses=responses, sensor_info_list=mounts)

    def build_sensor_nodes(self, sensor_result, actor_nodes_map):
        responses, failed = sensor_result["all_responses"], []
        for batch_index, _, cmd, parent_node in sensor_result["sensor_info_list"]:
            response, parent = responses[batch_index], parent_node.get_actor()
            if response.error:
                name = cmd["sensor_name"] or cmd["sensor_type"]
                failed.append(f"{parent.name}/{name}: {response.error}")
                continue
            actor = self.world.get_actor(response.actor_id)
            sensor = self.actor_factory.create_sensor_object(cmd, actor, parent)
            self._attach(parent_node, Node(sensor, NodeType.SENSOR))
            if cmd["sensor_type"] == "sensor.other.v2x_custom":
                parent.register_v2x_sensor(sensor)
        if failed:
            raise RuntimeError(
                "Failed to spawn configured sensor(s): " + ", ".join(failed)
            )
        self.node_list.append(self.root)
        logger.info("Actor tree complete: %d total nodes", len(self.node_list))

    def enable_autopilot_batch(self, client, tm_port, vehicle_nodes_map=None):
        if vehicle_nodes_map is None:
            vehicle_nodes_map = self.vehicle_nodes_map
        batch, targets, speeds = [], [], []
        for index, node in vehicle_nodes_map.items():
            cmd = self.spawn_commands[index]
            info = cmd.get("actor_info", {})
            if cmd.get("type") == "infrastructure":
                continue
            actor = node.get_actor().carla_actor
            if info.get("parked"):
                actor.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
            if cmd.get("use_autopilot"):
                batch.append(command.SetAutopilot(actor, True, tm_port))
                targets.append((cmd, actor.id))
            if "tm_speed_kmh" in info:
                speeds.append((actor, info["tm_speed_kmh"]))
        if not batch:
            logger.info("No vehicles need autopilot")
            return 0
        responses = client.apply_batch_sync(batch, True)
        if len(responses) != len(batch):
            raise RuntimeError(
                f"Expected {len(batch)} autopilot responses, got {len(responses)}"
            )
        failures = 0
        requested = (self.config or {}).get("other_vehicles")
        for response, (cmd, actor_id) in zip(responses, targets):
            if not response.error:
                continue
            failures += 1
            name = cmd.get("vehicle_name", "other_vehicle")
            message = f"Failed to enable autopilot for {name} (ID {actor_id}): {response.error}"
            if cmd["type"] == "vehicle" or requested:
                raise RuntimeError(message)
            logger.warning(message)
        # Traffic Manager must own the vehicle before accepting a speed request.
        if speeds:
            tm = client.get_trafficmanager(tm_port)
            for actor, speed in speeds:
                tm.set_desired_speed(actor, float(speed))
        enabled = len(batch) - failures
        logger.info("Enabled autopilot for %d/%d vehicles", enabled, len(batch))
        return enabled

    def close_writer_pool(self):
        if hasattr(self, "thread_pool"):
            logger.info("Closing thread pool...")
            self.thread_pool.close()
            self.thread_pool.join()
            logger.info("Thread pool closed successfully")

    def destroy(self):
        self.close_writer_pool()
        self.root.destroy()

    def add_node(self, node):
        self.root.add_child(node)

    def tick_controller(self):
        for node in self.root.get_children():
            node.tick_controller()

    def tick_data_saving(self, frame_id, timestamp: float):
        """Wait for all parallel writers. Only return grouped observations for a complete frame."""
        tasks = ((frame_id, timestamp, node) for node in self.node_list)
        results = self.thread_pool.starmap(self._safe_save_data, tasks)
        failures = [result for result in results if isinstance(result, str)]
        if failures:
            details = ", ".join(failures)
            raise RuntimeError(f"Data save failed on frame {frame_id}: {details}")
        actors = {}
        for node, info in zip(self.node_list, results):
            if not info or not (name := info.get("name")):
                continue
            if info["type"] == "sensor":
                parent = getattr(node.get_actor().parent, "name", None)
                if not parent:
                    actors[name] = info
                    continue
                rig = actors.setdefault(parent, {"type": "vehicle", "name": parent})
                rig.setdefault("sensors", {})[name] = info
                continue
            # A sensor may precede its rig. Preserve its observation on merge.
            rig = actors.setdefault(name, {})
            if "sensors" in info and "sensors" in rig:
                info = dict(info, sensors=info["sensors"] | rig["sensors"])
            rig.update(info)
        return actors

    def _safe_save_data(
        self, frame_id, timestamp: float, node: Node
    ) -> dict | str | None:
        """Return a writer result or an attributed error. Every sibling must finish."""
        try:
            info = node.tick_data_saving(frame_id, timestamp)
            kind = node.get_node_type()
            if kind not in WRITERS:
                return info
            expected = kind.name.lower()
            if (
                not isinstance(info, dict)
                or not info.get("success", True)
                or info.get("type") != expected
                or info.get("name") != node.get_actor().name
            ):
                raise OSError(f"Missing or failed {expected} write: {info}")
            if kind == NodeType.VEHICLE:
                state = info.get("vehicle_state") or {}
                clock = state.get("frame"), state.get("timestamp")
                if clock != (frame_id, timestamp):
                    raise OSError("Missing or misaligned vehicle status")
            elif kind == NodeType.WORLD:
                if info.get("file") != f"{frame_id:010d}.pkl":
                    raise OSError("Missing or misaligned world snapshot")
            elif not info.get("file") or not info.get("pose"):
                raise OSError("Missing sensor file or pose")
            return info
        except Exception as exc:
            actor = node.get_actor()
            name = getattr(actor, "name", "unknown")
            parent = getattr(actor, "parent", None)
            if node.get_node_type() == NodeType.SENSOR and parent is not None:
                name = f"{getattr(parent, 'name', 'unknown')}/{name}"
            logger.exception("Node %r failed to save data", name)
            return f"{name}: {exc}"

    def save_data(self, frame_id, timestamp: float, node: Node):
        """Deprecated single-writer API. Use tick_data_saving for the parallel barrier."""
        node.tick_data_saving(frame_id, timestamp)

    def print_tree(self):
        logger.info("------ Actor Tree BEGIN ------")
        for node in self.root.get_children():
            logger.info(f"- {node.get_actor().name}")
            for child in node.get_children():
                if child is not None:
                    logger.info(f"|- {child.get_actor().name}")
        logger.info("------ Actor Tree END ------")

    def clear_sensor_queues(self) -> int:
        total = 0
        for sensor in self._sensor_actors():
            cleared = 0
            try:
                while True:
                    sensor.queue.get_nowait()
                    cleared += 1
            except queue.Empty:
                total += cleared
            if cleared:
                logger.debug(f"Cleared {cleared} frames from sensor {sensor.name}")
        return total
