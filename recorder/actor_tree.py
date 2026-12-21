"""Own the CARLA actors, their attached writers and the per-frame save barrier."""

import logging
import math
from multiprocessing.dummy import Pool as ThreadPool

import carla

from config.config_manager import with_actor_names
from config.sensor_catalog import MESSAGE_TYPES
from config.traffic import vehicle_population
from recorder.carla_transform import carla_location_to_location
from param import FRAME_TIMEOUT_SECONDS
from recorder.actor_factory import ActorFactory, Node, NodeType

logger = logging.getLogger(__name__)


class ActorTree:
    """Keep the ownership tree and the ordered frame writers in sync."""

    def __init__(self, world: carla.World, config=None, base_save_dir=None):
        self.world = world
        self.config = with_actor_names(config) if config is not None else None
        self.actor_factory = ActorFactory(world, base_save_dir)
        self.root = Node(None)
        self.node_list = []
        self.thread_pool = ThreadPool(processes=4)
        self.spawn_plan = None
        self.spawn_commands = []
        self.vehicle_nodes_map = {}
        self.background_attempts = 0
        self.sensors = []

    def vehicle_counts(self):
        """Count successful vehicle spawn responses represented by live nodes."""
        return {
            'configured': sum(node.get_node_type() == NodeType.VEHICLE for node in self.node_list),
            'background': sum(node.get_node_type() == NodeType.OTHER_VEHICLE for node in self.node_list),
        }

    @property
    def spawn_origin(self):
        """Return a copy of the first configured rig's native CARLA location."""
        if self.spawn_plan is None or self.spawn_plan.origin is None:
            return None
        return carla.Location(self.spawn_plan.origin)

    def background_roster(self):
        """Archive spawn poses before vehicle stabilization or autonomous motion."""
        def start(cmd):
            return carla_location_to_location(cmd['transform'].location).to_dict()

        actors = []
        for index, node in self.vehicle_nodes_map.items():
            cmd = self.spawn_commands[index]
            if cmd['type'] == 'other_vehicle':
                actor = node.get_actor().carla_actor
                actors.append(dict(actor_id=actor.id, blueprint=actor.type_id, start=start(cmd),
                                   spawn_index=cmd['spawn_index'], random=cmd['random']))
        anchor = self.spawn_origin
        origin = carla_location_to_location(anchor).to_dict() if anchor is not None else None
        vehicles = self.spawn_plan.vehicles if self.spawn_plan else vehicle_population(self.config or {})
        return dict(seed=vehicles.seed, origin=origin, radius_m=vehicles.radius_m,
                    attempts=self.background_attempts, actors=actors)

    def begin_sensor_warmup(self, delta, settle_ticks):
        """Use the actual spawned attributes for both warm-up and alignment."""
        self.sensors = [node.get_actor() for node in self.node_list if node.get_node_type() == NodeType.SENSOR]
        self.slow_sensors = []
        for sensor in self.sensors:
            sensor.begin_warmup()
            if sensor.sensor_type in MESSAGE_TYPES:
                continue
            period = round(float(sensor.carla_actor.attributes.get('sensor_tick', 0)) / delta)
            if period > 1:
                self.slow_sensors.append((sensor, period))
                # A sensor may start listening one tick after spawning.
                settle_ticks = max(settle_ticks, period + 1)
        return settle_ticks

    def sensor_queue_peaks(self):
        """Return cumulative per-stream high-water marks since sampling began."""
        return {f"{sensor.parent.name}/{sensor.name}": sensor.queue.peak for sensor in self.sensors}

    def begin_sampling(self, step):
        """Align the first saved tick with measured CARLA callback phases."""
        phases = []
        for sensor, period in self.slow_sensors:
            if step % period:
                raise RuntimeError(f"{sensor.name}: native period {period} cannot align with frame_step={step}")
            phases.append((sensor.warmup_frame(), period))
        first = self.world.get_snapshot().frame + 1
        cycle = math.lcm(*(period for _, period in phases))
        for extra in range(cycle):
            if all((first + extra - frame) % period == 0 for frame, period in phases):
                break
        else:
            raise RuntimeError(f"No common sensor sampling phase for (frame, interval) {phases}")
        for _ in range(extra):
            self.world.tick(seconds=FRAME_TIMEOUT_SECONDS)
        for sensor in self.sensors:
            sensor.begin_sampling(first + extra, step)
        return extra

    def init(self, client, tm_port):
        """Spawn parents before sensors. The caller enables autopilot after stabilization."""
        self.prepare_spawn_commands()
        actor_responses = self.spawn_actors_batch(client, tm_port)
        self.build_actor_nodes(actor_responses)
        sensor_responses = self.spawn_sensors_batch(client, self.vehicle_nodes_map)
        self.build_sensor_nodes(sensor_responses, self.vehicle_nodes_map)

    def prepare_spawn_commands(self):
        """Reserve UID 0 for the world and preflight the full plan before the first RPC batch."""
        self.root = self.actor_factory.create_world_node()
        self.spawn_plan = self.actor_factory.prepare_spawn_commands(self.config)
        # Keep the original plan intact when a collision changes a live command.
        self.spawn_commands = list(self.spawn_plan.commands)
        logger.info("Prepared %d spawn commands", len(self.spawn_commands))

    def spawn_actors_batch(self, client, tm_port):
        """Map real-vehicle batch responses back to plan indices, skipping virtual rigs."""
        batch = []
        indices = []
        self.background_attempts = 0
        for index, cmd in enumerate(self.spawn_commands):
            if cmd['type'] in ('vehicle', 'other_vehicle'):
                indices.append((index, len(batch)))
                batch.append(carla.command.SpawnActor(cmd['blueprint'], cmd['transform']))
                if cmd['type'] == 'other_vehicle':
                    self.background_attempts += 1

        # This tick also occurs for a roadside-only capture.
        responses = client.apply_batch_sync(batch, True)
        return {'all_responses': responses, 'vehicle_cmd_indices': indices}

    def _attach(self, parent, node):
        parent.add_child(node)
        self.node_list.append(node)

    def build_actor_nodes(self, spawn_result):
        """Track every successful sibling for cleanup before reporting spawn failures."""
        responses = spawn_result['all_responses']
        # Publish each success immediately so a failed sibling cannot hide it from the roster.
        nodes = self.vehicle_nodes_map
        failed = []
        retry = []
        for index, batch_index in spawn_result['vehicle_cmd_indices']:
            response = responses[batch_index]
            cmd = self.spawn_commands[index]
            if response.error:
                if cmd['type'] == 'vehicle':
                    failed.append(f"{cmd['vehicle_name'] or cmd['blueprint'].id}: {response.error}")
                elif cmd.get('random'):
                    retry.append(index)
                    logger.warning('Retrying background spawn at map index %d: %s', cmd['spawn_index'], response.error)
                else:
                    logger.warning("Skipping background vehicle at batch index %d: %s", batch_index, response.error)
                continue
            actor = self.world.get_actor(response.actor_id)
            nodes[index] = self.actor_factory.create_actor_node(cmd, actor)
            self._attach(self.root, nodes[index])

        if failed:
            raise RuntimeError("Failed to spawn configured vehicle(s): " + ", ".join(failed))

        # Each fallback index is used at most once. Direct spawn returns the actor without ticking.
        reserve = iter(self.spawn_plan.background_reserve)
        for index in retry:
            cmd = self.spawn_commands[index]
            for point, transform in reserve:
                self.background_attempts += 1
                actor = self.world.try_spawn_actor(cmd['blueprint'], transform)
                if actor is not None:
                    cmd = dict(cmd, transform=transform, spawn_index=point)
                    self.spawn_commands[index] = cmd
                    nodes[index] = self.actor_factory.create_actor_node(cmd, actor)
                    self._attach(self.root, nodes[index])
                    break
            else:
                logger.warning('No unused background spawn point remains for command %d', index)

        # Preserve UID and sensor batch order: vehicles first, then roadside units.
        for index, cmd in enumerate(self.spawn_commands):
            if cmd['type'] == 'infrastructure':
                nodes[index] = self.actor_factory.create_actor_node(cmd)
                self._attach(self.root, nodes[index])
        logger.info("Built %d parent nodes", len(nodes))
        return nodes

    def spawn_sensors_batch(self, client, actor_nodes_map):
        """Vehicle mounts are relative. Virtual mounts need an absolute CARLA pose."""
        batch = []
        mounts = []
        for index, node in actor_nodes_map.items():
            parent = node.get_actor()
            for sensor in self.spawn_commands[index].get('sensors', []):
                actor = parent.get_carla_actor()
                blueprint = sensor['blueprint']
                transform = sensor['transform']
                mounts.append((len(batch), index, sensor, node))
                if actor is None:
                    batch.append(carla.command.SpawnActor(blueprint, parent.sensor_world_transform(transform)))
                else:
                    batch.append(carla.command.SpawnActor(blueprint, transform, actor))

        responses = client.apply_batch_sync(batch, True) if batch else []
        return {'all_responses': responses, 'sensor_info_list': mounts}

    def build_sensor_nodes(self, sensor_result, actor_nodes_map):
        """Attach successful writers and register each custom radio with its own parent."""
        responses = sensor_result['all_responses']
        failed = []
        for batch_index, _, cmd, parent_node in sensor_result['sensor_info_list']:
            response = responses[batch_index]
            parent = parent_node.get_actor()
            if response.error:
                name = cmd['sensor_name'] or cmd['sensor_type']
                failed.append(f"{parent.name}/{name}: {response.error}")
                continue
            actor = self.world.get_actor(response.actor_id)
            sensor = self.actor_factory.create_sensor_object(cmd, actor, parent)
            self._attach(parent_node, Node(sensor, NodeType.SENSOR))
            if cmd['sensor_type'] == 'sensor.other.v2x_custom':
                parent.register_v2x_sensor(sensor)

        if failed:
            raise RuntimeError("Failed to spawn configured sensor(s): " + ", ".join(failed))
        self.node_list.append(self.root)
        logger.info("Actor tree complete: %d total nodes", len(self.node_list))

    def enable_autopilot_batch(self, client, tm_port, vehicle_nodes_map=None):
        """Enable autopilot after stabilization for this tree or an explicit subset."""
        from carla import command

        if vehicle_nodes_map is None:
            vehicle_nodes_map = self.vehicle_nodes_map
        logger.info("Batch enabling autopilot for vehicles...")

        autopilot_batch = []
        autopilot_info = []

        for cmd_idx, vehicle_node in vehicle_nodes_map.items():
            cmd = self.spawn_commands[cmd_idx]

            if cmd.get('actor_info', {}).get('parked'):
                vehicle_node.get_actor().carla_actor.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
            if cmd.get('use_autopilot', False):
                vehicle_actor = vehicle_node.get_actor().carla_actor
                autopilot_batch.append(
                    command.SetAutopilot(vehicle_actor, True, tm_port)
                )
                vehicle_name = cmd.get('vehicle_name', 'other_vehicle')
                autopilot_info.append((vehicle_name, vehicle_actor.id, cmd['type']))

        if not autopilot_batch:
            logger.info("No vehicles need autopilot")
            return 0

        logger.info(f"Enabling autopilot for {len(autopilot_batch)} vehicles...")
        responses = client.apply_batch_sync(autopilot_batch, True)
        if len(responses) != len(autopilot_batch):
            raise RuntimeError(f"Expected {len(autopilot_batch)} autopilot responses, got {len(responses)}")

        # Check results
        success_count = sum(1 for r in responses if not r.error)
        logger.info(f"✓ Enabled autopilot for {success_count}/{len(autopilot_batch)} vehicles")

        # Log failures
        for i, response in enumerate(responses):
            if response.error:
                vehicle_name, actor_id, actor_type = autopilot_info[i]
                message = f"Failed to enable autopilot for {vehicle_name} (ID {actor_id}): {response.error}"
                if actor_type == 'vehicle' or (self.config and self.config.get('other_vehicles')):
                    raise RuntimeError(message)
                logger.warning(message)

        for cmd_idx, vehicle_node in vehicle_nodes_map.items():
            info = self.spawn_commands[cmd_idx].get('actor_info', {})
            if 'tm_speed_kmh' in info:
                client.get_trafficmanager(tm_port).set_desired_speed(
                    vehicle_node.get_actor().carla_actor, float(info['tm_speed_kmh']))
        return success_count

    def close_writer_pool(self):
        """Release the local workers even if CARLA is no longer reachable."""
        if hasattr(self, 'thread_pool'):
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
        """
        Save data from all nodes with complete error handling

        Uses persistent thread pool for efficient parallel processing.

        Args:
            frame_id: Absolute CARLA frame ID (for file naming and synchronization)
            timestamp: Current timestamp

        Returns:
            dict: Collected save information from all actors
                  Format: {actor_name: actor_save_info, ...}

        Raises:
            RuntimeError: If any node fails to save data (strict mode)
        """
        frame_id_list = [frame_id] * len(self.node_list)
        timestamp_list = [timestamp] * len(self.node_list)

        # Use persistent thread pool - no need to create/destroy on each frame
        results = self.thread_pool.starmap(
            self._safe_save_data,
            zip(frame_id_list, timestamp_list, self.node_list)
        )

        # Check for failed nodes
        failed = [r for r in results if not r['success']]
        if failed:
            # Log all failure details
            logger.error(
                f"Frame {frame_id}: {len(failed)}/{len(self.node_list)} nodes failed to save"
            )
            for fail_info in failed:
                logger.error(
                    f"  - Node '{fail_info['node']}' failed: {fail_info['error']}"
                )

            # Strict mode: immediately raise exception to abort recording
            details = ", ".join(f"{result['node']}: {result['error']}" for result in failed)
            raise RuntimeError(f"Data save failed on frame {frame_id}: {details}")

        # Collect save information from all nodes
        actors_info = {}
        for node, result in zip(self.node_list, results):
            if result['success'] and result.get('save_info'):
                save_info = result['save_info']
                actor_name = save_info.get('name')
                if actor_name:
                    # For vehicles with sensors, group sensors under vehicle
                    if save_info['type'] == 'sensor':
                        parent_name = getattr(node.get_actor().parent, 'name', None)
                        if parent_name:
                            if parent_name not in actors_info:
                                actors_info[parent_name] = {
                                    'type': 'vehicle',
                                    'name': parent_name,
                                    'sensors': {}
                                }
                            # Ensure 'sensors' key exists (in case vehicle was added first)
                            if 'sensors' not in actors_info[parent_name]:
                                actors_info[parent_name]['sensors'] = {}
                            actors_info[parent_name]['sensors'][actor_name] = save_info
                        else:
                            # Standalone sensor (no vehicle parent)
                            actors_info[actor_name] = save_info
                    else:
                        # Vehicle or World actor
                        if actor_name in actors_info:
                            # Merge with existing (has sensors)
                            # Preserve existing 'sensors' dict if it exists
                            existing_sensors = actors_info[actor_name].get('sensors', {})
                            actors_info[actor_name].update(save_info)
                            # Restore sensors (in case save_info overwrote it)
                            if existing_sensors:
                                if 'sensors' not in actors_info[actor_name]:
                                    actors_info[actor_name]['sensors'] = existing_sensors
                                else:
                                    # Merge sensors if both exist
                                    actors_info[actor_name]['sensors'].update(existing_sensors)
                        else:
                            actors_info[actor_name] = save_info

        return actors_info

    def _safe_save_data(self, frame_id, timestamp: float, node: Node) -> dict:
        """
        Safe data saving wrapper that catches exceptions and returns results

        Args:
            frame_id: Absolute CARLA frame ID
            timestamp: Timestamp
            node: Node to save

        Returns:
            dict: Contains success status, node name, save_info, and possible error info
        """
        try:
            save_info = node.tick_data_saving(frame_id, timestamp)
            kind = node.get_node_type()
            # Background traffic has no vehicle_status.csv and virtual rigs only
            # write metadata. Every other writer must acknowledge this frame.
            if kind in (NodeType.VEHICLE, NodeType.WORLD, NodeType.SENSOR):
                if (not isinstance(save_info, dict) or save_info.get('type') != kind.name.lower()
                        or save_info.get('name') != node.get_actor().name or not save_info.get('success', True)):
                    raise OSError(f"Missing or failed {kind.name.lower()} write: {save_info}")
                if kind == NodeType.VEHICLE:
                    state = save_info.get('vehicle_state') or {}
                    if state.get('frame') != frame_id or state.get('timestamp') != timestamp:
                        raise OSError("Missing or misaligned vehicle status")
                elif kind == NodeType.WORLD:
                    if save_info.get('file') != f"{frame_id:010d}.pkl":
                        raise OSError("Missing or misaligned world snapshot")
                elif not save_info.get('file') or not save_info.get('pose'):
                    raise OSError("Missing sensor file or pose")
            return {
                'success': True,
                'node': self._get_node_name(node),
                'save_info': save_info
            }
        except Exception as e:
            node_name = self._get_node_name(node)
            logger.exception(f"Node '{node_name}' failed to save data")
            return {
                'success': False,
                'node': node_name,
                'error': str(e),
                'save_info': None
            }

    def _get_node_name(self, node: Node) -> str:
        """
        Get node name safely with error handling.

        Args:
            node: Node to get name from

        Returns:
            str: Node name, or 'unknown' if name cannot be retrieved
        """
        try:
            actor = node.get_actor()
            if actor:
                if node.get_node_type() == NodeType.SENSOR and actor.parent is not None:
                    return f"{actor.parent.name}/{actor.name}"
                return actor.name
        except:
            pass
        return 'unknown'

    def save_data(self, frame_id, timestamp: float, node: Node):
        """
        Save single node data (deprecated).

        This method is deprecated and kept only for backward compatibility.
        Use tick_data_saving() for parallel saving of all nodes.

        Args:
            frame_id: Absolute CARLA frame ID
            timestamp: Simulation timestamp
            node: Node to save data for
        """
        node.tick_data_saving(frame_id, timestamp)

    def print_tree(self):
        logger.info("------ Actor Tree BEGIN ------")
        for node in self.root.get_children():
            logger.info(f"- {node.get_actor().name}")
            for child_node in node.get_children():
                if child_node is not None:
                    logger.info(f"|- {child_node.get_actor().name}")
        logger.info("------ Actor Tree END ------")

    def clear_sensor_queues(self) -> int:
        """
        Clear accumulated sensor data from initialization phase.

        During initialization (spawn, stabilization, autopilot enabling),
        sensors may accumulate data in their queues. This method drains all
        sensor queues to free memory and ensure a clean state before recording
        starts. This prevents old initialization data from being saved as
        part of the recording.

        Process:
            - Iterates through all sensor nodes in the tree
            - Drains each sensor's queue using non-blocking get_nowait()
            - Counts total frames cleared across all sensors

        Returns:
            int: Total number of frames cleared from all sensor queues
        """
        import queue as queue_module

        total_cleared = 0
        for node in self.node_list:
            if node.get_node_type() == NodeType.SENSOR:
                sensor = node._actor  # Get Sensor object
                cleared = 0
                # Drain queue using get_nowait (non-blocking)
                try:
                    while True:
                        sensor.queue.get_nowait()
                        cleared += 1
                except queue_module.Empty:
                    pass  # Queue is now empty

                total_cleared += cleared
                if cleared > 0:
                    logger.debug(f"Cleared {cleared} frames from sensor {sensor.name}")

        return total_cleared
