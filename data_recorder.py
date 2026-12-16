import argparse
import hashlib
import logging
import os
import signal
import subprocess
import time
from contextlib import ExitStack
from itertools import count
from pathlib import Path

import carla
import yaml

from param import FRAME_TIMEOUT_SECONDS, RAW_DATA_PATH, ROOT_PATH
from config.config_manager import ConfigManager, ConfigValidationError, traffic_seed
from recorder.actor_tree import ActorTree
from recorder.index_manager import IndexManager
from recorder.pedestrians import Crossings
from recorder.render_server import launch
from recorder.visibility_reference import VisibilityReference
from core.transform import Transform, Location, Rotation
from core.transform import transform_to_carla_transform
from core.logger import configure_global_logging, get_logger
from core.index_checkpoint import recording_lock


RPC_TIMEOUT_SECONDS = 10.0
MAP_LOAD_TIMEOUT_SECONDS = 120.0


class DataRecorder:
    def __init__(self, args):
        self.host = args.host
        self.port = args.port
        self.launch_server = getattr(args, "launch_server", None)
        self.carla_client = None if self.launch_server else carla.Client(self.host, self.port)
        if self.carla_client is not None:
            self.carla_client.set_timeout(RPC_TIMEOUT_SECONDS)

        # Delay initialization until setting_world_and_actors
        # to ensure correct initialization order
        self.world = None
        self.tm = None
        self.debug_helper = None
        self.actor_tree = None
        self._cleanup = ExitStack()
        self._remote_cleanup = ExitStack()

        self.record_name = None
        self.base_save_dir = None
        # The simulator opens its log from a different working directory.
        output_root = getattr(args, "output_root", None)
        self.output_root = Path(output_root).resolve() if output_root else None
        self.visibility_probes = getattr(args, "visibility_probes", None)
        self.config = None
        self.index_manager = None  # Will be initialized after config is loaded
        self.frame_total = -1
        self.frame_step = 1
        self.interrupted = None
        self.background_vehicles = {}
        self.vehicles = {}
        self.logger = get_logger(__name__)

        # Setup signal handler
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _signal_handler(self, signum, frame):
        """Finish the active tick and persist partial indices on terminal or service shutdown."""
        self.interrupted = signal.Signals(signum).name
        self.logger.info("Received %s, preparing graceful shutdown", self.interrupted)

    def destroy(self):
        self._cleanup.close()

    def _check_server_for_cleanup(self):
        """Avoid a full render timeout per actor after a failed simulation RPC."""
        if self.world is None:
            return
        self.carla_client.set_timeout(2.0)
        try:
            self.carla_client.get_server_version()
        except (OSError, RuntimeError):
            self.logger.warning("CARLA RPC unavailable. Closing local resources without further world calls.")
            self._remote_cleanup.pop_all()
            if self.actor_tree is not None:
                self.actor_tree.close_writer_pool()
        else:
            self.carla_client.set_timeout(FRAME_TIMEOUT_SECONDS)

    def _map_rpc(self, method, *args):
        # Loading a packaged city such as Town12 can take much longer than a tick.
        self.carla_client.set_timeout(MAP_LOAD_TIMEOUT_SECONDS)
        try:
            return method(*args)
        finally:
            self.carla_client.set_timeout(RPC_TIMEOUT_SECONDS)

    def set_traffic_light_time(self, traffic_light_setting):
        actor_list = self.world.get_actors()
        for actor in actor_list:
            if isinstance(actor, carla.TrafficLight):
                actor.set_red_time(traffic_light_setting["red_time"])
                actor.set_green_time(traffic_light_setting["green_time"])
                actor.set_yellow_time(traffic_light_setting["yellow_time"])

    def setting_world_and_actors(self, config):
        """
        Initialize world and actors following CARLA official patterns
        Reference: CARLA PythonAPI/util/config.py (official implementation)

        NOTE: We do NOT use reload_world(False) as it causes segfaults on large maps.
        Instead, we follow the official pattern: load_world → get_world → apply_settings

        Args:
            config: Configuration dictionary from ConfigManager
        """
        # ============================================================
        # Phase 1: Load Map
        # ============================================================
        self.logger.info("=" * 60)
        self.logger.info("Phase 1: Loading map...")
        self.logger.info("=" * 60)

        map_name = config['recording']['map']
        self.logger.info(f"Loading map: {map_name}")
        available = self.carla_client.get_available_maps()
        if map_name not in available:
            raise ConfigValidationError(f"recording.map: {map_name!r} is unavailable on this server. Installed: {sorted(available)}")
        self._map_rpc(self.carla_client.load_world, map_name)
        self._remote_cleanup.callback(self._map_rpc, self.carla_client.reload_world)

        time.sleep(2.0)  # Wait for map to load

        # Re-get world object after loading
        self.world = self.carla_client.get_world()
        self.debug_helper = self.world.debug  # Initialize debug helper
        self.logger.info("✓ Map loaded")

        # ============================================================
        # Phase 2: Configure Synchronous Mode
        # ============================================================
        self.logger.info("=" * 60)
        self.logger.info("Phase 2: Configuring synchronous mode...")
        self.logger.info("=" * 60)

        settings = self.world.get_settings()
        settings.synchronous_mode = config['world_settings']['synchronous_mode']
        settings.no_rendering_mode = False
        settings.fixed_delta_seconds = config['world_settings']['fixed_delta_seconds']
        settings.substepping = config['world_settings']['substepping']
        settings.max_substep_delta_time = config['world_settings']['max_substep_delta_time']
        settings.max_substeps = config['world_settings']['max_substeps']

        # Check fixed_delta_seconds must <= max_substep_delta_time * max_substeps
        if (settings.fixed_delta_seconds > 0.1):
            self.logger.error(
                "Warning: fixed_delta_seconds is set to a high value (>0.1s), "
                "which may lead to unstable simulation behavior."
            )
            raise ValueError("fixed_delta_seconds > 0.1s is not allowed.")
        if (settings.substepping and settings.fixed_delta_seconds >
                settings.max_substep_delta_time * settings.max_substeps):
            error_msg = (
                f"Invalid world settings: fixed_delta_seconds "
                f"({settings.fixed_delta_seconds}) > "
                f"max_substep_delta_time ({settings.max_substep_delta_time}) * "
                f"max_substeps ({settings.max_substeps})"
            )
            self.logger.error(error_msg)
            raise ValueError(error_msg)

        self.logger.info(f"  Synchronous mode: {settings.synchronous_mode}")
        self.logger.info(f"  Fixed delta seconds: {settings.fixed_delta_seconds}")
        self.logger.info(f"  Substepping: {settings.substepping}")
        self.logger.info(f"  Max substep delta time: {settings.max_substep_delta_time}")
        self.logger.info(f"  Max substeps: {settings.max_substeps}")

        # get_settings() returns a copy. Keep the loaded episode's defaults so
        # even an interrupted settings RPC cannot leave the server awaiting ticks.
        # Batch actor creation can also tick and wait for a full GPU render.
        self.carla_client.set_timeout(FRAME_TIMEOUT_SECONDS)
        self._remote_cleanup.callback(self.carla_client.set_timeout, RPC_TIMEOUT_SECONDS)
        self._remote_cleanup.callback(self.world.apply_settings, self.world.get_settings())
        self.world.apply_settings(settings)
        self.logger.info("✓ World settings applied")

        # ============================================================
        # Phase 3: Configure Traffic Manager
        # ============================================================
        self.logger.info("=" * 60)
        self.logger.info("Phase 3: Configuring Traffic Manager...")
        self.logger.info("=" * 60)

        # Get TM after world is in synchronous mode (CARLA official requirement)
        self.tm = self.carla_client.get_trafficmanager(self.port + 3 if self.launch_server else 8000)
        tm_port = self.tm.get_port()
        self.logger.info(f"  TM port: {tm_port}")

        self._remote_cleanup.callback(self.tm.set_synchronous_mode, False)
        self.tm.set_synchronous_mode(settings.synchronous_mode)
        self.tm.set_global_distance_to_leading_vehicle(2.5)

        # Official recommended parameters
        self.tm.global_percentage_speed_difference(30.0)  # 30% speed variation
        seed = traffic_seed(config)
        self.tm.set_random_device_seed(seed)

        self.logger.info(f"  ✓ TM synchronous mode: {settings.synchronous_mode}")
        self.logger.info("  ✓ Global distance: 2.5m")
        self.logger.info("  ✓ Global speed difference: 30.0%")
        self.logger.info("  ✓ Traffic Manager seed: %s", seed)
        self.logger.info("  ✓ Hybrid physics: False (full simulation)")

        # ============================================================
        # Phase 4: Set Weather and Spectator
        # ============================================================
        self.logger.info("=" * 60)
        self.logger.info("Phase 4: Setting weather and spectator...")
        self.logger.info("=" * 60)

        if 'weather' in config['recording'] and config['recording']['weather']:
            weather_preset = config['recording']['weather']
            try:
                weather = getattr(carla.WeatherParameters, weather_preset)
                self.world.set_weather(weather)
                self.logger.info(f"✓ Weather set to: {weather_preset}")
            except AttributeError as exc:
                raise ConfigValidationError(f"recording.weather: preset {weather_preset!r} is unavailable") from exc

        if 'spectator' in config and config['spectator'] is not None:
            pose = config['spectator']
            spectator = self.world.get_spectator()
            spectator_transform = Transform(
                Location(pose['x'], pose['y'], pose['z']),
                Rotation(roll=pose.get('roll', 0.0),
                        pitch=pose.get('pitch', 0.0),
                        yaw=pose.get('yaw', 0.0))
            )
            spectator.set_transform(transform_to_carla_transform(spectator_transform))
            self.logger.info("✓ Spectator position set")

        # ============================================================
        # Phase 5: Configure Traffic Lights
        # ============================================================
        self.logger.info("=" * 60)
        self.logger.info("Phase 5: Configuring traffic lights...")
        self.logger.info("=" * 60)

        traffic_light_settings = config.get('traffic_lights', {})
        self.set_traffic_light_time(traffic_light_settings)
        self.logger.info("✓ Traffic lights configured")

        # ============================================================
        # Phase 6: Batch Spawn Actors (WITHOUT autopilot)
        # ============================================================
        self.logger.info("=" * 60)
        self.logger.info("Phase 6: Spawning actors (batch mode)...")
        self.logger.info("=" * 60)

        # Initialize ActorTree (spawn vehicles and sensors, autopilot not enabled yet)
        self.actor_tree = ActorTree(self.world, config, self.base_save_dir)
        self._remote_cleanup.callback(self.actor_tree.destroy)
        try:
            self.actor_tree.init(self.carla_client, tm_port)
        finally:
            counts = self.actor_tree.vehicle_counts()
            self.background_vehicles['spawned'] = counts['background']
            self.vehicles['spawned'] = counts['configured']
            self.logger.info("Vehicle spawns (actual/requested): configured %s/%s, background %s/%s",
                             self.vehicles['spawned'], self.vehicles['requested'],
                             self.background_vehicles['spawned'], self.background_vehicles['requested'])
        self.index_manager.publish_run(vehicles=self.vehicles, background_vehicles=self.background_vehicles)
        if self.require_background and self.background_vehicles['spawned'] != self.background_vehicles['requested']:
            raise RuntimeError(f"other_vehicles: requested {self.background_vehicles['requested']}, "
                               f"spawned {self.background_vehicles['spawned']}")
        self.logger.info("✓ All actors spawned (autopilot not enabled yet)")

        # ============================================================
        # Phase 7: Vehicle Stabilization (wait for vehicles to settle)
        # ============================================================
        self.logger.info("=" * 60)
        self.logger.info("Phase 7: Vehicle stabilization...")
        self.logger.info("=" * 60)

        # Get stabilization config
        stabilization_config = config.get('world_settings', {}).get('vehicle_stabilization', {})
        init_tick_num = self.actor_tree.begin_sensor_warmup(
            settings.fixed_delta_seconds, stabilization_config.get('init_tick_num', 5))

        self.logger.info(f"Ticking {init_tick_num} times for vehicles to settle on ground...")
        for i in range(init_tick_num):
            self.world.tick(seconds=FRAME_TIMEOUT_SECONDS)
            if (i + 1) % 2 == 0 or (i + 1) == init_tick_num:  # Log every 2 ticks and last tick
                self.logger.info(f"  Stabilization tick {i + 1}/{init_tick_num}")

        self.logger.info(f"✓ Stabilization complete after {init_tick_num} ticks")

        # ============================================================
        # Phase 8: Enable Autopilot (after stabilization)
        # ============================================================
        self.logger.info("=" * 60)
        self.logger.info("Phase 8: Enabling autopilot...")
        self.logger.info("=" * 60)

        # Enable autopilot for all vehicles
        autopilot_count = self.actor_tree.enable_autopilot_batch(
            self.carla_client,
            tm_port,
            self.actor_tree.vehicle_nodes_map
        )
        self.logger.info(f"✓ Autopilot enabled for {autopilot_count} vehicles")
        if config.get('pedestrians'):
            self.crossings = Crossings(self.world, config['pedestrians'], self.base_save_dir,
                                       self._cleanup, actor_cleanup=self._remote_cleanup)
            try:
                self.crossings.spawn()
            finally:
                self.index_manager.publish_run(pedestrians=self.crossings.metadata)

        # ============================================================
        # Phase 9: Ready to Record
        # ============================================================
        self.logger.info("=" * 60)
        self.logger.info("Phase 9: Ready to record data...")
        self.logger.info("=" * 60)
        self.logger.info("✓ Initialization complete, starting main recording loop")

        # ============================================================
        # Phase 10: Set Recording Parameters
        # ============================================================
        self.frame_total = config['recording']['frame_total']
        self.frame_step = config['recording']['frame_step']
        self.config = config

        self.logger.info("=" * 60)
        self.logger.info("Initialization Complete")
        self.logger.info("=" * 60)
        self.logger.info(f"  Recording directory: {self.base_save_dir}")
        self.logger.info(f"  Target frames: {self.frame_total}")
        self.logger.info(f"  Frame step: {self.frame_step}")
        self.logger.info(f"  Actors: {len(self.actor_tree.node_list)} nodes")
        self.logger.info("=" * 60)

    def _prepare_output(self, config, source_bytes, config_source, lock_stack=None):
        # Reserve a fresh directory even for concurrent starts in the same minute.
        timestamp = time.strftime("%Y_%m%d_%H%M")
        for attempt in count():
            name = timestamp if attempt == 0 else f"{timestamp}_{attempt}"
            directory = os.path.join(getattr(self, "output_root", None) or RAW_DATA_PATH, f"record_{name}")
            try:
                os.makedirs(directory)
            except FileExistsError:
                continue
            self.record_name = name
            self.base_save_dir = directory
            break

        if lock_stack is not None:
            lock_stack.enter_context(recording_lock(directory))
        if source_bytes is None:
            source_bytes = yaml.safe_dump(config, sort_keys=False).encode('utf-8')
        config_hash = hashlib.sha256(source_bytes).hexdigest()
        (Path(self.base_save_dir) / 'capture.yaml').write_bytes(source_bytes)
        route_archive = {}
        if any('route' in actor for actor in config.get('actors', [])):
            # Retain the exact request as well as replayable waypoints if a
            # route came from a separate file which may later move or change.
            request = yaml.safe_load(source_bytes)
            if any('from_file' in actor.get('route', {}) for actor in request['actors']):
                resolved = yaml.safe_dump(config, sort_keys=False).encode('utf-8')
                (Path(self.base_save_dir) / 'capture.resolved.yaml').write_bytes(resolved)
                route_archive = dict(resolved_config_file='capture.resolved.yaml',
                                     resolved_config_sha256=hashlib.sha256(resolved).hexdigest())
        self.index_manager = IndexManager(base_save_dir=self.base_save_dir, config=config)
        commit = None
        dirty = None
        try:
            git_options = dict(cwd=ROOT_PATH, capture_output=True, text=True, check=True, timeout=3)
            commit = subprocess.run(['git', 'rev-parse', 'HEAD'], **git_options).stdout.strip()
            dirty = bool(subprocess.run(['git', 'status', '--porcelain'], **git_options).stdout)
        except (OSError, subprocess.SubprocessError):
            self.logger.warning("Git revision or worktree status unavailable for %s", ROOT_PATH)
        background = config.get('other_vehicles', {})
        self.background_vehicles = {
            'requested': background.get('count', 0) + len(background.get('spawn_points', [])),
            'spawned': 0,
        }
        self.vehicles = {
            'requested': sum(a['type'].startswith('vehicle.') for a in config.get('actors', [])),
            'spawned': 0,
        }
        self.index_manager.publish_run(
            run_id=Path(self.base_save_dir).name, status='running', failure_reason=None,
            config_file='capture.yaml', config_sha256=config_hash, config_source=config_source,
            config_overrides={'recording.map': config['recording']['map']}
            if config_source == 'profile' and 'CARLA_MAP' in os.environ else {},
            tool_commit=commit, tool_worktree_dirty=dirty, client_version=None, server_version=None,
            renderer={'mode': self.launch_server or 'external'},
            traffic_seed=traffic_seed(config),
            requested_world_steps=config['recording']['frame_total'], frame_step=config['recording']['frame_step'],
            vehicles=self.vehicles, background_vehicles=self.background_vehicles,
            **route_archive,
        )

    def start_record(self, config, *, source_bytes=None, config_source='in_memory'):
        """Record one run, preserving the source file and outcome even when preflight fails."""
        if config_source in ('file', 'profile') and source_bytes is None:
            raise ValueError("A file-based recording requires the validated configuration source bytes")
        self.interrupted = None
        self.index_manager = None
        self.actor_tree = None
        self.world = None
        self.base_save_dir = None
        self.require_background = config_source == 'file'
        self.crossings = None
        complete_groups = 0
        finalizing = False
        lock_stack = ExitStack()
        try:
            self._prepare_output(config, source_bytes, config_source, lock_stack)
            self.logger.info("Recording manifest: %s", Path(self.base_save_dir) / "dataset_info.json")
            if self.launch_server:
                renderer = self._cleanup.enter_context(launch(self.base_save_dir, self.host, self.port, self.launch_server))
                self.index_manager.publish_run(renderer=renderer)
                self.carla_client = carla.Client(self.host, self.port)
                self.carla_client.set_timeout(RPC_TIMEOUT_SECONDS)
            client_version = self.carla_client.get_client_version()
            self.index_manager.publish_run(client_version=client_version)
            server_version = self.carla_client.get_server_version()
            self.index_manager.publish_run(server_version=server_version)
            if client_version != '1.0' or server_version != '1.0':
                raise ConfigValidationError(f"CARLA 1.0 required, client={client_version}, server={server_version}")
            self._cleanup.callback(self._remote_cleanup.close)
            self.setting_world_and_actors(config)
            self.index_manager.queue_peaks = self.actor_tree.sensor_queue_peaks
            extra = self.actor_tree.begin_sampling(self.frame_step)
            if extra:
                self.logger.info("Aligned sensor callback phases with %s additional warm-up ticks", extra)
            reference = None
            if self.visibility_probes:
                reference = VisibilityReference(self.actor_tree, self.crossings, self.visibility_probes,
                                                self.base_save_dir, self._cleanup)
                self.index_manager.publish_run(visibility_reference='visibility_rays.jsonl',
                                               visibility_probes=self.visibility_probes)
            self.logger.info(f"Recording to folder: {self.base_save_dir}")
            carla_logfile = f"{self.base_save_dir}/carla_raw_record.log"
            self.logger.info(f"Start recording to {carla_logfile}")
            self.carla_client.start_recorder(carla_logfile)
            self._remote_cleanup.callback(self.carla_client.stop_recorder)

            total_frame_count = 0  # Count from initialization complete
            while True:
                self.logger.info("="*50)
                # Tick Control
                self.actor_tree.tick_controller()

                # Tick World
                tick_s = time.monotonic()
                frame_id = self.world.tick(seconds=FRAME_TIMEOUT_SECONDS)
                world_snapshot = self.world.get_snapshot()
                if world_snapshot.frame != frame_id:
                    raise RuntimeError(f"Requested tick {frame_id}, received world snapshot {world_snapshot.frame}. "
                                       "Verify that this recorder is the only tick driver.")
                timestamp = world_snapshot.timestamp.elapsed_seconds
                if self.crossings is not None and total_frame_count % self.frame_step:
                    self.crossings.observe(world_snapshot, save=False)
                tick_cost = time.monotonic() - tick_s

                self.logger.info(
                    f"World Tick -> FrameID: {frame_id}, "
                    f"Recorded Frames: {total_frame_count}, "
                    f"Timestamp: {timestamp:.3f}s, Cost: {tick_cost:.3f}s"
                )

                # Save data to disk
                if total_frame_count % self.frame_step == 0:
                    save_s = time.monotonic()
                    try:
                        # Use absolute frame_id (matching dev branch behavior)
                        actors_info = self.actor_tree.tick_data_saving(
                            frame_id, timestamp
                        )
                        if self.crossings is not None:
                            self.crossings.observe(world_snapshot, save=True)
                        if reference is not None:
                            reference.observe(world_snapshot)

                        # Collect frame information for indexing
                        self.index_manager.collect_frame_info(
                            frame_id, timestamp, actors_info
                        )

                        complete_groups += 1
                        save_cost = time.monotonic() - save_s
                        self.logger.info(f"Data saved (frame {frame_id}), cost {save_cost:.6f}s")
                    except (RuntimeError, TimeoutError) as e:
                        # Data save failed or timeout - strict mode: abort immediately
                        self.logger.error(
                            f"Data save failed, aborting recording: {e}"
                        )
                        raise

                # Check for user interrupt
                if self.interrupted:
                    raise InterruptedError(f"Recording interrupted by {self.interrupted}")

                total_frame_count += 1
                if total_frame_count >= self.frame_total:
                    self.logger.info(
                        f"Reached target frame count: {self.frame_total}, finishing..."
                    )
                    time.sleep(2.0)
                    break

            finalizing = True
            self.index_manager.finalize()
            self.destroy()
            if self.interrupted:
                raise InterruptedError(f"Recording interrupted by {self.interrupted}")
            self.index_manager.publish_run(status='complete', vehicles=self.vehicles,
                                           background_vehicles=self.background_vehicles)
        except BaseException as exc:
            # Publish completed work locally before any potentially blocking RPC.
            if self.index_manager is not None:
                if not finalizing:
                    try:
                        self.index_manager.finalize()
                    except Exception:
                        self.logger.exception("Could not commit final segment during failure handling")
                try:
                    result = self.index_manager.publish_run(
                        status='partial' if complete_groups else 'failed',
                        failure_reason=str(exc) or type(exc).__name__,
                        vehicles=self.vehicles, background_vehicles=self.background_vehicles,
                    )
                    self.logger.error("Recording %s %s: %s (last complete frame: %s)",
                                      self.base_save_dir, result['status'], result['failure_reason'],
                                      result['last_complete_frame'])
                except Exception:
                    self.logger.exception("Failed to publish recording failure in %s", self.base_save_dir)
            try:
                if not finalizing and isinstance(exc, (RuntimeError, TimeoutError, ConnectionError)):
                    self._check_server_for_cleanup()
            except Exception:
                self.logger.exception("Could not check server availability during cleanup")
            try:
                self.destroy()
            except Exception:
                self.logger.exception("Cleanup also failed while aborting the recording")
            raise
        finally:
            lock_stack.close()
        self.logger.info("Recording session ended.")


def main():
    argparser = argparse.ArgumentParser(description=__doc__)
    argparser.add_argument(
        '--host',
        metavar='H',
        default='127.0.0.1',
        help='IP of the host server (default: 127.0.0.1)')
    argparser.add_argument(
        '-p', '--port',
        metavar='P',
        default=2000,
        type=int,
        help='TCP port to listen to (default: 2000)')
    argparser.add_argument(
        '--profile',
        default='default',
        type=str,
        help='Configuration profile (default: default). List available profiles with tools/config_list.py')
    argparser.add_argument(
        '--config',
        type=str,
        help='Path to custom YAML configuration file (overrides --profile)')
    argparser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose (DEBUG) logging')
    argparser.add_argument(
        '--log-file',
        type=str,
        help='Path to log file (optional)')

    argparser.add_argument('--output-root', type=Path, help='Parent directory for a new recording')
    argparser.add_argument('--visibility-probes', nargs='+', action='append', metavar='NAME',
                           help='Record first-hit physics rays per frame. Supply a rig/instance_camera and '
                                'one or more named cars or pedestrians. Repeat for another camera.')
    argparser.add_argument('--launch-server', choices=('capture', 'stock'), nargs='?', const='capture',
                           help='Start a local dedicated Epic server with the capture visibility settings (default) '
                                'or stock occlusion settings for an A/B comparison. Uses CARLA_ROOT.')
    args = argparser.parse_args()

    # Configure global logging system
    log_level = logging.DEBUG if args.verbose else logging.INFO
    log_file = args.log_file if hasattr(args, 'log_file') else None
    configure_global_logging(level=log_level, log_file=log_file)

    logger = get_logger(__name__)
    logger.info("=" * 60)
    logger.info("CARLA Dataset Tools - Data Recorder")
    logger.info("=" * 60)

    # Load configuration
    try:
        config_manager = ConfigManager(f"{ROOT_PATH}/config")

        if args.config:
            # Load custom config file
            logger.info(f"Loading configuration from: {args.config}")
            config = config_manager.load_config(args.config)
        else:
            # Load profile
            logger.info(f"Loading configuration profile: {args.profile}")
            available_profiles = config_manager.list_profiles()
            if args.profile not in available_profiles:
                logger.error(f"Profile '{args.profile}' not found")
                logger.info(f"Available profiles: {', '.join(available_profiles)}")
                return 1
            config = config_manager.load_profile(args.profile)

        logger.info("Configuration loaded successfully!")
        logger.info(f"  Map: {config['recording']['map']}")
        logger.info(f"  Frames: {config['recording']['frame_total']}")
        logger.info(f"  Frame step: {config['recording']['frame_step']}")
        logger.info(f"  Actors: {len(config['actors'])}")

    except FileNotFoundError as e:
        logger.error(f"Configuration file not found: {e}")
        return 1
    except ConfigValidationError as e:
        logger.error(f"Configuration validation error: {e}")
        return 1
    except Exception as e:
        logger.exception(f"Unexpected error loading configuration: {e}")
        return 1

    # Start recording
    try:
        data_recorder = DataRecorder(args)
        data_recorder.start_record(config, source_bytes=config_manager.source_bytes,
                                   config_source='file' if args.config else 'profile')
    except Exception as e:
        logger.exception(f"Fatal error in data recorder: {e}")
        return 1

    return 0


if __name__ == "__main__":
    # execute only if run as a script
    exit(main())
