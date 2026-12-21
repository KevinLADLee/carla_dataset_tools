"""Reusable single-world CARLA 1.0 recording sessions."""
from contextlib import ExitStack
from pathlib import Path
import signal
import threading
import time

import carla

from config.capture import CaptureRequest, RecorderOptions
from config.config_manager import ConfigValidationError, reject_scene_probes
from config.traffic import require_background, vehicle_population
from core.index_checkpoint import recording_lock
from core.logger import get_logger
from param import FRAME_TIMEOUT_SECONDS, RAW_DATA_PATH
from recorder import archive, simulation
from recorder.actor_tree import ActorTree
from recorder.index_manager import IndexManager
from recorder.render_server import launch
from recorder.traffic_flow import TrafficFlow


class DataRecorder:
    """One tick driver. Supply RecorderOptions or an equivalent CLI namespace."""

    def __init__(self, args=RecorderOptions()):
        options = args if isinstance(args, RecorderOptions) else RecorderOptions.from_args(args)
        self.host, self.port = options.host, options.port
        self.launch_server = options.launch_server
        self.batch_token = options.batch_token
        if self.batch_token is not None and not self.batch_token.strip():
            raise ConfigValidationError('Expected a nonempty batch token')
        self.tm_port = options.traffic_manager_port

        # The simulator opens its log from a different working directory.
        output_root = options.output_root
        self.output_root = Path(output_root).resolve() if output_root else None
        self.logger = get_logger('data_recorder')
        self.carla_client = None if self.launch_server else self._connect()
        self._cleanup = ExitStack()
        self._remote_cleanup = ExitStack()
        self._reset_run()

    def record(self, request: CaptureRequest) -> Path:
        """Capture one request and return its directory only after publishing completion."""
        self._reset_run()
        config = request.config
        self.require_background = require_background(config, request.config_source)
        finalizing = False
        # Keep the directory locked and the signal handlers active through the final
        # manifest publication, including teardown of a managed renderer.
        with ExitStack() as run:
            self._install_signal_handlers(run)
            try:
                self._prepare_output(request, run)
                reject_scene_probes(config)
                self._start_server()
                self.setting_world_and_actors(config)
                self._record_frames()
                finalizing = True
                self.index_manager.finalize()
                self.destroy()
                self._check_interrupt()
                self.index_manager.publish_run(status='complete', **self._vehicle_manifest)
            except BaseException as exc:
                self._abort(exc, finalizing)
                raise
        self.logger.info("Recording session ended.")
        return Path(self.base_save_dir)

    def start_record(self, config, *, source_bytes=None, config_source='in_memory'):
        """Support callers that construct a config dict directly."""
        self.record(CaptureRequest.from_mapping(config, source_bytes=source_bytes, config_source=config_source))

    def _reset_run(self):
        self.world = self.tm = self.debug_helper = None
        self.actor_tree = self.flow = None
        self.config = self.index_manager = None
        self.record_name = self.base_save_dir = None
        self.frame_total = -1
        self.frame_step = 1
        self.interrupted = None
        self._vehicle_manifest = {}

    def _install_signal_handlers(self, run):
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                # A handler installed by a native embedder cannot be restored
                # using Python's signal API. Leave it under the caller's ownership.
                previous = signal.getsignal(sig)
                if previous is not None:
                    signal.signal(sig, self._signal_handler)
                    run.callback(signal.signal, sig, previous)

    def _signal_handler(self, signum, frame):
        """Finish the active tick and persist partial indices on shutdown."""
        self.interrupted = signal.Signals(signum).name
        self.logger.info("Received %s, preparing graceful shutdown", self.interrupted)

    def _check_interrupt(self):
        if self.interrupted:
            raise InterruptedError(f"Recording interrupted by {self.interrupted}")

    def destroy(self):
        self._cleanup.close()

    def _prepare_output(self, request, lock_stack=None):
        config = request.config
        directory = archive.reserve_directory(self.output_root or RAW_DATA_PATH)
        self.base_save_dir = str(directory)
        self.record_name = directory.name.removeprefix('record_')
        if lock_stack is not None:
            lock_stack.enter_context(recording_lock(directory))
        fields = archive.archive_request(directory, request)
        self.index_manager = IndexManager(base_save_dir=self.base_save_dir, config=config)
        background = vehicle_population(config)
        configured = sum(a['type'].startswith('vehicle.') for a in config.get('actors', []))
        self._vehicle_manifest = dict(vehicles=dict(requested=configured, spawned=0),
                                      background_vehicles=dict(requested=background.requested, spawned=0))
        if self.batch_token is not None:
            fields['capture_endpoint'] = dict(host=self.host, port=self.port, tm_port=self.tm_port,
                                              token=self.batch_token)
        self.index_manager.publish_run(
            run_id=directory.name, status='running', failure_reason=None, client_version=None, server_version=None,
            renderer={'mode': self.launch_server or 'external'}, traffic_seed=background.seed,
            requested_world_steps=config['recording']['frame_total'], frame_step=config['recording']['frame_step'],
            **self._vehicle_manifest, **fields, **archive.tool_revision(),
        )
        self.logger.info("Recording manifest: %s", directory / "dataset_info.json")

    def _connect(self):
        client = carla.Client(self.host, self.port)
        client.set_timeout(simulation.RPC_TIMEOUT_SECONDS)
        return client

    def _start_server(self):
        if self.launch_server:
            renderer = self._cleanup.enter_context(launch(self.base_save_dir, self.host, self.port, self.launch_server))
            self.index_manager.publish_run(renderer=renderer)
            self.carla_client = self._connect()
        client_version = self.carla_client.get_client_version()
        self.index_manager.publish_run(client_version=client_version)
        server_version = self.carla_client.get_server_version()
        self.index_manager.publish_run(server_version=server_version)
        if client_version != '1.0' or server_version != '1.0':
            raise ConfigValidationError(f"CARLA 1.0 required, client={client_version}, server={server_version}")
        # Close local files first, restore CARLA, then stop the managed process.
        self._cleanup.callback(self._remote_cleanup.close)

    def _check_server_for_cleanup(self):
        """Avoid a full render timeout per actor after a failed simulation RPC."""
        if self.world is None:
            return
        self.carla_client.set_timeout(2.0)
        try:
            self.carla_client.get_server_version()
            if self.batch_token is not None and self.carla_client.get_world().id != self.world.id:
                raise RuntimeError('CARLA episode changed')
        except (OSError, RuntimeError) as exc:
            self.logger.warning("Cannot clean up the original CARLA world (%s). Closing local resources.", exc)
            self._remote_cleanup.pop_all()
            if self.actor_tree is not None:
                self.actor_tree.close_writer_pool()
        else:
            self.carla_client.set_timeout(FRAME_TIMEOUT_SECONDS)

    def _load_world(self, map_name):
        self.logger.info("Loading map: %s", map_name)
        client = self.carla_client
        available = client.get_available_maps()
        if map_name not in available:
            raise ConfigValidationError(
                f"recording.map: {map_name!r} is unavailable on this server. Installed: {sorted(available)}"
            )
        loaded = simulation.map_rpc(client, client.load_world, map_name)
        self._remote_cleanup.callback(simulation.map_rpc, client, client.reload_world)
        if self.batch_token is not None:
            self.world = loaded
            self.index_manager.publish_run(map_loaded=True)
        time.sleep(2.0)
        if self.batch_token is not None:
            # get_world() may return the cached episode even after server loss.
            try:
                client.get_server_version()
            except (RuntimeError, OSError) as exc:
                self._remote_cleanup.pop_all()
                self.world = None
                raise ConnectionError(f'CARLA RPC unavailable after loading {map_name}: {exc}') from exc
        self.world = client.get_world()
        if self.batch_token is not None and self.world.id != loaded.id:
            self._remote_cleanup.pop_all()
            raise RuntimeError(f'CARLA episode changed during setup: {loaded.id} -> {self.world.id}')
        self.debug_helper = self.world.debug

    def _collect_spawn_result(self):
        """Snapshot live IDs once, before cleanup, including partially built trees."""
        counts = self.actor_tree.vehicle_counts()
        configured = self._vehicle_manifest['vehicles']
        background = self._vehicle_manifest['background_vehicles']
        configured['spawned'] = counts['configured']
        background['spawned'] = counts['background']
        self.logger.info("Vehicle spawns (actual/requested): configured %s/%s, background %s/%s",
                         configured['spawned'], configured['requested'], background['spawned'], background['requested'])
        if background['requested']:
            self._vehicle_manifest['background_traffic'] = self.actor_tree.background_roster()

    def _spawn_actors(self, config):
        self.actor_tree = ActorTree(self.world, config, self.base_save_dir)
        self._remote_cleanup.callback(self.actor_tree.destroy)
        try:
            self.actor_tree.init(self.carla_client, self.tm_port)
        except BaseException:
            try:
                self._collect_spawn_result()
            except Exception:
                self.logger.exception("Could not collect the partial vehicle roster")
            raise
        self._collect_spawn_result()
        self.index_manager.publish_run(**self._vehicle_manifest)
        background = self._vehicle_manifest['background_vehicles']
        if self.require_background and background['spawned'] != background['requested']:
            raise RuntimeError(f"other_vehicles: requested {background['requested']}, spawned {background['spawned']}")

    def _stabilize(self, delta, stabilization):
        ticks = self.actor_tree.begin_sensor_warmup(delta, stabilization.get('init_tick_num', 5))
        self.logger.info("Ticking %s times for vehicles to settle on ground...", ticks)
        for _ in range(ticks):
            self.world.tick(seconds=FRAME_TIMEOUT_SECONDS)
        count = self.actor_tree.enable_autopilot_batch(self.carla_client, self.tm_port)
        self.logger.info("Autopilot enabled for %s vehicles", count)

    def setting_world_and_actors(self, config):
        """Prepare one episode. Subclasses can extend setup after calling super()."""
        recording = config['recording']
        # Load then re-fetch the world. reload_world(False) can crash on large maps.
        self._load_world(recording['map'])
        settings = simulation.configure_world(self.carla_client, self.world, config['world_settings'],
                                               self._remote_cleanup)
        self.tm = simulation.configure_traffic_manager(self.carla_client, self.tm_port, settings.synchronous_mode,
                                                       vehicle_population(config).seed, self._remote_cleanup)
        simulation.configure_environment(self.world, recording.get('weather'), config.get('spectator'))
        self.flow = TrafficFlow(self.world, config, self.base_save_dir, self._cleanup, self._remote_cleanup)
        self._spawn_actors(config)
        self._stabilize(settings.fixed_delta_seconds, config['world_settings'].get('vehicle_stabilization', {}))
        if self.batch_token is not None:
            self.index_manager.publish_run(**simulation.world_identity(self.world, recording, self.tm_port))
        self.flow.spawn_walkers(self.index_manager.publish_run, origin=self.actor_tree.spawn_origin)
        self.frame_total = recording['frame_total']
        self.frame_step = recording['frame_step']
        self.config = config

    def _begin_sampling(self):
        self.index_manager.queue_peaks = self.actor_tree.sensor_queue_peaks
        extra = self.actor_tree.begin_sampling(self.frame_step)
        if extra:
            self.logger.info("Aligned sensor callback phases with %s additional warm-up ticks", extra)
        self.flow.begin_sampling(self.index_manager.publish_run)
        logfile = f"{self.base_save_dir}/carla_raw_record.log"
        self.logger.info("Start recording to %s", logfile)
        self.carla_client.start_recorder(logfile)
        self._remote_cleanup.callback(self.carla_client.stop_recorder)

    def before_tick(self, step):
        """Optional scene control after actor control and before each tick. Step starts at zero."""

    def on_sample(self, snapshot):
        """Optional auxiliary write after each sampled sensor barrier, before index collection."""

    def _save_sample(self, snapshot):
        start = time.monotonic()
        frame, timestamp = snapshot.frame, snapshot.timestamp.elapsed_seconds
        actors = self.actor_tree.tick_data_saving(frame, timestamp)
        self.on_sample(snapshot)
        self.flow.observe(snapshot, save=True)
        self.index_manager.collect_frame_info(frame, timestamp, actors)
        self.logger.info("Data saved (frame %s), cost %.6fs", frame, time.monotonic() - start)

    def _record_frames(self):
        self._begin_sampling()
        for step in range(self.frame_total):
            self.actor_tree.tick_controller()
            self.before_tick(step)
            start = time.monotonic()
            snapshot = simulation.tick_snapshot(self.world, check_episode=self.batch_token is not None)
            save = step % self.frame_step == 0
            self.logger.info("World Tick -> FrameID: %s, Recorded Frames: %s, Timestamp: %.3fs, Cost: %.3fs",
                             snapshot.frame, step, snapshot.timestamp.elapsed_seconds, time.monotonic() - start)
            if save:
                self._save_sample(snapshot)
            else:
                self.flow.observe(snapshot, save=False)
            self._check_interrupt()
        self.logger.info("Reached target frame count: %s, finishing...", self.frame_total)
        time.sleep(2.0)

    def _abort(self, exc, finalizing):
        # Publish completed work locally before any potentially blocking RPC.
        if self.index_manager is not None:
            if not finalizing:
                try:
                    self.index_manager.finalize()
                except Exception:
                    self.logger.exception("Could not commit final segment during failure handling")
            try:
                result = self.index_manager.publish_run(
                    status='failed',
                    failure_type=type(exc).__name__,
                    failure_reason=str(exc) or type(exc).__name__,
                    **self._vehicle_manifest,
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
