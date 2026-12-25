import hashlib
import json
import signal
import tempfile
import unittest
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import carla
import yaml

from recorder.session import DataRecorder, RecorderOptions
from config.config_manager import ConfigManager, ConfigValidationError
from recorder.index_manager import IndexManager


class RecorderLifecycleTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        output = stack.enter_context(tempfile.TemporaryDirectory())
        stack.enter_context(patch("recorder.session.RAW_DATA_PATH", output))
        stack.enter_context(patch("recorder.session.time.sleep"))
        self.tree = stack.enter_context(patch("recorder.session.ActorTree")).return_value
        self.index = stack.enter_context(patch("recorder.session.IndexManager")).return_value
        self.index.publish_run.side_effect = lambda **fields: dict(last_complete_frame=None, **fields)
        self.client = stack.enter_context(patch("recorder.session.carla.Client")).return_value
        self.client.get_available_maps.return_value = ["Town01_Opt"]
        self.client.get_client_version.return_value = '1.0'
        self.client.get_server_version.return_value = '1.0'
        self.tree.vehicle_counts.return_value = {'background': 0, 'configured': 0}
        self.tree.begin_sensor_warmup.side_effect = lambda delta, ticks: ticks
        self.tree.begin_sampling.return_value = 0
        self.tree.sensor_queue_peaks.return_value = {}
        self.world = self.client.get_world.return_value
        self.world.get_settings.side_effect = carla.WorldSettings
        self.world.tick.return_value = 42
        self.world.get_snapshot.return_value.frame = 42
        self.world.get_snapshot.return_value.timestamp.elapsed_seconds = 2.1
        self.tm = Mock(spec=carla.TrafficManager)
        self.tm.get_port.return_value = 8000
        self.client.get_trafficmanager.return_value = self.tm
        self.recorder = DataRecorder(Namespace(host="localhost", port=2000))
        self.config = {
            "recording": {"map": "Town01_Opt", "frame_total": 1, "frame_step": 1},
            "world_settings": {
                "synchronous_mode": True, "fixed_delta_seconds": 0.05,
                "substepping": True, "max_substep_delta_time": 0.01, "max_substeps": 10,
                "vehicle_stabilization": {"init_tick_num": 0},
            },
        }

    def assert_world_released(self):
        self.assertEqual(
            [entry.args[0].synchronous_mode for entry in self.world.apply_settings.call_args_list],
            [True, False],
        )
        self.assertEqual(self.tm.set_synchronous_mode.call_args_list, [call(True), call(False)])
        self.client.reload_world.assert_called_once_with()

    def test_record_and_release_world(self):
        with self.assertLogs('recorder.simulation', level='INFO') as log:
            self.recorder.start_record(self.config)
        self.assertTrue(any('TM port: 8000' in line for line in log.output))
        self.client.get_trafficmanager.assert_called_once_with(8000)
        self.assertNotIn('capture_endpoint', self.index.publish_run.call_args_list[0].kwargs)
        self.tm.set_random_device_seed.assert_called_once_with(42)
        self.tree.enable_autopilot_batch.assert_called_once()
        self.index.collect_frame_info.assert_called_once_with(42, 2.1, self.tree.tick_data_saving.return_value)
        self.client.stop_recorder.assert_called_once_with()
        self.index.finalize.assert_called_once_with()
        self.tree.destroy.assert_called_once_with()
        self.assert_world_released()

    def test_embedded_recorder_restores_signal_handlers_after_success_and_failure(self):
        from data_recorder import DataRecorder as CliRecorder

        self.assertIs(CliRecorder, DataRecorder)
        signals = (signal.SIGINT, signal.SIGTERM)
        original = [signal.getsignal(sig) for sig in signals]
        recorder = DataRecorder(RecorderOptions(port=3100))
        self.assertEqual([signal.getsignal(sig) for sig in signals], original)
        self.tree.tick_controller.side_effect = lambda: self.assertEqual(
            [signal.getsignal(sig) for sig in signals], [recorder._signal_handler] * 2)
        recorder.start_record(self.config)
        self.assertEqual([signal.getsignal(sig) for sig in signals], original)
        self.tree.tick_data_saving.side_effect = TimeoutError('no camera')
        with self.assertRaisesRegex(TimeoutError, 'no camera'):
            recorder.start_record(self.config)
        self.assertEqual([signal.getsignal(sig) for sig in signals], original)
        self.assertEqual(self.index.publish_run.call_args.kwargs['status'], 'failed')

    def test_isolated_recorder_command_preserves_runtime_options(self):
        from data_recorder import parse_args

        config = Path('path with spaces/request.yaml')
        options = RecorderOptions(host='localhost', port=4100, tm_port=4103, batch_token='job-000002:1',
                                  output_root=Path('takes 1'), launch_server='capture')
        for requested in (RecorderOptions(), options):
            args = parse_args(requested.command(config)[2:])
            self.assertEqual(args.config, str(config))
            self.assertEqual({name: getattr(args, name) for name in vars(requested)}, vars(requested))

    def test_worker_thread_capture_leaves_process_signal_handlers_alone(self):
        with ThreadPoolExecutor(max_workers=1) as pool, patch('recorder.session.signal.signal') as install:
            pool.submit(self.recorder.start_record, self.config).result()
        install.assert_not_called()
        self.assert_world_released()

    def test_scene_extensions_observe_tick_and_sample_boundaries(self):
        events = []

        class Scene(DataRecorder):
            def before_tick(self, step):
                events.append(('before', step))

            def on_sample(self, snapshot):
                events.append(('sample', snapshot.frame))

        def tick(*, seconds):
            frame = 50 + self.world.tick.call_count
            events.append(('tick', frame))
            self.world.get_snapshot.return_value.frame = frame
            return frame

        self.config['recording'].update(frame_total=3, frame_step=2)
        self.world.tick.side_effect = tick
        self.tree.tick_controller.side_effect = lambda: events.append('control')
        self.tree.tick_data_saving.side_effect = lambda frame, stamp: events.append(('write', frame))
        self.index.collect_frame_info.side_effect = lambda frame, stamp, actors: events.append(('index', frame))
        Scene().start_record(self.config)
        self.assertEqual(events, [
            'control', ('before', 0), ('tick', 51), ('write', 51), ('sample', 51), ('index', 51),
            'control', ('before', 1), ('tick', 52),
            'control', ('before', 2), ('tick', 53), ('write', 53), ('sample', 53), ('index', 53),
        ])

    def test_failed_auxiliary_write_leaves_sample_out_of_index_and_closes_resources(self):
        class BrokenScene(DataRecorder):
            def on_sample(self, snapshot):
                raise OSError('auxiliary write failed')

        with self.assertRaisesRegex(OSError, 'auxiliary write failed'):
            BrokenScene().start_record(self.config)
        self.tree.tick_data_saving.assert_called_once()
        self.index.collect_frame_info.assert_not_called()
        self.assertEqual(self.index.publish_run.call_args.kwargs['status'], 'failed')
        self.assert_world_released()

    def test_composed_flow_shares_ticks_and_is_scoped_to_each_run(self):
        config = ConfigManager().load_config('config/examples/town10hd_flow.yaml')
        config['recording'].update(frame_total=3, frame_step=2)
        config['world_settings']['vehicle_stabilization']['init_tick_num'] = 0
        self.client.get_available_maps.return_value.append('Town10HD_Opt')
        self.tree.vehicle_counts.side_effect = [dict(configured=5, background=2), dict(configured=0, background=0)]
        self.world.tick.side_effect = [51, 52, 53, 54]
        self.world.get_snapshot.side_effect = [
            SimpleNamespace(frame=f, timestamp=SimpleNamespace(elapsed_seconds=f / 20)) for f in range(51, 55)
        ]
        with (patch('recorder.traffic_flow.TrafficLights') as lights,
              patch('recorder.traffic_flow.Crossings') as walkers):
            self.recorder.start_record(config)
            walkers.return_value.spawn.assert_called_once_with(origin=self.tree.spawn_origin)
            self.world.project_point.assert_not_called()
            self.assertFalse((Path(self.recorder.base_save_dir) / 'visibility_rays.jsonl').exists())
            self.assertFalse(any('visibility_probes' in c.kwargs for c in self.index.publish_run.call_args_list))
            self.recorder.start_record(self.config)
            walkers.return_value.spawn.assert_called_once()
            self.assertEqual([(c.args[0].frame, c.kwargs['save']) for c in walkers.return_value.observe.call_args_list],
                             [(51, True), (52, False), (53, True)])
            lights.assert_called_once()
            self.assertEqual([c.args[0].frame for c in lights.return_value.observe.call_args_list], [51, 53])
        self.assertEqual([c.args[0] for c in self.index.collect_frame_info.call_args_list], [51, 53, 54])
        self.assertEqual(self.world.tick.call_count, 4)

    def test_failed_light_write_does_not_commit_and_next_run_uses_map_defaults(self):
        with patch('recorder.traffic_flow.TrafficLights') as lights:
            lights.return_value.observe.side_effect = OSError('state write failed')
            with self.assertRaisesRegex(OSError, 'state write failed'):
                self.recorder.start_record(dict(self.config, traffic_lights={'record_states': True}))
            self.index.collect_frame_info.assert_not_called()
            self.assert_world_released()
            self.recorder.start_record(self.config)
            lights.assert_called_once()
            self.index.collect_frame_info.assert_called_once()

    def test_in_memory_scene_probes_rejected_before_managed_server_starts(self):
        recorder = DataRecorder(RecorderOptions(launch_server='capture'))
        config = ConfigManager().load_config('config/examples/town10hd_flow.yaml')
        config['occlusion'] = dict(cameras=['ego_vehicle/instance_front'], targets=['delivery_van'])
        with patch('recorder.session.launch') as launch, self.assertRaisesRegex(ConfigValidationError, 'occlusion'):
            recorder.start_record(config)
        launch.assert_not_called()
        self.assertEqual(self.index.publish_run.call_args.kwargs['status'], 'failed')

    def test_only_quality_recorder_adds_rays_to_saved_ticks(self):
        from tools.quality.capture import QualityRecorder

        self.config['recording'].update(frame_total=3, frame_step=2)
        self.world.tick.side_effect = [61, 62, 63]
        self.world.get_snapshot.side_effect = [
            SimpleNamespace(frame=f, timestamp=SimpleNamespace(elapsed_seconds=f / 20)) for f in range(61, 64)
        ]
        groups = [['rig/front', 'walker']]
        with patch('tools.quality.capture.VisibilityReference') as rays:
            QualityRecorder(RecorderOptions(), groups).start_record(self.config)
            self.assertEqual(rays.call_args.args[2], groups)
            self.index.publish_run.assert_any_call(visibility_reference='visibility_rays.jsonl',
                                                   visibility_probes=groups)
            self.assertEqual([c.args[0].frame for c in rays.return_value.observe.call_args_list], [61, 63])
        self.assertEqual([c.args[0] for c in self.index.collect_frame_info.call_args_list], [61, 63])
        self.assertEqual(self.world.tick.call_count, 3)

    def test_quality_evidence_failure_stops_before_index_commit(self):
        from tools.quality.capture import QualityRecorder

        with patch('tools.quality.capture.VisibilityReference') as rays:
            rays.return_value.observe.side_effect = OSError('cannot write reference')
            with self.assertRaisesRegex(OSError, 'cannot write reference'):
                QualityRecorder(RecorderOptions(), [['rig/front', 'van']]).start_record(self.config)
        self.index.collect_frame_info.assert_not_called()
        self.assert_world_released()

    def batch_recorder(self):
        self.tm.get_port.return_value = 4103
        self.world.id = 314
        self.world.get_snapshot.return_value.id = 314
        self.client.load_world.return_value = self.world
        self.world.get_map.return_value.name = 'Carla/Maps/Town01_Opt'
        self.world.get_weather.return_value = carla.WeatherParameters.HardRainNight
        self.config['recording']['weather'] = 'HardRainNight'
        return DataRecorder(Namespace(host='127.0.0.1', port=4100, tm_port=4103, batch_token='job-000002:1'))

    def test_batch_attempt_binds_real_episode_and_tm_before_first_sample(self):
        recorder = self.batch_recorder()
        calls = []

        def first_sample(*args):
            calls.extend(self.index.publish_run.call_args_list)
            return {}

        self.tree.tick_data_saving.side_effect = first_sample
        recorder.start_record(self.config)
        initial = calls[0].kwargs
        self.assertEqual(initial['capture_endpoint'],
                         dict(host='127.0.0.1', port=4100, tm_port=4103, token='job-000002:1'))
        identity, = [c.kwargs for c in calls if 'world_id' in c.kwargs]
        self.assertEqual((identity['world_id'], identity['actual_map'], identity['actual_weather']),
                         (314, 'Town01_Opt', 'HardRainNight'))
        self.assertEqual(identity['weather_parameters']['precipitation'], 100)
        self.assertEqual(identity['weather_parameters']['sun_altitude_angle'], -90)
        self.assertEqual(identity['actual_tm_port'], 4103)
        self.client.get_trafficmanager.assert_called_once_with(4103)
        self.tree.init.assert_called_once_with(self.client, 4103)
        self.tree.enable_autopilot_batch.assert_called_once_with(self.client, 4103)

    def test_batch_rejects_changed_episode_without_touching_another_world(self):
        recorder = self.batch_recorder()
        self.client.load_world.return_value = SimpleNamespace(id=315)
        with self.assertRaisesRegex(RuntimeError, 'episode changed'):
            recorder.start_record(self.config)
        self.world.apply_settings.assert_not_called()
        self.client.reload_world.assert_not_called()

    def test_batch_rejects_same_frame_from_another_episode_before_saving(self):
        recorder = self.batch_recorder()
        self.world.get_snapshot.return_value.id = 315
        with self.assertRaisesRegex(RuntimeError, 'Tick 42 belongs to episode 315, expected 314'):
            recorder.start_record(self.config)
        self.tree.tick_data_saving.assert_not_called()
        self.assert_world_released()

    def test_batch_skips_remote_cleanup_if_original_episode_has_gone(self):
        recorder = self.batch_recorder()
        self.client.get_world.side_effect = [self.world, SimpleNamespace(id=315)]
        self.world.tick.side_effect = RuntimeError('disconnected')
        with self.assertRaisesRegex(RuntimeError, 'disconnected'):
            recorder.start_record(self.config)
        self.client.stop_recorder.assert_not_called()
        self.tree.close_writer_pool.assert_called_once()
        self.tree.destroy.assert_not_called()
        self.client.reload_world.assert_not_called()

    def test_batch_rejects_wrong_weather_before_recording(self):
        recorder = self.batch_recorder()
        self.world.get_weather.return_value = carla.WeatherParameters.ClearNoon
        with self.assertRaisesRegex(RuntimeError, 'Weather does not match'):
            recorder.start_record(self.config)
        self.client.start_recorder.assert_not_called()
        self.assert_world_released()

    def test_batch_rejects_wrong_map_before_recording(self):
        recorder = self.batch_recorder()
        self.world.get_map.return_value.name = 'Carla/Maps/Town02_Opt'
        with self.assertRaisesRegex(RuntimeError, 'Expected map'):
            recorder.start_record(self.config)
        self.client.start_recorder.assert_not_called()
        self.assert_world_released()

    def test_batch_rejects_wrong_traffic_manager_without_configuring_it(self):
        recorder = self.batch_recorder()
        self.tm.get_port.return_value = 8000
        with self.assertRaisesRegex(RuntimeError, 'Expected Traffic Manager'):
            recorder.start_record(self.config)
        self.tm.set_synchronous_mode.assert_not_called()
        self.tree.init.assert_not_called()

    def test_batch_service_loss_after_load_keeps_attempt_without_remote_cleanup(self):
        recorder = self.batch_recorder()
        self.client.get_server_version.side_effect = ['1.0', RuntimeError('disconnected')]
        with patch('recorder.session.IndexManager', IndexManager), self.assertRaises(ConnectionError):
            recorder.start_record(self.config)
        meta = json.loads((Path(recorder.base_save_dir) / 'dataset_info.json').read_bytes())
        self.assertEqual(meta['capture_endpoint']['token'], 'job-000002:1')
        self.assertTrue(meta['map_loaded'])
        self.assertEqual((meta['status'], meta['failure_type']), ('failed', 'ConnectionError'))
        self.assertEqual(meta['complete_frame_groups'], 0)
        self.client.reload_world.assert_not_called()
        self.client.get_trafficmanager.assert_not_called()

    def test_invalid_endpoint_options_rejected_before_client_start(self):
        for params in (dict(batch_token=' '), dict(tm_port=0), dict(tm_port=65536),
                       dict(tm_port=4100), dict(tm_port=4101), dict(tm_port=4102),
                       dict(launch_server='capture', tm_port=8000)):
            with self.subTest(params=params), self.assertRaises(ConfigValidationError):
                DataRecorder(Namespace(host='localhost', port=4100, **params))

    def test_explicit_traffic_seed_is_published_and_used_even_when_zero(self):
        self.config['recording']['seed'] = 0
        self.recorder.start_record(self.config)
        self.tm.set_random_device_seed.assert_called_once_with(0)
        self.assertEqual(self.index.publish_run.call_args_list[0].kwargs['traffic_seed'], 0)

    def test_missing_map_reports_name_and_installed_alternatives(self):
        self.config['recording']['map'] = 'MyCustomTown'
        with self.assertRaisesRegex(ConfigValidationError, 'MyCustomTown.*Town01_Opt'):
            self.recorder.start_record(self.config)
        self.client.load_world.assert_not_called()

    def test_relative_output_root_sends_absolute_log_path_to_simulator(self):
        with tempfile.TemporaryDirectory(dir='.') as folder:
            target = Path(folder).resolve().relative_to(Path.cwd())
            recorder = DataRecorder(Namespace(host="localhost", port=2000, output_root=target))
            recorder.start_record(self.config)
            self.assertEqual(Path(recorder.base_save_dir).parent, target.resolve())
            self.client.start_recorder.assert_called_once_with(
                str(Path(recorder.base_save_dir) / 'carla_raw_record.log')
            )

    def test_installed_custom_map_loads_by_server_name(self):
        self.client.get_available_maps.return_value = ['MyCustomTown']
        self.config['recording']['map'] = 'MyCustomTown'
        self.recorder.start_record(self.config)
        self.client.load_world.assert_called_once_with('MyCustomTown')

    def test_tm_setup_failure_restores_world_before_actors_exist(self):
        self.tm.set_random_device_seed.side_effect = RuntimeError("TM setup failed")
        with self.assertRaisesRegex(RuntimeError, "TM setup failed"):
            self.recorder.start_record(self.config)
        self.tree.init.assert_not_called()
        self.client.stop_recorder.assert_not_called()
        self.assert_world_released()

    def test_partial_actor_setup_is_cleaned_up(self):
        self.tree.init.side_effect = ValueError("invalid actor")
        with self.assertRaisesRegex(ValueError, "invalid actor"):
            self.recorder.start_record(self.config)
        self.tree.destroy.assert_called_once_with()
        self.client.start_recorder.assert_not_called()
        self.assert_world_released()

    def test_sensor_setup_failure_keeps_spawned_ids_and_resets_before_next_take(self):
        config = dict(self.config, other_vehicles={'count': 2})
        roster = dict(actors=[dict(actor_id=7), dict(actor_id=8)], attempts=2)
        self.tree.background_roster.return_value = roster
        self.tree.vehicle_counts.return_value = dict(configured=0, background=2)
        self.tree.init.side_effect = RuntimeError('camera mount failed')
        with patch('recorder.session.IndexManager', IndexManager), self.assertRaisesRegex(RuntimeError, 'camera mount'):
            self.recorder.start_record(config)
        meta = json.loads((Path(self.recorder.base_save_dir) / 'dataset_info.json').read_bytes())
        self.assertEqual(meta['background_traffic'], roster)
        self.assertEqual(meta['background_vehicles'], dict(requested=2, spawned=2))
        self.assertEqual((meta['failure_reason'], meta['status']), ('camera mount failed', 'failed'))
        self.tree.init.side_effect = None
        self.tree.vehicle_counts.return_value = dict(configured=0, background=0)
        self.recorder.start_record(self.config)
        self.assertNotIn('background_traffic', self.index.publish_run.call_args.kwargs)

    def test_roster_collection_error_does_not_mask_initial_failure(self):
        self.tree.init.side_effect = RuntimeError('original spawn error')
        self.tree.background_roster.side_effect = ValueError('broken roster')
        with self.assertLogs('data_recorder', level='ERROR'), self.assertRaisesRegex(RuntimeError, 'original spawn'):
            self.recorder.start_record(dict(self.config, other_vehicles={'count': 2}))
        self.assertEqual(self.index.publish_run.call_args.kwargs['failure_reason'], 'original spawn error')
        self.tree.destroy.assert_called_once_with()

    def test_write_failure_survives_a_second_error_during_cleanup(self):
        self.tree.tick_data_saving.side_effect = RuntimeError("sensor write failed")
        self.index.finalize.side_effect = OSError("index unavailable")
        with self.assertLogs("data_recorder", level="ERROR"):
            with self.assertRaisesRegex(RuntimeError, "sensor write failed"):
                self.recorder.start_record(self.config)
        self.client.stop_recorder.assert_called_once_with()
        self.tree.destroy.assert_called_once_with()
        self.assert_world_released()

    def test_finalize_failure_is_reported_after_cleanup(self):
        self.index.finalize.side_effect = OSError("index unavailable")
        with self.assertRaisesRegex(OSError, "index unavailable"):
            self.recorder.start_record(self.config)
        self.tree.destroy.assert_called_once_with()
        self.assert_world_released()

    def test_original_config_bytes_reused_and_rpc_failure_retains_diagnostics(self):
        self.client.get_server_version.side_effect = RuntimeError('no server')
        with tempfile.TemporaryDirectory() as folder:
            config_file = Path(folder) / 'request.yaml'
            spec = dict(self.config, traffic_lights=dict(red_time=1, green_time=1, yellow_time=1), actors=[])
            original = ('# preserve comments and CRLF\n' + yaml.safe_dump(spec)).replace('\n', '\r\n').encode()
            config_file.write_bytes(original)
            manager = ConfigManager()
            config = manager.load_config(config_file)
            config_file.write_text('file replaced after validation')
            with patch('recorder.session.IndexManager', IndexManager), self.assertRaisesRegex(RuntimeError, 'no server'):
                self.recorder.start_record(config, source_bytes=manager.source_bytes, config_source='file')
        directory = Path(self.recorder.base_save_dir)
        self.assertEqual((directory / 'capture.yaml').read_bytes(), original)
        info = json.loads((directory / 'dataset_info.json').read_bytes())
        self.assertEqual(info['config_sha256'], hashlib.sha256(original).hexdigest())
        self.assertEqual(info['client_version'], '1.0')
        self.assertIsNone(info['server_version'])
        self.assertEqual((info['status'], info['failure_reason'], info['complete_frame_groups']),
                         ('failed', 'no server', 0))
        self.client.load_world.assert_not_called()

    def test_partial_run_and_retry_have_independent_indices_and_same_hash(self):
        self.config['recording']['frame_total'] = 2
        self.tree.tick_data_saving.side_effect = [{}, TimeoutError('front: no frame')]
        with patch('recorder.session.IndexManager', IndexManager):
            with self.assertRaisesRegex(TimeoutError, 'front'):
                self.recorder.start_record(self.config)
            failed = Path(self.recorder.base_save_dir)
            self.tree.tick_data_saving.side_effect = [{}, {}]
            self.world.tick.side_effect = [51, 52]
            self.world.get_snapshot.side_effect = [
                SimpleNamespace(frame=frame, timestamp=SimpleNamespace(elapsed_seconds=timestamp))
                for frame, timestamp in ((51, 3.0), (52, 3.05))
            ]
            retry = DataRecorder(Namespace(host='localhost', port=2000))
            retry.start_record(self.config)
            successful = Path(retry.base_save_dir)
        self.assertNotEqual(failed, successful)
        first = json.loads((failed / 'dataset_info.json').read_bytes())
        second = json.loads((successful / 'dataset_info.json').read_bytes())
        self.assertEqual((first['status'], first['complete_frame_groups'], first['last_complete_frame']),
                         ('partial', 1, 42))
        self.assertIn('front', first['failure_reason'])
        self.assertEqual((second['status'], second['complete_frame_groups'], second['last_complete_frame']),
                         ('complete', 2, 52))
        self.assertEqual(first['config_sha256'], second['config_sha256'])

    def test_tail_commit_failure_exposes_only_previous_checkpoints(self):
        self.tree.tick_data_saving.return_value = {}
        append = IndexManager._append_rows
        for steps, committed, status in ((1, 0, 'failed'), (3, 2, 'partial')):
            with self.subTest(steps=steps):
                self.config['recording'].update(frame_total=steps, index_segment_frames=2)
                self.world.tick.side_effect = range(42, 42 + steps)
                self.world.get_snapshot.side_effect = [
                    SimpleNamespace(frame=n, timestamp=SimpleNamespace(elapsed_seconds=n / 20))
                    for n in range(42, 42 + steps)
                ]

                def fail_tail(index, name, rows):
                    if len(rows) == 1:
                        raise OSError('tail append failed')
                    return append(index, name, rows)

                with (patch('recorder.session.IndexManager', IndexManager),
                      patch.object(IndexManager, '_append_rows', fail_tail),
                      self.assertRaisesRegex(OSError, 'tail append failed')):
                    self.recorder.start_record(self.config)
                meta = json.loads((Path(self.recorder.base_save_dir) / 'dataset_info.json').read_bytes())
                self.assertEqual((meta['status'], meta['complete_frame_groups']), (status, committed))
                self.assertEqual(meta['last_complete_frame'], 43 if committed else None)
                self.assertEqual(meta['failure_reason'], 'tail append failed')

    def test_background_shortfall_fails_before_recording_for_every_input_source(self):
        self.config['other_vehicles'] = {'count': 4, 'spawn_points': [3]}
        self.tree.vehicle_counts.return_value = {'background': 4, 'configured': 0}
        self.tree.background_roster.return_value = dict(attempts=5, actors=[{'actor_id': i} for i in range(1, 5)])
        self.tree.tick_data_saving.return_value = {}
        for source in ('file', 'profile', 'in_memory'):
            with self.subTest(source=source), patch('recorder.session.IndexManager', IndexManager):
                data = None if source == 'in_memory' else yaml.safe_dump(self.config).encode()
                with self.assertRaisesRegex(RuntimeError, 'requested 5, spawned 4'):
                    self.recorder.start_record(self.config, source_bytes=data, config_source=source)
                result = json.loads((Path(self.recorder.base_save_dir) / 'dataset_info.json').read_bytes())
                self.assertEqual(result['background_vehicles'], {'requested': 5, 'spawned': 4})
                self.assertEqual(result['background_traffic'], self.tree.background_roster.return_value)
                self.assertEqual((result['status'], result['complete_frame_groups']), ('failed', 0))
        self.client.start_recorder.assert_not_called()
        self.tree.tick_data_saving.assert_not_called()

    def test_managed_renderer_is_archived_and_closed_on_a_sensor_failure(self):
        info = {'mode': 'capture', 'sha256': 'verified'}
        released = []

        @contextmanager
        def launch(directory, host, port, mode):
            self.assertTrue(Path(directory, 'capture.yaml').exists())
            self.assertEqual((host, port, mode), ('127.0.0.1', 3100, 'capture'))
            try:
                yield info
            finally:
                released.append(True)

        recorder = DataRecorder(Namespace(host='127.0.0.1', port=3100, launch_server='capture'))
        self.tm.get_port.return_value = 3103
        self.assertIsNone(recorder.carla_client)
        self.tree.tick_data_saving.side_effect = RuntimeError('simulated sensor failure')
        with patch('recorder.session.launch', launch), self.assertRaisesRegex(RuntimeError, 'simulated sensor failure'):
            recorder.start_record(self.config)
        self.client.get_trafficmanager.assert_called_once_with(3103)
        self.index.publish_run.assert_any_call(renderer=info)
        self.assertEqual(released, [True])

    def test_sigterm_finishes_current_tick_and_marks_partial(self):
        def stop_after_write(*args, **kwargs):
            self.recorder._signal_handler(signal.SIGTERM, None)
            return {}

        self.tree.tick_data_saving.side_effect = stop_after_write
        with patch('recorder.session.IndexManager', IndexManager), self.assertRaisesRegex(InterruptedError, 'SIGTERM'):
            self.recorder.start_record(self.config)
        manifest = json.loads((Path(self.recorder.base_save_dir) / 'dataset_info.json').read_bytes())
        self.assertEqual((manifest['status'], manifest['complete_frame_groups'], manifest['last_complete_frame']),
                         ('partial', 1, 42))
        self.client.stop_recorder.assert_called_once_with()
        self.tree.destroy.assert_called_once_with()

    def test_version_mismatch_prevents_spawns(self):
        self.client.get_server_version.return_value = '0.9.16'
        with self.assertRaisesRegex(ConfigValidationError, 'server=0.9.16'):
            self.recorder.start_record(self.config)
        self.client.load_world.assert_not_called()
        self.tree.init.assert_not_called()

    def test_disconnected_server_cannot_block_partial_index_publication(self):
        self.config['recording']['frame_total'] = 2
        self.world.tick.side_effect = [42, RuntimeError('simulation RPC timed out')]
        self.tree.tick_data_saving.return_value = {}
        self.client.get_server_version.side_effect = ['1.0', RuntimeError('unreachable')]
        seen = []

        def check_disk_before_cleanup():
            manifest = Path(self.recorder.base_save_dir) / 'dataset_info.json'
            seen.append(json.loads(manifest.read_bytes()))

        self.tree.close_writer_pool.side_effect = check_disk_before_cleanup
        with patch('recorder.session.IndexManager', IndexManager), self.assertRaisesRegex(RuntimeError, 'timed out'):
            self.recorder.start_record(self.config)
        self.assertEqual(len(seen), 1)
        self.assertEqual((seen[0]['status'], seen[0]['last_complete_frame']), ('partial', 42))
        self.client.stop_recorder.assert_not_called()
        self.tree.destroy.assert_not_called()
        self.client.reload_world.assert_not_called()

    def test_rejects_clock_advanced_by_another_client_before_writing(self):
        self.world.get_snapshot.return_value.frame = 43
        with self.assertRaisesRegex(RuntimeError, 'tick 42.*snapshot 43'):
            self.recorder.start_record(self.config)
        self.tree.tick_data_saving.assert_not_called()
        self.assert_world_released()

    def test_map_loading_and_rendering_use_longer_timeouts_and_restore_settings(self):
        self.world.get_settings.side_effect = lambda: carla.WorldSettings(no_rendering_mode=True)
        self.recorder.start_record(self.config)
        self.assertEqual(self.client.set_timeout.call_args_list,
                         [call(10.0), call(120.0), call(10.0), call(120.0), call(10.0), call(120.0), call(10.0)])
        self.assertEqual([c.args[0].no_rendering_mode for c in self.world.apply_settings.call_args_list],
                         [False, True])
