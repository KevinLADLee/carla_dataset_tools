import hashlib
import json
import signal
import tempfile
import unittest
from argparse import Namespace
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import carla
import yaml

from data_recorder import DataRecorder
from config.config_manager import ConfigManager, ConfigValidationError
from recorder.index_manager import IndexManager


class RecorderLifecycleTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        output = stack.enter_context(tempfile.TemporaryDirectory())
        stack.enter_context(patch("data_recorder.RAW_DATA_PATH", output))
        stack.enter_context(patch("data_recorder.signal.signal"))
        stack.enter_context(patch("data_recorder.time.sleep"))
        self.tree = stack.enter_context(patch("data_recorder.ActorTree")).return_value
        self.index = stack.enter_context(patch("data_recorder.IndexManager")).return_value
        self.index.publish_run.side_effect = lambda **fields: dict(last_complete_frame=None, **fields)
        self.client = stack.enter_context(patch("data_recorder.carla.Client")).return_value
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
        self.recorder.start_record(self.config)
        self.tm.set_random_device_seed.assert_called_once_with(42)
        self.tree.enable_autopilot_batch.assert_called_once()
        self.index.collect_frame_info.assert_called_once_with(42, 2.1, self.tree.tick_data_saving.return_value)
        self.client.stop_recorder.assert_called_once_with()
        self.index.finalize.assert_called_once_with()
        self.tree.destroy.assert_called_once_with()
        self.assert_world_released()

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
            with patch('data_recorder.IndexManager', IndexManager), self.assertRaisesRegex(RuntimeError, 'no server'):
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
        with patch('data_recorder.IndexManager', IndexManager):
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

    def test_shortfall_in_explicit_background_vehicles_fails_before_recording(self):
        self.config['other_vehicles'] = {'count': 4, 'spawn_points': [3]}
        self.tree.vehicle_counts.return_value = {'background': 4, 'configured': 0}
        with patch('data_recorder.IndexManager', IndexManager), self.assertRaisesRegex(RuntimeError, 'requested 5, spawned 4'):
            self.recorder.start_record(self.config, source_bytes=yaml.safe_dump(self.config).encode(),
                                       config_source='file')
        self.client.start_recorder.assert_not_called()
        result = json.loads((Path(self.recorder.base_save_dir) / 'dataset_info.json').read_bytes())
        self.assertEqual(result['background_vehicles'], {'requested': 5, 'spawned': 4})
        self.assertEqual(result['status'], 'failed')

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
        self.assertIsNone(recorder.carla_client)
        self.tree.tick_data_saving.side_effect = RuntimeError('simulated sensor failure')
        with patch('data_recorder.launch', launch), self.assertRaisesRegex(RuntimeError, 'simulated sensor failure'):
            recorder.start_record(self.config)
        self.client.get_trafficmanager.assert_called_once_with(3103)
        self.index.publish_run.assert_any_call(renderer=info)
        self.assertEqual(released, [True])

    def test_sigterm_finishes_current_tick_and_marks_partial(self):
        def stop_after_write(*args, **kwargs):
            self.recorder._signal_handler(signal.SIGTERM, None)
            return {}

        self.tree.tick_data_saving.side_effect = stop_after_write
        with patch('data_recorder.IndexManager', IndexManager), self.assertRaisesRegex(InterruptedError, 'SIGTERM'):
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
        with patch('data_recorder.IndexManager', IndexManager), self.assertRaisesRegex(RuntimeError, 'timed out'):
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
