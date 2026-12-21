import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from config.config_manager import ConfigManager
from tools.quality.town10hd import probe_groups
from tools._batch_reel import select_clips
from tools._reappearance_reel import select_returns
from tools.town10hd_batch import DEFAULT_PLAN, compile_plan, complete_run


class TownBatchTests(unittest.TestCase):
    def test_flow_yaml_preserves_westbound_baseline_and_existing_batch_hashes(self):
        flow = ConfigManager().load_config('config/examples/town10hd_flow.yaml')
        self.assertNotIn('occlusion', flow)
        plan = yaml.safe_load(DEFAULT_PLAN.read_bytes())
        corrected = compile_plan(dict(plan, reappearance=True))
        # Frozen plans compare digests, including YAML key order.
        self.assertEqual([digest for _, _, digest in corrected], [
            '212bee3054f9d65ac08d5cb061071e372a93f91905227a4a599691ba10a85caa',
            '6a656bae63721205abde3d198aa99df7159c0ff2a1a02efa480976f58be17db7',
            '8dc1cfb546e5478554dbd3d4a6c357b5b4fd88ce49d7285423de29b2cd57df08',
        ])
        west = yaml.safe_load(corrected[0][1])
        self.assertEqual(probe_groups(flow), probe_groups(west))
        self.assertEqual(west['actors'], flow['actors'])
        self.assertEqual(west['pedestrians']['crossings'], flow['pedestrians']['crossings'])

    def test_corrected_plan_preserves_routes_and_pins_all_views_and_targets(self):
        plan = yaml.safe_load(DEFAULT_PLAN.read_bytes())
        original = compile_plan(plan)
        corrected = compile_plan(dict(plan, reappearance=True))
        for (route, before, _), (new_route, after, _) in zip(original, corrected, strict=True):
            base = yaml.safe_load(before)
            current = yaml.safe_load(after)
            self.assertEqual(route, new_route)
            self.assertEqual(current['actors'][0], base['actors'][0])
            self.assertEqual(current['recording'], base['recording'])
            self.assertEqual(current['pedestrians']['seed'], route['seed'])
            groups = probe_groups(current)
            self.assertEqual(len({g[0] for g in groups}), 6)
            for group in groups:
                self.assertEqual(set(group[1:]), {'delivery_van', 'traffic_sedan', 'traffic_suv', 'parked_target',
                                                  'crossing_01', 'crossing_02', 'return_01', 'return_02'})

    def test_corrected_clip_includes_pre_occlusion_id_and_geometric_return_of_both_classes(self):
        event = dict(target='car', camera='ego_vehicle/instance_front', before=53, first_geometry=101,
                     complete_hidden_ticks=40, matching_probe_pixels=4, pixels_on_reappearance=37)
        segment = dict(name='west', seed=17, recording='west/record', config_sha256='abc',
                       first_frame=30, last_frame=115, reappearances=[
                           dict(event, kind='vehicle'), dict(event, kind='pedestrian', target='walker')])
        clips = select_returns(segment, set())
        self.assertEqual({c['event']['kind'] for c in clips}, {'vehicle', 'pedestrian'})
        for clip in clips:
            self.assertLess(clip['first_frame'], event['before'])
            self.assertLess(event['first_geometry'], clip['last_frame'])
            self.assertLessEqual(clip['last_frame'], segment['last_frame'])

    def test_compiled_inputs_pin_seeds_control_and_recorded_gate(self):
        inputs = compile_plan(yaml.safe_load(DEFAULT_PLAN.read_bytes()))
        for segment, source, digest in inputs:
            self.assertEqual(hashlib.sha256(source).hexdigest(), digest)
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "capture.yaml"
                path.write_bytes(source)
                config = ConfigManager().load_config(path)
            self.assertEqual(config["recording"]["frame_total"], 2400)
            self.assertEqual(config["recording"]["seed"], segment["seed"])
            self.assertEqual(config["pedestrians"]["seed"], segment["seed"])
            ego = config["actors"][0]
            self.assertEqual(len(ego["sensors"]), 13)
            self.assertNotIn("tm_speed_kmh", ego)
            gate = ego["route"]["waypoints"][1]
            self.assertEqual([gate["x"], -gate["y"]], segment["checkpoint_xy_m"])

    def test_rejected_run_retained_and_auditable(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "record_test"
            run.mkdir()
            source = b"capture"
            digest = hashlib.sha256(source).hexdigest()
            (run / "capture.yaml").write_bytes(source)
            (run / "dataset_info.json").write_text(
                json.dumps({"status": "complete", "config_sha256": digest})
            )
            (run / "batch_validation.json").write_text('{"status":"failed"}')
            self.assertIsNone(complete_run(root, digest, skip_rejected=True))
            self.assertEqual(complete_run(root, digest), run)

    def test_cut_keeps_return_evidence_and_route_checkpoint_in_range(self):
        event = {
            "person": "p",
            "camera": "c",
            "duration_s": 2.0,
            "hss_during_occlusion": {"min": 0, "max": 21, "zero_frames": 17},
            "hidden": [144, 183],
            "after": [190, 250],
            "joint_before": 105,
            "joint_after": 235,
        }
        segment = {
            "name": "north",
            "seed": 5,
            "recording": "north/record",
            "config_sha256": "x",
            "events": [event],
            "first_frame": 100,
            "last_frame": 250,
            "checkpoint_frame": 245,
        }
        observed, route = select_clips([segment])
        self.assertLessEqual(observed["first_frame"], 105)
        self.assertGreaterEqual(observed["last_frame"], 235)
        self.assertEqual(route["last_frame"], 250)

    def test_repeated_viewpoints_include_a_different_hss_response(self):
        long = {
            "person": "walker",
            "camera": "front",
            "duration_s": 3.0,
            "hidden": [100, 159],
            "after": [160, 170],
            "joint_before": 99,
            "joint_after": 161,
            "hss_during_occlusion": {"min": 0, "max": 24, "zero_frames": 50},
        }
        short = long | {
            "duration_s": 0.25,
            "hidden": [60, 64],
            "after": [65, 69],
            "joint_before": 57,
            "joint_after": 65,
            "hss_during_occlusion": {"min": 14, "max": 24, "zero_frames": 0},
        }
        segment = {
            "name": "route",
            "seed": 5,
            "recording": "source",
            "config_sha256": "a",
            "first_frame": 1,
            "last_frame": 2400,
            "checkpoint_frame": 1300,
            "events": [long, long | {"camera": "front_left"}, short],
        }
        clips = select_clips([segment] * 3)[::2]
        self.assertEqual([c["event_index"] for c in clips], [0, 1, 2])
        self.assertEqual(clips[-1]["hss_return_pattern"], "persistent")
        self.assertEqual(clips[-1]["last_frame"], 69)
