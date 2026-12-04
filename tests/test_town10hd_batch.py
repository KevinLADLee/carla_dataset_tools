import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from config.config_manager import ConfigManager
from tools._batch_reel import select_clips
from tools.town10hd_batch import DEFAULT_PLAN, compile_plan, complete_run


class TownBatchTests(unittest.TestCase):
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
