"""Exercise the README workflow without starting CARLA."""

import unittest
from pathlib import Path
from unittest.mock import patch

import demo


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.recorder = self.enterContext(patch("demo.DataRecorder"))
        self.run_dir = Path("raw_data/this run")
        self.recorder.return_value.record.return_value = self.run_dir
        self.verify = self.enterContext(patch("demo.verify_recording"))
        self.recording = self.enterContext(patch("demo.Recording"))
        self.render = self.enterContext(patch("demo.render"))
        self.enterContext(patch("builtins.print"))

    def test_demo_verifies_the_original_request_and_previews_only_this_run(self):
        def verify(run, scene):
            self.assertEqual(run, self.run_dir)
            request = self.recorder.return_value.record.call_args.args[0]
            self.assertEqual(request.source_bytes, scene.read_bytes())
            self.assertEqual(request.config["recording"]["frame_total"], 60)
            return {"passed": True, "verified_frame_groups": 60}

        self.verify.side_effect = verify
        demo.main([])
        self.recording.assert_called_once_with(self.run_dir)
        self.assertEqual(self.render.call_args.args[1], self.run_dir / "preview.mp4")

    def test_failed_verification_stops_before_preview(self):
        self.verify.return_value = {"passed": False, "error": "Missing frame"}
        with self.assertRaisesRegex(SystemExit, "Missing frame"):
            demo.main(["--duration", "5", "--weather", "HardRainNoon"])
        plan = self.recorder.return_value.record.call_args.args[0].config["recording"]
        self.assertEqual(plan["frame_total"], 100)
        self.assertEqual(plan["weather"], "HardRainNoon")
        self.render.assert_not_called()
