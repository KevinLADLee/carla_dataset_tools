import unittest

import numpy as np

from config.config_manager import ConfigManager, ConfigValidationError
from tests.validate_occlusion_recording import Box, bind, events_for


class OcclusionTest(unittest.TestCase):
    def test_desired_speed_is_exclusive_to_traffic_manager_vehicles(self):
        manager = ConfigManager()
        ego = manager.load_profile("pedestrian_occlusion")["actors"][0]
        for settings in ({"parked": True}, {"route": {}}, {"tm_speed_kmh": -1}, {"tm_speed_kmh": True}):
            with self.subTest(settings=settings), self.assertRaises(ConfigValidationError):
                manager._validate_actors([ego | settings], "capture.yaml")

    def test_segment_rejects_objects_behind_target_or_in_adjacent_lane(self):
        box = Box(np.array([4.0, 0.0, 0.0]), np.eye(3), np.ones(3))
        origin = np.zeros(3)
        self.assertTrue(box.blocks(origin, np.array([8.0, 0.0, 0.0])))
        self.assertFalse(box.blocks(origin, np.array([2.0, 0.0, 0.0])))
        self.assertFalse(box.blocks(origin, np.array([8.0, 6.0, 0.0])))
        self.assertFalse(box.blocks(origin, origin))

    def test_event_needs_same_view_and_joint_observations_on_both_sides(self):
        states = ["visible"] * 3 + ["uncertain"] + ["occluded"] * 4 + ["visible"] * 3
        rows = [
            {"frame": i, "people": {"p": {"hss_returns": 3, "views": {"cam": {"state": state}}}}}
            for i, state in enumerate(states)
        ]
        (event,) = events_for(rows, "p", "cam")
        self.assertEqual(event["hidden"], [4, 7])
        rows[7]["people"]["p"]["views"]["cam"]["state"] = "outside"
        self.assertFalse(events_for(rows, "p", "cam"))
        rows[7]["people"]["p"]["views"]["cam"]["state"] = "occluded"
        for row in rows[8:]:
            row["people"]["p"]["hss_returns"] = 0
        self.assertFalse(events_for(rows, "p", "cam"))

    def test_instance_codes_need_uncontested_support(self):
        def observations(matches):
            return {"views": {"cam": {"matches": matches}}}

        frame = {"people": {"near": observations({10: (12, 0.95)}), "far": observations({10: (12, 0.97)})}}
        with self.assertRaisesRegex(ValueError, "unique instance"):
            bind([frame] * 4, ("near", "far"))
        frame["people"]["far"] = observations({17: (11, 0.91)})
        mapping, _ = bind([frame] * 4, ("near", "far"))
        self.assertEqual(mapping, {"near": 10, "far": 17})
