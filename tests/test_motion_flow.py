import unittest

import numpy as np

from core.optical_flow import pixel_displacements


class MotionFlowTests(unittest.TestCase):
    def test_normalized_right_up_components_to_top_left_pixels(self):
        raw = np.zeros((20, 64, 2), np.float32)
        raw[2, 3] = (.25, -.5)
        displacement = pixel_displacements(raw)
        np.testing.assert_array_equal(displacement[2, 3], [8, 5])
        np.testing.assert_array_equal(raw[2, 3], [.25, -.5])
        self.assertEqual(displacement.dtype, np.float32)
