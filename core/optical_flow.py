"""CARLA 1.0 motion vectors in image coordinates."""

import numpy as np


def pixel_displacements(raw):
    """Convert current minus previous motion from a two-unit right/up viewport to right/down pixels."""
    if raw.ndim != 3 or raw.shape[-1] != 2 or raw.dtype != np.float32:
        raise ValueError("Expected a CARLA H×W×2 float32 motion field")
    height, width = raw.shape[:2]
    return raw * np.array([width / 2, -height / 2], dtype=np.float32)
