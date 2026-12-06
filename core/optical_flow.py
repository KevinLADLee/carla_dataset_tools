"""CARLA 1.0 motion vectors in image coordinates."""

import numpy as np


def pixel_displacements(raw):
    """Convert one raw H×W×2 float32 frame to (right, down) displacements in pixels.

    At each current pixel, the vector is the current minus previous image
    position. The native axes are right/up in a viewport spanning two units.
    """
    if raw.ndim != 3 or raw.shape[-1] != 2 or raw.dtype != np.float32:
        raise ValueError('Expected a CARLA H×W×2 float32 motion field')
    height, width = raw.shape[:2]
    return raw * np.array([width / 2, -height / 2], dtype=np.float32)
