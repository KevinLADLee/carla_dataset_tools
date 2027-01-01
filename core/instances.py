"""CARLA 1.0 raw instance segmentation in OpenCV BGR(A) channel order."""

import numpy as np


def instance_ids(pixels):
    """Return uint16 image instance codes for an image or a selection of pixels."""
    if pixels.dtype != np.uint8 or pixels.ndim < 2 or pixels.shape[-1] not in (3, 4):
        raise ValueError("Expected uint8 BGR or BGRA instance pixels")
    return (pixels[..., 0].astype(np.uint16) << 8) | pixels[..., 1]
