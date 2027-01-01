"""KITTI object colors and field order shared by the 2D and 3D viewers."""

import numpy as np

KITTI_COLORS = {
    "Car": (0.0, 0.0, 1.0),
    "Pedestrian": (1.0, 0.0, 0.0),
    "Cyclist": (0.0, 1.0, 0.0),
    "Van": (0.0, 0.5, 1.0),
    "Truck": (0.5, 0.0, 0.5),
    "Person_sitting": (1.0, 0.5, 0.0),
    "Tram": (0.5, 0.5, 0.5),
    "Misc": (0.5, 0.5, 0.0),
    "DontCare": (0.3, 0.3, 0.3),
}
KITTI_COLORS_BGR = {
    name: tuple(round(v * 255) for v in reversed(rgb))
    for name, rgb in KITTI_COLORS.items()
}


def parse_label(fields, *, strict=False):
    """Read a KITTI object. Dimensions are H/W/L and location is the camera-space bottom center."""
    if strict:
        if len(fields) not in (15, 16):
            raise ValueError("expected 15 fields and an optional score")
        values = list(map(float, fields[1:]))
        if not np.isfinite(values).all():
            raise ValueError("non-finite label value")
        truncated, occluded = values[0], int(fields[2])
        geometry = values[2:14]
    else:
        # The 3D viewer ignores supplemental fields, including the score.
        truncated, occluded = float(fields[1]), int(fields[2])
        geometry = list(map(float, fields[3:15]))
    return dict(
        type=fields[0],
        truncated=truncated,
        occluded=occluded,
        alpha=geometry[0],
        bbox_2d=geometry[1:5],
        dimensions=geometry[5:8],
        location=geometry[8:11],
        rotation_y=geometry[11],
    )
