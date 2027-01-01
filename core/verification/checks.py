"""Common value checks for CARLA manifests and blueprint attributes."""

import json
import math
from functools import lru_cache

from config.validation import finite_number
from core import check as check
from core.index_checkpoint import invalid_constant as invalid_constant


@lru_cache(maxsize=32)
def sensor_metadata(contents):
    """Reuse parsed, read-only calibrations. A same-size edit must invalidate the cache."""
    return json.loads(contents)


def compare_attribute(expected, actual):
    if isinstance(expected, bool):
        return str(actual).lower() == str(expected).lower()
    if isinstance(expected, (int, float)):
        return math.isclose(float(actual), expected, rel_tol=1e-5, abs_tol=1e-6)
    return str(actual) == str(expected)


def check_visibility_rays(rays, width, height, label):
    """Validate pixel indices before any image lookup, including NumPy's negative indices."""
    check(isinstance(rays, list), f"{label}: expected a ray list")
    for ray in rays:
        check(isinstance(ray, list) and len(ray) == 7, f"{label}: malformed ray")
        u, v, tag, inside, *xyz = ray
        check(
            type(u) is int and type(v) is int and 0 <= u < width and 0 <= v < height,
            f"{label}: invalid ray pixel ({u}, {v})",
        )
        if tag is None:
            check(inside is False and xyz == [None] * 3, f"{label}: invalid ray miss")
        else:
            check(
                type(tag) is int
                and tag >= 0
                and type(inside) is bool
                and all(map(finite_number, xyz)),
                f"{label}: invalid ray hit",
            )
