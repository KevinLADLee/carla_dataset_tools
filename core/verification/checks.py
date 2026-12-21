"""Common value checks for CARLA manifests and blueprint attributes."""
import math

from core.index_checkpoint import invalid_constant as invalid_constant


def check(condition, message):
    if not condition:
        raise ValueError(message)


def compare_attribute(expected, actual):
    if isinstance(expected, bool):
        return str(actual).lower() == str(expected).lower()
    if isinstance(expected, (int, float)):
        return math.isclose(float(actual), expected, rel_tol=1e-5, abs_tol=1e-6)
    return str(actual) == str(expected)


def check_visibility_rays(rays, width, height, label):
    """Validate pixel indices before any image lookup, including NumPy's negative indices."""
    check(isinstance(rays, list), f'{label}: expected a ray list')
    for ray in rays:
        check(isinstance(ray, list) and len(ray) == 7, f'{label}: malformed ray')
        u, v, tag, inside, *xyz = ray
        check(type(u) is int and type(v) is int and 0 <= u < width and 0 <= v < height,
              f'{label}: invalid ray pixel ({u}, {v})')
        if tag is None:
            check(inside is False and xyz == [None] * 3, f'{label}: invalid ray miss')
        else:
            check(type(tag) is int and tag >= 0 and type(inside) is bool
                  and all(type(x) in (float, int) and math.isfinite(x) for x in xyz), f'{label}: invalid ray hit')
