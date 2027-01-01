"""Primitive checks for capture configuration values."""

import math


class ConfigValidationError(Exception):
    """Raised when configuration validation fails"""


def require(condition, message):
    if not condition:
        raise ConfigValidationError(message)


def check_fields(value, allowed, path):
    require(isinstance(value, dict), f"{path} must be a mapping")
    for key in value:
        require(key in allowed, f"Unknown configuration field {path}.{key}")


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def boolean(value, path):
    require(type(value) is bool, f"{path} must be a boolean")


def number(value, path, *, minimum=None, integer=False, positive=False):
    require(finite_number(value), f"{path} must be a finite number")
    if integer and not isinstance(value, int):
        raise ConfigValidationError(f"{path} must be an integer")
    if minimum is not None and value < minimum:
        raise ConfigValidationError(f"{path} must be >= {minimum}")
    if positive:
        require(value > 0, f"{path} must be positive")


def check_xyz(point, path):
    """Require all three coordinates for route waypoints and pedestrian endpoints."""
    check_fields(point, set("xyz"), path)
    for axis in "xyz":
        number(point.get(axis), f"{path}.{axis}")


def check_name(value, path, *, seen=None, duplicate=None):
    """Validate one directory component before reserving it among its siblings."""
    if (
        not isinstance(value, str)
        or not value.strip()
        or value in (".", "..")
        or any(c in value for c in ("/", "\\", "\x00"))
    ):
        raise ConfigValidationError(f"{path} must be a non-empty directory name")
    if seen is not None:
        require(value not in seen, f"{path} duplicates {duplicate}")
        seen.add(value)


def check_seed(seed, path):
    number(seed, path, minimum=0, integer=True)
    require(seed <= 2147483647, f"{path} exceeds signed int32")
