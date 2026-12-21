"""Primitive checks for capture configuration values."""
import math


class ConfigValidationError(Exception):
    """Raised when configuration validation fails"""
    pass


def check_fields(value, allowed, path):
    if not isinstance(value, dict):
        raise ConfigValidationError(f"{path} must be a mapping")
    for key in value:
        if key not in allowed:
            raise ConfigValidationError(f"Unknown configuration field {path}.{key}")


def number(value, path, *, minimum=None, integer=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ConfigValidationError(f"{path} must be a finite number")
    if integer and not isinstance(value, int):
        raise ConfigValidationError(f"{path} must be an integer")
    if minimum is not None and value < minimum:
        raise ConfigValidationError(f"{path} must be >= {minimum}")


def check_name(value, path):
    if (not isinstance(value, str) or not value.strip() or value in ('.', '..')
            or any(c in value for c in ('/', '\\', '\x00'))):
        raise ConfigValidationError(f"{path} must be a non-empty directory name")


def check_seed(seed, path):
    number(seed, path, minimum=0, integer=True)
    if seed > 2147483647:
        raise ConfigValidationError(f'{path} exceeds signed int32')
