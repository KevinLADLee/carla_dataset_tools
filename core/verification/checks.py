"""Common value checks for CARLA manifests and blueprint attributes."""
import math


def check(condition, message):
    if not condition:
        raise ValueError(message)


def compare_attribute(expected, actual):
    if isinstance(expected, bool):
        return str(actual).lower() == str(expected).lower()
    if isinstance(expected, (int, float)):
        return math.isclose(float(actual), expected, rel_tol=1e-5, abs_tol=1e-6)
    return str(actual) == str(expected)


def invalid_constant(value):
    raise ValueError(f'Non-finite manifest value: {value}')
