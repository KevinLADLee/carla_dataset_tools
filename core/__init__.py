"""Simulator-independent recording formats and offline processing."""

from .geometry import BoundingBox, Location, Rotation, Transform, Vector3d
from .logger import configure_global_logging, get_logger, setup_logger
from .types import ObjectLabel

__all__ = [
    "Vector3d",
    "Location",
    "Rotation",
    "Transform",
    "BoundingBox",
    "ObjectLabel",
    "setup_logger",
    "get_logger",
    "configure_global_logging",
]


def check(condition, message):
    if not condition:
        raise ValueError(message)
