"""Shared, simulator-independent recording formats and offline processing.

Use core.publication to select takes, core.recording_reader to align frames
and core.verification to validate archived data. Simulator adapters live in recorder.
"""

from .geometry import Vector3d, Location, Rotation, Transform, BoundingBox
from .types import ObjectLabel
from .logger import setup_logger, get_logger, configure_global_logging

__all__ = [
    'Vector3d',
    'Location',
    'Rotation',
    'Transform',
    'BoundingBox',
    'ObjectLabel',
    'setup_logger',
    'get_logger',
    'configure_global_logging',
]
