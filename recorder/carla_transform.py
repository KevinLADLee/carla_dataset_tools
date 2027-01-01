"""Reflect Y, pitch and yaw from CARLA into right-handed metres and degrees. Box extents are half lengths."""

import math

import carla
import numpy

from core.geometry import BoundingBox, Location, Rotation, Transform, Vector3d


def carla_location_to_numpy_vec(carla_location: carla.Location) -> numpy.ndarray:
    return carla_vec3d_to_numpy_vec(carla_location)


def carla_location_to_location(carla_location: carla.Location) -> Location:
    return Location(carla_location.x, -carla_location.y, carla_location.z)


def xyz(point):
    return carla_location_to_location(point).to_dict()


def carla_rotation_to_RPY(carla_rotation):
    return carla_rotation.roll, -carla_rotation.pitch, -carla_rotation.yaw


def carla_rotation_to_rotation(carla_rotation: carla.Rotation) -> Rotation:
    roll, pitch, yaw = carla_rotation_to_RPY(carla_rotation)
    return Rotation(roll=roll, pitch=pitch, yaw=yaw)


def carla_transform_to_transform(carla_transform: carla.Transform) -> Transform:
    return Transform(
        carla_location_to_location(carla_transform.location),
        carla_rotation_to_rotation(carla_transform.rotation),
    )


def carla_vec3d_to_numpy_vec(carla_vec3d: carla.Vector3D, left_to_right_hand=True):
    y = -carla_vec3d.y if left_to_right_hand else carla_vec3d.y
    return numpy.array([carla_vec3d.x, y, carla_vec3d.z]).reshape(3, 1)


def carla_vec3d_to_vec3d(carla_vec3d: carla.Vector3D):
    return Vector3d(carla_vec3d.x, -carla_vec3d.y, carla_vec3d.z)


def RPY_to_carla_rotation(roll, pitch, yaw):
    """Build a CARLA rotation from right-handed angles in radians."""
    return carla.Rotation(
        roll=math.degrees(roll), pitch=-math.degrees(pitch), yaw=-math.degrees(yaw)
    )


def rotation_to_carla_rotation(rotation: Rotation):
    return carla.Rotation(roll=rotation.roll, pitch=-rotation.pitch, yaw=-rotation.yaw)


def location_to_carla_location(location: Location):
    return carla.Location(location.x, -location.y, location.z)


def transform_to_carla_transform(transform: Transform):
    return carla.Transform(
        location_to_carla_location(transform.location),
        rotation_to_carla_rotation(transform.rotation),
    )


def create_spawn_point(x=0.0, y=0.0, z=0.0, roll=0.0, pitch=0.0, yaw=0.0):
    return transform_to_carla_transform(
        Transform(Location(x, y, z), Rotation(roll=roll, pitch=pitch, yaw=yaw))
    )


def carla_bbox_to_bbox(carla_bbox: carla.BoundingBox):
    size = carla_bbox.extent
    return BoundingBox(
        carla_location_to_location(carla_bbox.location),
        Vector3d(size.x, size.y, size.z),
        carla_rotation_to_rotation(carla_bbox.rotation),
    )
