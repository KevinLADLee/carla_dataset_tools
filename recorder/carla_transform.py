"""Convert between CARLA's left-handed world and the dataset's right-handed geometry.

Both use meters and degrees. Reflect the Y axis for positions and vectors,
and reverse pitch and yaw for rotations. Bounding box extents are half lengths.
"""
import math

import carla
import numpy

from core.geometry import BoundingBox, Location, Rotation, Transform, Vector3d


def carla_location_to_numpy_vec(carla_location: carla.Location) -> numpy.ndarray:
    return numpy.array([[
        carla_location.x,
        -carla_location.y,
        carla_location.z
    ]]).reshape(3, 1)


def carla_location_to_location(carla_location: carla.Location) -> Location:
    return Location(carla_location.x,
                    -carla_location.y,
                    carla_location.z)


def carla_rotation_to_RPY(carla_rotation):
    """Return roll, pitch and yaw in degrees."""
    roll = carla_rotation.roll
    pitch = -carla_rotation.pitch
    yaw = -carla_rotation.yaw

    return (roll, pitch, yaw)


def carla_rotation_to_rotation(carla_rotation: carla.Rotation) -> Rotation:
    roll, pitch, yaw = carla_rotation_to_RPY(carla_rotation)
    return Rotation(roll=roll, pitch=pitch, yaw=yaw)


def carla_transform_to_transform(carla_transform: carla.Transform) -> Transform:
    location = carla_location_to_location(carla_transform.location)
    rotation = carla_rotation_to_rotation(carla_transform.rotation)
    return Transform(location, rotation)


def carla_vec3d_to_numpy_vec(carla_vec3d: carla.Vector3D, left_to_right_hand=True):
    if left_to_right_hand:
        return numpy.array([[
            carla_vec3d.x,
            -carla_vec3d.y,
            carla_vec3d.z
        ]]).reshape(3, 1)
    else:
        return numpy.array([[
            carla_vec3d.x,
            carla_vec3d.y,
            carla_vec3d.z
        ]]).reshape(3, 1)


def carla_vec3d_to_vec3d(carla_vec3d: carla.Vector3D):
    return Vector3d(x=carla_vec3d.x, y=-carla_vec3d.y, z=carla_vec3d.z)


def RPY_to_carla_rotation(roll, pitch, yaw):
    """Build a CARLA rotation from right-handed angles in radians."""
    return carla.Rotation(roll=math.degrees(roll),
                          pitch=-math.degrees(pitch),
                          yaw=-math.degrees(yaw))


def rotation_to_carla_rotation(rotation: Rotation):
    return carla.Rotation(roll=rotation.roll,
                          pitch=-rotation.pitch,
                          yaw=-rotation.yaw)


def location_to_carla_location(location: Location):
    return carla.Location(location.x, -location.y, location.z)


def transform_to_carla_transform(transform: Transform):
    carla_location = location_to_carla_location(transform.location)
    carla_rotation = rotation_to_carla_rotation(transform.rotation)
    return carla.Transform(carla_location, carla_rotation)


def carla_bbox_to_bbox(carla_bbox: carla.BoundingBox):
    location = carla_location_to_location(carla_bbox.location)
    rotation = carla_rotation_to_rotation(carla_bbox.rotation)
    extent = Vector3d(carla_bbox.extent.x,
                      carla_bbox.extent.y,
                      carla_bbox.extent.z)
    return BoundingBox(location, extent, rotation)
