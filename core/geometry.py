"""Right-handed geometry used by recorded poses, world labels and offline readers."""

import math

import numpy as np
from transforms3d import euler

POSE_FIELDS = ("x", "y", "z", "roll", "pitch", "yaw")


def pose_components(row):
    """CSV poses and calibration JSON both use degrees and metres. Keep XYZ in float64."""
    angles = {axis: float(row[axis]) for axis in ("roll", "pitch", "yaw")}
    xyz = np.array([float(row[axis]) for axis in "xyz"])
    return Rotation(**angles).get_rotation_matrix(), xyz


class Vector3d:
    def __init__(self, x: float, y: float, z: float):
        self.x, self.y, self.z = x, y, z

    def get_vector(self):
        return np.array([self.x, self.y, self.z], dtype=np.float32).reshape(3, 1)

    def to_dict(self, prefix="") -> dict:
        return {f"{prefix}{axis}": getattr(self, axis) for axis in "xyz"}

    def to_str(self, name="Vector3d"):
        return f"{name}(x={self.x}, y={self.y}, z={self.z})"

    def __eq__(self, other):
        return np.allclose(self.get_vector(), other.get_vector())

    def __str__(self):
        return self.to_str()


class Location(Vector3d):
    def __str__(self):
        return self.to_str("Location")


class Rotation:
    def __init__(self, *, pitch=0.0, yaw=0.0, roll=0.0, radian=False):
        # Store angles in degrees, ordered as expected by transforms3d.
        angles = roll, pitch, yaw
        self.roll, self.pitch, self.yaw = (
            (math.degrees(float(a)) for a in angles) if radian else angles
        )

    def _radians(self):
        return map(math.radians, (self.roll, self.pitch, self.yaw))

    def get_quaternion(self):
        return euler.euler2quat(*self._radians())

    def get_rotation_matrix(self):
        return euler.euler2mat(*self._radians())

    def to_dict(self) -> dict:
        return dict(roll=self.roll, pitch=self.pitch, yaw=self.yaw)

    def __eq__(self, other):
        return np.allclose(self.get_rotation_matrix(), other.get_rotation_matrix())

    def __str__(self):
        return f"Rotation(pitch={self.pitch}, yaw={self.yaw}, roll={self.roll})"


class Transform:
    def __init__(self, location: Location, rotation: Rotation):
        self.location, self.rotation = location, rotation

    def to_dict(self):
        return self.location.to_dict() | self.rotation.to_dict()

    @staticmethod
    def create_transform_from_matrix(trans_mat: np.array):
        # Keep serialized world labels independent of NumPy's pickle types.
        return Transform.create_transform_from_Rt(
            trans_mat[:3, :3], tuple(map(float, trans_mat[:3, 3]))
        )

    @staticmethod
    def create_transform_from_Rt(r_mat: np.array, t_vec: np.array):
        roll, pitch, yaw = euler.mat2euler(r_mat)
        return Transform(
            Location(t_vec[0], t_vec[1], t_vec[2]),
            Rotation(roll=roll, pitch=pitch, yaw=yaw, radian=True),
        )

    def get_matrix(self):
        matrix = np.eye(4)
        matrix[:3, 3:] = self.location.get_vector()
        matrix[:3, :3] = self.rotation.get_rotation_matrix()
        return matrix

    def get_inverse_matrix(self):
        return np.linalg.inv(self.get_matrix())

    def get_forward_vector(self):
        return self.rotation.get_rotation_matrix()[:, 0:1]

    def get_up_vector(self):
        return self.rotation.get_rotation_matrix()[:, 2:3]

    @staticmethod
    def _apply(matrix, point):
        homogeneous = np.vstack((point.get_vector(), [[1]]))
        return Vector3d(*(matrix @ homogeneous)[:3, 0])

    def transform(self, point: Vector3d):
        return self._apply(self.get_matrix(), point)

    def inv_transform(self, point: Vector3d):
        return self._apply(self.get_inverse_matrix(), point)

    def __eq__(self, other):
        return self.location == other.location and self.rotation == other.rotation

    def __str__(self):
        return f"Transform({self.location}, {self.rotation})"


class BoundingBox:
    def __init__(self, location: Location, extent: Vector3d, rotation=Rotation()):
        self.location, self.extent, self.rotation = location, extent, rotation

    def to_open3d(self, color=None):
        # Dataset loading and offline verification do not require the 3D viewer.
        import open3d as o3d

        # CARLA extents are half lengths, Open3D expects full side lengths.
        bbox = o3d.geometry.OrientedBoundingBox(
            self.location.get_vector(),
            self.rotation.get_rotation_matrix(),
            2.0 * self.extent.get_vector(),
        )
        bbox.color = [0.5, 0.5, 0.5] if color is None else color
        return bbox

    def __str__(self):
        return f"BoundingBox({self.location}, {self.extent.to_str(name='Extent')})"
