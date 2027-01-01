"""Write CARLA point buffers as binary PLY in dataset coordinates."""

import numpy as np
import transforms3d
from plyfile import PlyData, PlyElement

from core.geometry import Rotation, Transform
from recorder.sensor import Sensor


class _PointCloud(Sensor):
    # The native records already match PLY field order. Copy once because
    # CARLA owns the callback buffer and we need to reflect the Y axis.
    xyz = [("x", "f4"), ("y", "f4"), ("z", "f4")]
    point_dtype: np.dtype

    def save_to_disk_impl(self, save_dir, sensor_data) -> dict:
        points = np.frombuffer(sensor_data.raw_data, dtype=self.point_dtype).copy()
        points["y"] *= -1
        filename = f"{sensor_data.frame:0>10d}.ply"
        PlyData([PlyElement.describe(points, "vertex")]).write(f"{save_dir}/{filename}")
        if self.is_first_frame():
            self._save_metadata(save_dir)
        return {"success": True, "file": filename, "points_count": len(points)}

    def get_transform(self) -> Transform:
        """Canonicalize Euler angles via the quaternion for KITTI labels."""
        trans = super().get_transform()
        roll, pitch, yaw = transforms3d.euler.quat2euler(
            trans.rotation.get_quaternion()
        )
        return Transform(
            trans.location, Rotation(roll=roll, pitch=pitch, yaw=yaw, radian=True)
        )


class Lidar(_PointCloud):
    point_dtype = np.dtype(_PointCloud.xyz + [("intensity", "f4")])

    def _save_metadata(self, save_dir):
        self.save_lidar_metadata(self.save_dir)

    def save_lidar_metadata(self, save_dir):
        attrs = self.carla_actor.attributes
        fields = (
            "channels",
            "range",
            "points_per_second",
            "rotation_frequency",
            "upper_fov",
            "lower_fov",
            "horizontal_fov",
            "horizontal_resolution",
        )
        casts = dict(channels=int, points_per_second=int)
        config = {
            key: casts.get(key, float)(attrs[key]) for key in fields if key in attrs
        }
        fmt = dict(
            file_format="ply",
            point_format="xyz_intensity",
            data_type="float32",
            coordinate_system="right_handed_y_negated",
        )
        self.save_sensor_metadata(
            save_dir,
            dict(data_format=fmt, lidar_config=config, sensor_category="lidar"),
        )


class SemanticLidar(_PointCloud):
    # Preserve the full uint32 object ID and tag without a floating-point conversion.
    point_dtype = np.dtype(
        _PointCloud.xyz + [("cos_angle", "f4"), ("obj_idx", "u4"), ("obj_tag", "u4")]
    )

    def _save_metadata(self, save_dir):
        fmt = dict(
            file_format="ply",
            point_format="xyz_cos_angle_obj_idx_obj_tag",
            coordinate_system="right_handed_y_negated",
            object_index_type="uint32",
            semantic_tag_type="uint32",
        )
        self.save_sensor_metadata(
            save_dir, dict(sensor_category="lidar", data_format=fmt)
        )
