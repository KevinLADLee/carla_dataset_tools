import csv
import math
from pathlib import Path

import carla
import cv2 as cv
import numpy as np
import transforms3d

from config.sensor_catalog import RT_DISTANCE_FORMAT, RT_INSTANCE_FORMAT
from core.geometry import Rotation, Transform
from core.rt_distance import write_distance
from recorder.carla_transform import carla_transform_to_transform
from recorder.sensor import Sensor

CARLA_IMAGE_CHANNELS, CARLA_IMAGE_DTYPE, IMAGE_FRAME_ID_FORMAT = 4, "uint8", "{:0>10d}"
# Optical axes (right, down, forward) in the camera body's forward, left, up frame.
OPTICAL_TO_BODY = transforms3d.quaternions.mat2quat(
    np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
)


def _pixels(data, dtype, *channels):
    return np.frombuffer(data.raw_data, dtype=dtype).reshape(
        data.height, data.width, *channels
    )


def _bgra(data):
    return _pixels(data, CARLA_IMAGE_DTYPE, CARLA_IMAGE_CHANNELS)


def _raw_path(save_dir, frame, ext):
    path = Path(save_dir) / "raw" / f"{frame:010d}.{ext}"
    path.parent.mkdir(exist_ok=True)
    return path


def _write_png(save_dir, frame, image):
    filename = IMAGE_FRAME_ID_FORMAT.format(frame) + ".png"
    return {"success": cv.imwrite(f"{save_dir}/{filename}", image), "file": filename}


class CameraBase(Sensor):
    # Some blueprints require a specific converter even if the caller supplies one.
    fixed_converter = None
    data_format = None
    calibration_fields = {}

    def __init__(
        self,
        uid,
        name: str,
        base_save_dir: str,
        parent,
        carla_actor: carla.Sensor,
        color_converter: carla.ColorConverter = None,
    ):
        super().__init__(uid, name, base_save_dir, parent, carla_actor)
        if self.fixed_converter is not None:
            color_converter = self.fixed_converter
        self.color_converter = color_converter

    def save_to_disk_impl(self, save_dir, sensor_data) -> dict:
        if self.color_converter is not None:
            sensor_data.convert(self.color_converter)
        result = _write_png(save_dir, sensor_data.frame, _bgra(sensor_data))
        return self._camera_result(save_dir, result)

    def _camera_result(self, save_dir, result):
        if self.is_first_frame():
            if result["success"]:
                self.save_camera_info(save_dir)
            result["camera_info"] = self.get_camera_info()
        return result

    def save_camera_info(self, save_dir, extra_metadata=None):
        with open(f"{save_dir}/camera_info.csv", "w", encoding="utf-8") as csv_file:
            info = self.get_camera_info()
            writer = csv.DictWriter(csv_file, fieldnames=list(info))
            writer.writeheader()
            writer.writerow(info)
        fmt = self.data_format or dict(
            file_format="png", encoding="bgra8", compression="lossless", bit_depth=32
        )
        metadata = dict(data_format=fmt, camera_info=info, sensor_category="camera")
        if getattr(self, "color_converter", None):
            metadata["color_conversion"] = str(self.color_converter)
        metadata.update(self.calibration_fields)
        if extra_metadata:
            metadata.update(extra_metadata)
        self.save_sensor_metadata(save_dir, metadata)

    def get_camera_info(self):
        """Pinhole intrinsics from the full horizontal field of view in degrees."""
        attrs = self.carla_actor.attributes
        width, height = int(attrs["image_size_x"]), int(attrs["image_size_y"])
        fx = width / (2.0 * math.tan(math.radians(float(attrs["fov"]) / 2.0)))
        return dict(
            width=width, height=height, cx=width / 2.0, cy=height / 2.0, fx=fx, fy=fx
        )

    @staticmethod
    def convert_pose(c_trans) -> Transform:
        trans = carla_transform_to_transform(c_trans)
        quat_camera = transforms3d.quaternions.qmult(
            trans.rotation.get_quaternion(), OPTICAL_TO_BODY
        )
        roll, pitch, yaw = transforms3d.euler.quat2euler(quat_camera)
        return Transform(
            trans.location, Rotation(roll=roll, pitch=pitch, yaw=yaw, radian=True)
        )


class RgbCamera(CameraBase):
    """Pinhole RGB camera with an optional CARLA colour converter."""


class RayTracedLensCamera(CameraBase):
    calibration_fields = {"pose_axes": "x_right_y_down_z_forward"}

    def get_camera_info(self):
        attrs = self.carla_actor.attributes
        width, height = int(attrs["image_size_x"]), int(attrs["image_size_y"])
        fx, fy, cx, cy = (float(attrs[key]) for key in ("fx", "fy", "cx", "cy"))
        info = dict(
            width=width,
            height=height,
            camera_model=attrs["camera_model"],
            fov=float(attrs["fov"]),
            theta_max_deg=float(attrs["theta_max_deg"]),
            distortion_coeffs=[
                float(v) for v in attrs["distortion_coeffs"].split(",") if v.strip()
            ],
            lut=attrs["lut"],
            fx_normalized=fx,
            fy_normalized=fy,
            cx_normalized=cx,
            cy_normalized=cy,
            intrinsics_source="explicit" if fx > 0 else "fov",
        )
        if fx > 0:
            info.update(
                fx=fx * width,
                fy=fy * height if fy > 0 else fx * width,
                cx=cx * width,
                cy=cy * height,
            )
        return info


class RayTracedLensDistanceCamera(RayTracedLensCamera):
    """Preserve the native float32 distance in metres, including sky misses."""

    data_format = RT_DISTANCE_FORMAT

    def save_to_disk_impl(self, save_dir, sensor_data):
        distance = _pixels(sensor_data, np.float32)
        filename = f"{sensor_data.frame:010d}.{self.data_format['file_format']}"
        digest = write_distance(Path(save_dir) / filename, distance)
        return self._camera_result(
            save_dir, dict(success=True, file=filename, raw_sha256=digest)
        )


class RayTracedLensInstanceCamera(RayTracedLensCamera):
    """Store unmodified BGRA channels with the same lens model as the paired RGB."""

    data_format = RT_INSTANCE_FORMAT


class SemanticSegmentationCamera(CameraBase):
    fixed_converter = carla.ColorConverter.CityScapesPalette
    calibration_fields = dict(
        raw_observation=dict(
            format="png",
            encoding="bgra8",
            class_channel="R",
            file="raw/{frame:010d}.png",
        )
    )

    def save_to_disk_impl(self, save_dir, sensor_data):
        # convert(CityScapesPalette) mutates the callback buffer in place.
        raw, path = _bgra(sensor_data), _raw_path(save_dir, sensor_data.frame, "png")
        if not cv.imwrite(str(path), raw):
            raise OSError(f"Failed to write raw semantic tags to {path}")
        result = super().save_to_disk_impl(save_dir, sensor_data)
        return dict(result, raw_file=f"raw/{path.name}")


class DepthCamera(CameraBase):
    """Keep native CARLA depth bytes. The converter describes the file encoding."""

    fixed_converter = carla.ColorConverter.Raw

    def save_to_disk_impl(self, save_dir, sensor_data) -> dict:
        result = _write_png(save_dir, sensor_data.frame, _bgra(sensor_data))
        if result["success"] and self.is_first_frame():
            self.save_camera_info(save_dir)
        return dict(result, encoding="CARLA_Raw_depth_32bit_BGRA")


class InstanceSegmentationCamera(CameraBase):
    """Keep the raw semantic tag (R) and instance code (G + 256*B)."""

    fixed_converter = carla.ColorConverter.Raw


class OpticalFlowCamera(CameraBase):
    MIN_RANGE, MAX_RANGE, UINT16_MAX = -2.0, 2.0, 65535.0
    RANGE_SPAN = MAX_RANGE - MIN_RANGE
    RANGE_TEXT = f"[{MIN_RANGE}, {MAX_RANGE}]"

    def save_to_disk_impl(self, save_dir, sensor_data) -> dict:
        flow_data = _pixels(sensor_data, np.float32, 2)
        raw_path = _raw_path(save_dir, sensor_data.frame, "npy")
        if not np.isfinite(flow_data).all():
            raise ValueError(f"Non-finite optical flow in frame {sensor_data.frame}")
        np.save(raw_path, flow_data, allow_pickle=False)
        # Big-endian uint16 packs each u,v pair as [u high, u low, v high, v low] in BGRA.
        clipped = np.clip(flow_data, self.MIN_RANGE, self.MAX_RANGE)
        scaled = (clipped - self.MIN_RANGE) / self.RANGE_SPAN * self.UINT16_MAX
        packed = scaled.astype(">u2").view(np.uint8)
        result = _write_png(save_dir, sensor_data.frame, packed)
        if result["success"] and self.is_first_frame():
            self.save_optical_flow_metadata(save_dir, flow_data)
        return dict(
            result,
            encoding="16-bit_optical_flow_packed_BGRA",
            raw_file=f"raw/{raw_path.name}",
            shape=flow_data.shape,
            range=self.RANGE_TEXT,
        )

    def save_optical_flow_metadata(self, save_dir, flow_data):
        u, v, motion = flow_data[:, :, 0], flow_data[:, :, 1], "normalized_image_motion"
        raw = dict(
            format="npy",
            dtype="float32",
            channels=["u", "v"],
            units=motion,
            file="raw/{frame:010d}.npy",
        )
        encoding = dict(
            format="16-bit_flow_vectors_packed_in_8bit_BGRA",
            u_channel="B(high_byte),G(low_byte)",
            v_channel="R(high_byte),A(low_byte)",
            range=self.RANGE_TEXT,
            units=motion,
        )
        stats = dict(
            u_range=[float(u.min()), float(u.max())],
            v_range=[float(v.min()), float(v.max())],
            magnitude_mean=float(np.sqrt(u**2 + v**2).mean()),
            shape=flow_data.shape,
        )
        extra = dict(
            raw_observation=raw,
            attributes=dict(self.carla_actor.attributes),
            data_format="png_16bit_packed",
            encoding=encoding,
            flow_statistics=stats,
        )
        self.save_camera_info(save_dir, extra)
