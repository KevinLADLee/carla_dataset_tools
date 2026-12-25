#!/usr/bin/python3
from pathlib import Path
import csv
import carla
import cv2 as cv
import numpy as np
import transforms3d
import math

from config.sensor_catalog import RT_DISTANCE_FORMAT, RT_INSTANCE_FORMAT
from core.geometry import Transform, Rotation
from core.rt_distance import write_distance
from recorder.carla_transform import carla_transform_to_transform
from recorder.sensor import Sensor

# Camera constants
CARLA_IMAGE_CHANNELS = 4  # BGRA format: Blue, Green, Red, Alpha
CARLA_IMAGE_DTYPE = 'uint8'  # Standard CARLA image data type
IMAGE_FRAME_ID_FORMAT = '{:0>10d}'  # Format for frame ID in filenames
# Optical axes (right, down, forward) in the camera body's forward, left, up frame.
OPTICAL_TO_BODY = transforms3d.quaternions.mat2quat(np.array([
    [0, 0, 1],
    [-1, 0, 0],
    [0, -1, 0],
]))


class CameraBase(Sensor):
    def __init__(self,
                 uid,
                 name: str,
                 base_save_dir: str,
                 parent,
                 carla_actor: carla.Sensor,
                 color_converter: carla.ColorConverter = None):
        super().__init__(uid, name, base_save_dir, parent, carla_actor)
        self.color_converter = color_converter

    def save_to_disk_impl(self, save_dir, sensor_data) -> dict:
        """
        Save camera image to disk

        Args:
            save_dir: Directory to save data
            sensor_data: Camera sensor data from CARLA (contains sensor_data.frame)

        Returns:
            dict: {'success': bool, 'file': str, 'camera_info': dict}
        """
        # Convert to target color template
        if self.color_converter is not None:
            sensor_data.convert(self.color_converter)

        # Convert raw data to numpy array, image type is 'bgra8'
        carla_image_data_array = np.frombuffer(sensor_data.raw_data, dtype=CARLA_IMAGE_DTYPE).reshape(
            sensor_data.height, sensor_data.width, CARLA_IMAGE_CHANNELS
        )

        # Generate filename using absolute frame ID from sensor_data
        filename = "{}.png".format(IMAGE_FRAME_ID_FORMAT.format(sensor_data.frame))
        filepath = "{}/{}".format(save_dir, filename)

        # Save image to [RAW_DATA_PATH]/.../[ID]_[SENSOR_TYPE]/[FRAME_ID].png
        success = cv.imwrite(filepath, carla_image_data_array)

        if success and self.is_first_frame():
            self.save_camera_info(save_dir)

        # Prepare return info
        result = {
            'success': success,
            'file': filename
        }

        # Add camera info on first frame
        if self.is_first_frame():
            result['camera_info'] = self.get_camera_info()

        return result

    def save_camera_info(self, save_dir, extra_metadata=None):
        with open('{}/camera_info.csv'.format(save_dir), 'w', encoding='utf-8') as csv_file:
            camera_info = self.get_camera_info()
            writer = csv.DictWriter(csv_file, fieldnames=list(camera_info))
            writer.writeheader()
            writer.writerow(camera_info)

        # Also save as metadata JSON
        additional_metadata = {
            'data_format': {
                'file_format': 'png',
                'encoding': 'bgra8',
                'compression': 'lossless',
                'bit_depth': 32
            },
            'camera_info': camera_info,
            'sensor_category': 'camera'
        }

        # Add camera-specific metadata
        if hasattr(self, 'color_converter') and self.color_converter:
            additional_metadata['color_conversion'] = str(self.color_converter)

        if extra_metadata:
            additional_metadata.update(extra_metadata)
        self.save_sensor_metadata(save_dir, additional_metadata)

    def get_camera_info(self):
        camera_width = int(self.carla_actor.attributes['image_size_x'])
        camera_height = int(self.carla_actor.attributes['image_size_y'])

        # CARLA camera calibration formula
        # focal = w / (2.0 * tan(fov / 2))
        # Note: FOV is the FULL field of view angle, we need the HALF-angle for tan()
        fov_deg = float(self.carla_actor.attributes['fov'])
        fov_half_rad = math.radians(fov_deg / 2.0)  # Convert half FOV to radians
        fx = camera_width / (2.0 * math.tan(fov_half_rad))

        return {
            'width': camera_width,
            'height': camera_height,
            'cx': camera_width / 2.0,
            'cy': camera_height / 2.0,
            'fx': fx,
            'fy': fx
        }

    @staticmethod
    def convert_pose(c_trans) -> Transform:
        trans = carla_transform_to_transform(c_trans)
        quat_camera = transforms3d.quaternions.qmult(trans.rotation.get_quaternion(), OPTICAL_TO_BODY)
        roll, pitch, yaw = transforms3d.euler.quat2euler(quat_camera)
        return Transform(trans.location, Rotation(roll=math.degrees(roll),
                                                  pitch=math.degrees(pitch),
                                                  yaw=math.degrees(yaw)))


class RgbCamera(CameraBase):
    def __init__(self, uid, name: str, base_save_dir: str, parent, carla_actor: carla.Sensor,
                 color_converter: carla.ColorConverter = None):
        super().__init__(uid, name, base_save_dir, parent, carla_actor, color_converter)


class RayTracedLensCamera(CameraBase):
    """Shared optical calibration for RGB, metric ray distance and instance images."""
    data_format = None

    def save_camera_info(self, save_dir):
        extra = {'pose_axes': 'x_right_y_down_z_forward'}
        if self.data_format is not None:
            extra['data_format'] = self.data_format
        super().save_camera_info(save_dir, extra)

    def get_camera_info(self):
        attrs = self.carla_actor.attributes
        width, height = int(attrs['image_size_x']), int(attrs['image_size_y'])
        info = {
            'width': width, 'height': height, 'camera_model': attrs['camera_model'],
            'fov': float(attrs['fov']), 'theta_max_deg': float(attrs['theta_max_deg']),
            'distortion_coeffs': [float(v) for v in attrs['distortion_coeffs'].split(',') if v.strip()],
            'lut': attrs['lut'],
        }
        for key in ('fx', 'fy', 'cx', 'cy'):
            info[f'{key}_normalized'] = float(attrs[key])
        if info['fx_normalized'] > 0:
            info['intrinsics_source'] = 'explicit'
            info['fx'] = info['fx_normalized'] * width
            info['fy'] = info['fy_normalized'] * height if info['fy_normalized'] > 0 else info['fx']
            info['cx'] = info['cx_normalized'] * width
            info['cy'] = info['cy_normalized'] * height
        else:
            info['intrinsics_source'] = 'fov'
        return info


class RayTracedLensDistanceCamera(RayTracedLensCamera):
    """Preserve the native float32 distance in metres, including sky misses."""
    data_format = RT_DISTANCE_FORMAT

    def save_to_disk_impl(self, save_dir, sensor_data):
        distance = np.frombuffer(sensor_data.raw_data, dtype=np.float32).reshape(
            sensor_data.height, sensor_data.width)
        filename = f"{sensor_data.frame:010d}.{self.data_format['file_format']}"
        digest = write_distance(Path(save_dir) / filename, distance)
        result = {'success': True, 'file': filename, 'raw_sha256': digest}
        if self.is_first_frame():
            self.save_camera_info(save_dir)
            result['camera_info'] = self.get_camera_info()
        return result


class RayTracedLensInstanceCamera(RayTracedLensCamera):
    """Store unmodified BGRA channels with the same lens model as the paired RGB."""
    data_format = RT_INSTANCE_FORMAT


class SemanticSegmentationCamera(CameraBase):
    """Preserve raw class tags and the palette image used by label_tools."""
    def __init__(self, uid, name: str, base_save_dir: str, parent, carla_actor: carla.Sensor,
                 color_converter: carla.ColorConverter = None):
        # Use CityScapesPalette for semantic segmentation with proper color mapping
        color_converter = carla.ColorConverter.CityScapesPalette
        super().__init__(uid, name, base_save_dir, parent, carla_actor, color_converter)


    def save_to_disk_impl(self, save_dir, sensor_data):
        # convert(CityScapesPalette) mutates the callback buffer in place.
        raw = np.frombuffer(sensor_data.raw_data, dtype=np.uint8).reshape(
            sensor_data.height, sensor_data.width, CARLA_IMAGE_CHANNELS
        )
        raw_file = Path('raw') / f'{sensor_data.frame:010d}.png'
        raw_path = Path(save_dir) / raw_file
        raw_path.parent.mkdir(exist_ok=True)
        if not cv.imwrite(str(raw_path), raw):
            raise OSError(f'Failed to write raw semantic tags to {raw_path}')
        result = super().save_to_disk_impl(save_dir, sensor_data)
        result['raw_file'] = raw_file.as_posix()
        return result

    def save_camera_info(self, save_dir):
        super().save_camera_info(save_dir, {
            'raw_observation': {'format': 'png', 'encoding': 'bgra8', 'class_channel': 'R',
                                'file': 'raw/{frame:010d}.png'},
        })


class DepthCamera(CameraBase):
    def __init__(self, uid, name: str, base_save_dir: str, parent, carla_actor: carla.Sensor,
                 color_converter: carla.ColorConverter = None):
        # Use CARLA Raw converter which encodes depth in BGRA format
        color_converter = carla.ColorConverter.Raw
        super().__init__(uid, name, base_save_dir, parent, carla_actor, color_converter)

    def save_to_disk_impl(self, save_dir, sensor_data) -> dict:
        """
        Save depth camera data to disk using CARLA Raw encoding in PNG format

        Args:
            save_dir: Directory to save data
            sensor_data: Depth camera sensor data from CARLA (contains sensor_data.frame)

        Returns:
            dict: {'success': bool, 'file': str}
        """
        # CARLA Raw converter already encodes depth information in BGRA format
        # Save directly as PNG - this preserves the full depth encoding from CARLA
        carla_image_data_array = np.frombuffer(sensor_data.raw_data, dtype=CARLA_IMAGE_DTYPE).reshape(
            sensor_data.height, sensor_data.width, CARLA_IMAGE_CHANNELS
        )

        # Generate filename using absolute frame ID from sensor_data
        filename = "{}.png".format(IMAGE_FRAME_ID_FORMAT.format(sensor_data.frame))
        filepath = "{}/{}".format(save_dir, filename)

        # Save PNG with CARLA's depth encoding preserved
        import cv2 as cv
        success = cv.imwrite(filepath, carla_image_data_array)

        if success and self.is_first_frame():
            self.save_camera_info(save_dir)

        return {
            'success': success,
            'file': filename,
            'encoding': 'CARLA_Raw_depth_32bit_BGRA'
        }


class InstanceSegmentationCamera(CameraBase):
    """Keep the raw semantic tag (R) and instance code (G + 256*B)."""
    def __init__(self, uid, name: str, base_save_dir: str, parent, carla_actor: carla.Sensor,
                 color_converter: carla.ColorConverter = None):
        color_converter = carla.ColorConverter.Raw
        super().__init__(uid, name, base_save_dir, parent, carla_actor, color_converter)


class OpticalFlowCamera(CameraBase):
    # Optical flow constants
    MIN_RANGE = -2.0  # Minimum optical flow value
    MAX_RANGE = 2.0  # Maximum optical flow value
    RANGE_SPAN = MAX_RANGE - MIN_RANGE  # Total range span (4.0)
    UINT16_MAX = 65535.0  # Maximum value for 16-bit unsigned integer

    def __init__(self, uid, name: str, base_save_dir: str, parent, carla_actor: carla.Sensor,
                 color_converter: carla.ColorConverter = None):
        super().__init__(uid, name, base_save_dir, parent, carla_actor, color_converter)

    def save_to_disk_impl(self, save_dir, sensor_data) -> dict:
        """
        Save optical flow camera data to disk using PNG format

        Args:
            save_dir: Directory to save data
            sensor_data: Optical flow camera sensor data from CARLA (contains sensor_data.frame)

        Returns:
            dict: {'success': bool, 'file': str}
        """
        # Optical flow data is encoded as 2D vectors (u,v) in BGRA format
        # Each pixel contains flow vector in range [-2, 2]
        flow_data = np.frombuffer(sensor_data.raw_data, dtype=np.float32)
        flow_data = flow_data.reshape((sensor_data.height, sensor_data.width, 2))

        raw_file = Path('raw') / f'{sensor_data.frame:010d}.npy'
        raw_path = Path(save_dir) / raw_file
        raw_path.parent.mkdir(exist_ok=True)
        if not np.isfinite(flow_data).all():
            raise ValueError(f'Non-finite optical flow in frame {sensor_data.frame}')
        np.save(raw_path, flow_data, allow_pickle=False)

        # Quantize the secondary PNG representation. Raw observations keep all bits.
        # Using formula: uint16_value = ((flow_value + 2) / 4) * 65535
        flow_16bit = ((np.clip(flow_data, self.MIN_RANGE, self.MAX_RANGE) - self.MIN_RANGE) / self.RANGE_SPAN *
                      self.UINT16_MAX).astype(np.uint16)

        # Create BGRA image (2 channels of 16-bit flow data stored in 4 channels of 8-bit)
        # Pack u and v components into BGRA format
        flow_bgra = np.zeros((sensor_data.height, sensor_data.width, 4), dtype=np.uint8)

        # Pack 16-bit u,v into 8-bit BGRA channels
        # u component: high byte in B, low byte in G
        # v component: high byte in R, low byte in A
        flow_bgra[:, :, 0] = (flow_16bit[:, :, 0] >> 8) & 0xFF  # B - u high
        flow_bgra[:, :, 1] = flow_16bit[:, :, 0] & 0xFF         # G - u low
        flow_bgra[:, :, 2] = (flow_16bit[:, :, 1] >> 8) & 0xFF  # R - v high
        flow_bgra[:, :, 3] = flow_16bit[:, :, 1] & 0xFF         # A - v low

        # Generate filename using absolute frame ID from sensor_data
        filename = "{}.png".format(IMAGE_FRAME_ID_FORMAT.format(sensor_data.frame))
        filepath = "{}/{}".format(save_dir, filename)

        # Save PNG with packed 16-bit optical flow data
        import cv2 as cv
        success = cv.imwrite(filepath, flow_bgra)

        if success and self.is_first_frame():
            self.save_optical_flow_metadata(save_dir, flow_data)

        return {
            'success': success,
            'file': filename,
            'encoding': '16-bit_optical_flow_packed_BGRA',
            'raw_file': raw_file.as_posix(),
            'shape': flow_data.shape,
            'range': '[-2.0, 2.0]'
        }

    def save_optical_flow_metadata(self, save_dir, flow_data):
        """Save optical flow camera metadata"""
        metadata = {
            'raw_observation': {'format': 'npy', 'dtype': 'float32', 'channels': ['u', 'v'],
                                'units': 'normalized_image_motion', 'file': 'raw/{frame:010d}.npy'},
            'attributes': dict(self.carla_actor.attributes),
            'data_format': 'png_16bit_packed',
            'encoding': {
                'format': '16-bit_flow_vectors_packed_in_8bit_BGRA',
                'u_channel': 'B(high_byte),G(low_byte)',
                'v_channel': 'R(high_byte),A(low_byte)',
                'range': '[-2.0, 2.0]',
                'units': 'normalized_image_motion'
            },
            'flow_statistics': {
                'u_range': [float(flow_data[:, :, 0].min()), float(flow_data[:, :, 0].max())],
                'v_range': [float(flow_data[:, :, 1].min()), float(flow_data[:, :, 1].max())],
                'magnitude_mean': float(np.sqrt(flow_data[:, :, 0]**2 + flow_data[:, :, 1]**2).mean()),
                'shape': flow_data.shape
            },
        }
        self.save_camera_info(save_dir, metadata)

