import logging

import numpy as np

from recorder.camera import CameraBase

logger = logging.getLogger(__name__)


class DVSCamera(CameraBase):
    def save_to_disk_impl(self, save_dir, sensor_data) -> dict:
        """Write a structured NPY packet. Zero events is a valid observation."""
        events = np.frombuffer(
            sensor_data.raw_data,
            dtype=[("x", "<u2"), ("y", "<u2"), ("t", "<i8"), ("pol", "?")],
        )
        filename = f"{sensor_data.frame:0>10d}.npy"
        try:
            np.save(f"{save_dir}/{filename}", events, allow_pickle=False)
        except Exception as exc:
            logger.error(f"Failed to save NPY file: {exc}")
            return dict(success=False, file=None, event_count=0, error=str(exc))
        if self.is_first_frame():
            self._save_metadata(save_dir, sensor_data)
        return dict(
            success=True,
            file=filename,
            event_count=len(events),
            event_density=len(events) / (sensor_data.width * sensor_data.height),
        )

    def _save_metadata(self, save_dir, sensor_data):
        array = dict(
            description="NumPy structured array with DVS events",
            dtype=[("x", "uint16"), ("y", "uint16"), ("t", "int64"), ("pol", "bool")],
            coordinates="pixel coordinates (0-based)",
            timestamp="simulation time (int64 nanoseconds)",
            polarity="False=OFF event, True=ON event",
        )
        notes = [
            "DVS cameras detect brightness changes asynchronously",
            "Events are sparse and event-driven",
            "High temporal resolution with low bandwidth",
            "Data saved in NumPy binary format for optimal performance",
            "Parsing based on CARLA manual_control.py official implementation",
        ]
        self.save_camera_info(
            save_dir,
            dict(
                sensor_type="sensor.camera.dvs",
                attributes=dict(self.carla_actor.attributes),
                data_format="npy",
                pose_axes="x_right_y_down_z_forward",
                image_size=[sensor_data.width, sensor_data.height],
                array_structure=array,
                processing_notes=notes,
            ),
        )
