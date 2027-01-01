import csv

import numpy as np

from recorder.sensor import Sensor


class Radar(Sensor):
    def save_to_disk_impl(self, save_dir, sensor_data) -> dict:
        """Store right-handed Cartesian points alongside the original polar measurements."""
        points = []
        for detection in sensor_data:
            depth = detection.depth
            azimuth, altitude = detection.azimuth, detection.altitude
            points.append(
                [
                    depth * np.cos(azimuth) * np.cos(-altitude),
                    depth * np.sin(-azimuth) * np.cos(altitude),
                    depth * np.sin(altitude),
                    depth,
                    detection.velocity,
                    azimuth,
                    altitude,
                ]
            )
        filename = f"{sensor_data.frame:0>10d}.csv"
        with open(
            f"{save_dir}/{filename}", "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(["x", "y", "z", "depth", "velocity", "azimuth", "altitude"])
            writer.writerows(points)
        if self._first_frame:
            self.save_radar_metadata(save_dir)
        return dict(success=True, file=filename, detection_count=len(points))

    def save_radar_metadata(self, save_dir):
        attrs = self.carla_actor.attributes
        fields = {
            "x,y,z": "m, sensor-local Cartesian coordinates",
            "depth": "m, slant range",
            "azimuth,altitude": "rad, native CARLA polar angles",
            "velocity": "m/s, native radial relative velocity, positive receding",
        }
        defaults = dict(
            horizontal_fov=30.0, vertical_fov=30.0, points_per_second=1500, range=100.0
        )
        spec = {
            key: type(value)(attrs.get(key, value)) for key, value in defaults.items()
        }
        self._write_sensor_info(
            save_dir,
            "sensor.other.radar",
            attributes=dict(attrs),
            **spec,
            data_format="csv",
            coordinate_system="right_handed_x_forward_y_left_z_up",
            data_fields=fields,
        )
