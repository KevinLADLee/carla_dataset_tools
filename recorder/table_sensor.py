"""Append one row per saved frame to a sensor's primary CSV."""

from pathlib import Path

from config.sensor_catalog import PRIMARY_TABLES
from recorder.sensor import Sensor


class TableSensor(Sensor):
    # Subclasses define the ordered columns, units and CARLA value conversion.
    fields: dict[str, str]
    coordinates: dict[str, str]

    def measurement(self, sample) -> dict:
        raise NotImplementedError

    def save_to_disk_impl(self, save_dir, sensor_data) -> dict:
        row = dict(
            frame=sensor_data.frame,
            timestamp=sensor_data.timestamp,
            **self.measurement(sensor_data),
        )
        path = Path(save_dir) / PRIMARY_TABLES[self.sensor_type]
        result = self._append_csv(path, ["frame", "timestamp", *self.fields], row)
        if result["success"] and self._first_frame:
            self.save_metadata(save_dir)
        return dict(result, data=row)

    def save_metadata(self, save_dir):
        fields = dict(
            frame="CARLA frame number",
            timestamp="Simulation time in seconds",
            **self.fields,
        )
        self._write_sensor_info(
            save_dir,
            self.sensor_type,
            attributes=dict(self.carla_actor.attributes),
            data_format="csv_unified",
            data_fields=fields,
            data_structure="single_file_append_mode",
            file_name=PRIMARY_TABLES[self.sensor_type],
            **self.coordinates,
        )
