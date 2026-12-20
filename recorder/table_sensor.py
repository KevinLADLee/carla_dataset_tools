"""Append one row per saved frame to a sensor's primary CSV."""
import json
from pathlib import Path

from config.sensor_catalog import PRIMARY_TABLES
from core.csv_utils import safe_append_to_csv
from recorder.sensor import Sensor


class TableSensor(Sensor):
    # Subclasses define the ordered columns, units and CARLA value conversion.
    fields: dict[str, str]
    coordinates: dict[str, str]

    def measurement(self, sample) -> dict:
        raise NotImplementedError

    def save_to_disk_impl(self, save_dir, sensor_data) -> dict:
        row = dict(frame=sensor_data.frame, timestamp=sensor_data.timestamp, **self.measurement(sensor_data))
        path = Path(save_dir) / PRIMARY_TABLES[self.sensor_type]
        result = safe_append_to_csv(
            str(path), ['frame', 'timestamp', *self.fields], row,
            is_first_write=self._first_frame, logger_name=f"{type(self).__name__}_{self.uid}",
        )
        if result['success'] and self._first_frame:
            self.save_metadata(save_dir)
        return dict(result, data=row)

    def save_metadata(self, save_dir):
        metadata = {
            'sensor_type': self.sensor_type,
            'sensor_id': self.name,
            'carla_actor_id': self.get_actor_id(),
            'attributes': dict(self.carla_actor.attributes),
            'data_format': 'csv_unified',
            'data_fields': {'frame': 'CARLA frame number', 'timestamp': 'Simulation time in seconds', **self.fields},
            'data_structure': 'single_file_append_mode',
            'file_name': PRIMARY_TABLES[self.sensor_type],
            **self.coordinates,
        }
        with (Path(save_dir) / 'sensor_metadata.json').open('w', encoding='utf-8') as stream:
            json.dump(metadata, stream, indent=2)
