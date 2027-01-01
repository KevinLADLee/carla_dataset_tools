from recorder.table_sensor import TableSensor


class GNSS(TableSensor):
    fields = {
        "latitude": "degrees - Geographic latitude",
        "longitude": "degrees - Geographic longitude",
        "altitude": "meters - Altitude above sea level",
    }
    coordinates = {
        "coordinate_system": "WGS84_geographic",
        "reference": "OpenDRIVE_map_georeference",
    }

    def measurement(self, sample):
        return dict(
            latitude=sample.latitude,
            longitude=sample.longitude,
            altitude=sample.altitude,
        )

    save_gnss_metadata = TableSensor.save_metadata
