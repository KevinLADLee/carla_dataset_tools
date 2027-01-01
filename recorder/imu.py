from recorder.table_sensor import TableSensor


class IMU(TableSensor):
    fields = {
        f"{key}_{axis}": f"{unit} ({axis.upper()} axis)"
        for key, unit in [
            ("acc", "m/s^2 - Linear acceleration"),
            ("gyro", "rad/s - Angular velocity"),
        ]
        for axis in "xyz"
    }
    fields["compass"] = "rad - Orientation (North=0, East=π/2)"
    coordinates = {"coordinate_system": "CARLA_coordinate_system", "units": "SI_units"}

    def measurement(self, sample):
        acc, gyro = sample.accelerometer, sample.gyroscope
        return dict(
            acc_x=acc.x,
            acc_y=acc.y,
            acc_z=acc.z,
            gyro_x=gyro.x,
            gyro_y=gyro.y,
            gyro_z=gyro.z,
            compass=sample.compass,
        )

    save_imu_metadata = TableSensor.save_metadata
