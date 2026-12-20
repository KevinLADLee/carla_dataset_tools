from recorder.table_sensor import TableSensor


class IMU(TableSensor):
    fields = {
        'acc_x': 'm/s^2 - Linear acceleration (X axis)',
        'acc_y': 'm/s^2 - Linear acceleration (Y axis)',
        'acc_z': 'm/s^2 - Linear acceleration (Z axis)',
        'gyro_x': 'rad/s - Angular velocity (X axis)',
        'gyro_y': 'rad/s - Angular velocity (Y axis)',
        'gyro_z': 'rad/s - Angular velocity (Z axis)',
        'compass': 'rad - Orientation (North=0, East=π/2)',
    }
    coordinates = {'coordinate_system': 'CARLA_coordinate_system', 'units': 'SI_units'}

    def measurement(self, sample):
        acc, gyro = sample.accelerometer, sample.gyroscope
        return dict(acc_x=acc.x, acc_y=acc.y, acc_z=acc.z, gyro_x=gyro.x, gyro_y=gyro.y, gyro_z=gyro.z,
                    compass=sample.compass)

    save_imu_metadata = TableSensor.save_metadata
