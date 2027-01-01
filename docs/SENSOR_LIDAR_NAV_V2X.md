# CARLA 1.0 LiDAR, radar, IMU, GNSS and V2X checks

[Chinese version](SENSOR_LIDAR_NAV_V2X_CN.md)

The [release reference](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md) defines eight sensor formats. The tolerances below apply to the specified project tests.

## Offline checks

Decode every `sensor_index.csv` reference by absolute world frame. Match each cloud or radar file (ten-digit frame name) to its pose. IMU, GNSS and V2X require one record per sampled frame, including empty radio observations. Match episode seconds within 1 µs. Require finite numeric fields.

All LiDAR PLY files store local float32 XYZ in meters, forward, left, up (negate native Y). Match indexed counts, allowing empty clouds. With no range noise, enforce range + 0.02 m on both intensity sensors.

| Blueprint | Storage and checks |
| --- | --- |
| [sensor.lidar.ray_cast](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#lidar-sensor) | float32 intensity ∈ [0,1] ±1e-6. Rotation, emission, occlusion and dropoff affect counts. |
| [sensor.lidar.hss_lidar](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#hybrid-solid-state-lidar-sensor) | Same XYZI, fixed forward sector rescanned each tick. Check `sensor_metadata.json` for range, channels, `horizontal_resolution` and FOV. With zero noise require azimuth within ±half horizontal FOV and elevation within lower/upper FOV, tolerance 0.01°. |
| [sensor.lidar.ray_cast_semantic](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#semantic-lidar-sensor) | float32 `cos_angle` ∈ [−1,1] ±1e-6. Require metadata and uint32 `obj_idx,obj_tag`. Unregistered hits may have [ID](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Unreal/CarlaUnreal/Plugins/Carla/Source/Carla/Sensor/RayCastSemanticLidar.cpp#L223-L258) 0. Tags span 0–29. Only standalone legacy checks permit nonnegative int32 IDs. |
| [sensor.other.radar](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#radar-sensor) | CSV `x,y,z,depth,velocity,azimuth,altitude`, header alone allowed. Keep native slant range 0 to range + 0.02 m, radial speed (m/s) and angles within ±π, ±π/2 rad respectively. |
| [sensor.other.imu](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#imu-sensor) | `imu_data.csv` stores native local acceleration (m/s²), angular velocity (rad/s) and compass [0,2π] ±1e-6 rad. No universal acceleration cap. |
| [sensor.other.gnss](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#gnss-sensor) | `gnss_data.csv` follows OpenDRIVE. Latitude within ±90°, longitude within ±180°, altitude in meters. Near-zero coordinates can be valid. |

For native azimuth a, elevation e and depth d, reconstruct XYZ as `(d cos(a) cos(e), −d sin(a) cos(e), d sin(e))` within 1e-4 m absolute and 1e-5 relative tolerance. [Radial speed](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Unreal/CarlaUnreal/Plugins/Carla/Source/Carla/Sensor/Radar.cpp#L197-L207) is `dot(v_target − v_sensor, unit(sensor→target))`, negative on approach.

## Radio observations

Per-frame JSON holds `frame,timestamp,observation,message_count,messages`. Retain every sender's power, header and message. Check protocol, uint32 station IDs, count and mean/min/max power against `v2x_summary.csv` or `v2x_custom_summary.csv` within 1e-5 dBm.

- [sensor.other.v2x](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#cooperative-awareness-message) triggers on motion and time. Read Header and Message inside `CAMMessage.get()['Message']`. Require CAM ID, 16-bit Generation Delta Time, station type and valid 1e-7° coordinates in the Basic Container.
- [sensor.other.v2x_custom](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#custom-v2x-message) uses `Sensor.send(CustomV2XBytes)`. Require CUSTOM ID and ≤100 decoded bytes. Use lossless UTF-8 or mark `encoding=base64`.

Both `callback` and `no_callback_before_save` can mean zero messages. Wait up to 100 ms wall time before saving the latter. Budget for this in S1. Queue future events, skip warmup and unsampled ticks. Late arrivals for published frames found during later saves fail the run and leave partial output. Files cannot establish silence or reveal arrivals after the final save.

## Controlled tests

Use fixed synchronous ticks. Archive parameters, map, spawns and independent measurements. Compare hit surfaces. Passing structural checks alone establishes no physical accuracy.

| Sensor | Required result |
| --- | --- |
| Rotating and HSS | Static, no noise or dropoff, 10 frames. Hit a plane interior every frame, perpendicular p95 ≤0.10 m. Rotate at simulation FPS and verify +Y becomes negative. For HSS check 120° ahead, off-axis signs, zero rear hits and rejection of inserted rear points. |
| Semantic | Crop a sedan at 10–20 m. Require interior returns with its actor ID and tag 14, plus a road return tagged 1. |
| Radar | Run `verify_static_radar(rig_directory, sensor_name)` without extra traffic. Use consecutive poses to predict static radial speeds. At least 10 returns must reach 0.005 m/s in magnitude. Both this subset and all returns need ≥95% within 0.002 m/s. |
| Fixed radar | In 20 frames hit a stationary target at least once, range error ≤0.25 m and speed magnitude ≤0.10 m/s. Hit both approaching and receding targets with speed error ≤0.25 m/s. Count empty sky separately. |
| IMU | No noise or bias. Over 20 settled level frames, each axis within 0.30 m/s² of (0,0,9.81), angular norm ≤0.03 rad/s. Compass circular error ≤0.02 rad facing north (−Y, 0) or east (+X, π/2). |
| GNSS | No noise or bias. Check two static sites and 20 driving frames against `map.transform_to_geolocation` at the sensor. Require ≤1e-6° per axis and ≤0.02 m vertically. Repeat on a slope or raised mount. |
| CAM | Town02_Opt spawns 60/76, `fixed_rate=true`, `filter_distance=500` m, 20 × 0.1 s. Each station must decode its peer at least once. Check ID, power and Basic Container. Count both empty observation types with a lone receiver. |
| Custom | Within 20 frames decode both senders byte-for-byte, one text and one binary with `0xff,0x00`. Reception can lag transmission. |

## Reproduction and evidence

Run the offline tests from the repository root.

```sh
uv run -m unittest tests.test_nonvisual_acceptance tests.test_carla1_sensors
```

For a live test, use a ray-tracing GPU and free ports 3700–3703. This command starts and stops its own server, records one second, checks the [fixture](../tests/fixtures/all_sensors.yaml) and replays all sensors offline. For an existing trusted recording, see the [offline check](USER_GUIDE.md#test-all-sensors).

```sh
bash docs/examples/sensors.sh all
```

The following parser runs share prefix `raw_data/record_2026_1130_`. Regressions cover timing, multiple senders, empty radar, duplicate summaries, invalid tags and high-bit IDs.

- `2203`, `2203_1`, `2203_2` together covered three samples per nonradio type. HSS 23,524–23,773 points, rotating 65,115–65,438, radar 101–118 returns. Two vehicles and one RSU yielded nine custom observations, each with both peers.
- `2302_2` ended partial after a late packet. In `2253_3` vehicles 12244 and 12245 each decoded 13 verified peer CAMs in 20 observations and had 7 frames without callbacks at save. `2253`, `2253_1`, `2253_2` passed 27 other observations including unsigned IDs. `2250` passed 200 rotating frames.
- [Radar](CONTROLLED_MOTION.md) in `2253_1`, frames 2453765–2453766, passed all 97+78 returns (112 above threshold), p95 errors 0.000019/0.000007 m/s. Three fixed-radar tests each yielded 400 returns over 20 frames. Maximum static range error was 0.1241 m and all speed errors <0.000001 m/s.
- [Town10HD_Opt](CONTROLLED_TARGETS.md) WINNER threshold 35 m, equal heights. CAM and custom messages worked both ways at 34 m, disappeared for 24 frames at 36 m and returned at 34 m. With threshold 37 m at 36 m, each side received 14 CAM and 24 custom packets. All four streams had verified subsequent callbacks.
