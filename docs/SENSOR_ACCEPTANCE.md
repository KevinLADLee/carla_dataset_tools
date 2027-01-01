# CARLA 1.0 raw sensor checks

[Chinese version](SENSOR_ACCEPTANCE_CN.md)

The recorder supports **17 of 28** Linux blueprints enumerated with the matching Python 3.12 wheel. Use [release units and encodings](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md) and [synchronous time](https://carla-ue5.readthedocs.io/en/latest/core_synchrony/). Thresholds here are project-specific.

<a name="all-sensor-smoke-test"></a>

## One-second regression for all supported sensors

After [setup](USER_GUIDE.md#installation), run from the repository root with a ray-tracing GPU. The test starts and stops an Epic offscreen server on ports 3700–3703. Change the base port with `--port`.

```sh
uv run tests/smoke_all_sensors.py
```

Look under `raw_data/all-sensors-*` for `capture.log`, the recording and `report.json`. Require exit 0 and `passed=true` on JSON stdout. On exit 1 inspect `error` and, when available, `failure_reason` and `last_verified_frame`.

To save an offline report too, use this command instead. It makes a fresh recording, checks the original configuration and saves the replay results in `replay.json`.

```sh
bash docs/examples/sensors.sh all
```

For existing trusted recordings, use the [offline check](USER_GUIDE.md#test-all-sensors). The YAML must match the [fixture](../tests/fixtures/all_sensors.yaml) byte for byte. For other inputs, use the [general verifier](USER_GUIDE.md#inspect-a-recording).

### Pass criteria

Town02_Opt, ClearNoon, seed 42. Require one complete recording, **20 streams × 20 consecutive frames at 20 Hz = 400 observations**. Before startup check one of each supported type on ego, both radios on the peer, custom radio on the roadside unit and a decoder per type.

| Window | Required signals |
| --- | --- |
| Every frame | Nonempty rotating, semantic and HSS LiDAR. Variation in pinhole grayscale, depth, class and instance codes. |
| [RT triplet](RT_LENS.md) per frame | Match calibration and measured poses. Require ≥99.9% agreement between misses and sky. Within hits, grayscale, range, class and instance must each vary. |
| Whole run | At least one normalized flow component of magnitude >1e-5, DVS event, radar detection, nonzero acceleration component and nonzero latitude or longitude. Check IMU/GNSS validity every frame. |
| Radio | Each car receives CAM from its sole peer on ≥2 frames. Each custom receiver hears both other senders. Check station, name and role. The roadside station ID comes from radio metadata. Single frames may be quiet. |

### Read the report

- `rt_lens` counts frames, pixels and sky discrepancies and reports maximum pose differences. [Results and injected faults](RT_LENS.md#automated-regression)
- `coverage` counts types. General verification failures leave content `unverified`. A stream failure allows other checks to continue. A type passes only if all receivers pass. `unregistered_1_0` lists exclusions.
- `streams["ego/hss"]` gives observations, active frames and maximum clock offset. Check `unit` before interpreting `total`. Radio `messages_from` counts senders' messages separately.

## Recording contract

1. Give one client exclusive [clock control](https://carla-ue5.readthedocs.io/en/latest/core_synchrony/). Synchronize Traffic Manager with `synchronous_mode: true`. Match `world.tick()`, snapshot and native frame before saving. Use measured poses and finish writes before advancing. Rendering and periodic callbacks each time out after 120 s wall time.
2. [Start](../AGENTS.md) Epic offscreen with a path-tracing cap ≥64 and `carla.RTLens.SyncModeBlockingReadback=1`. Default [RT RGB](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#ray-traced-lens-camera) uses 64 spp, denoising and AutomotiveHDR unless YAML overrides these. Paired HSS scans 120° at 0.1° spacing.
3. For [slower periodic streams](CARLA_1_0_REVIEW.md), `sensor_tick / fixed_delta_seconds` must be an integer divisor of `frame_step` k (default 1). Find a common phase during warmup. Ignore warmup and skipped frames. No common phase or queue overflow fails capture. Exclude V2X from phase matching.
4. For N world steps, save ⌈N/k⌉ groups starting at step zero. Require master frame stride k and elapsed time k steps ±10 µs. Match vehicle, sensor and pose times to master within 1 µs. At 20 Hz, 200 ticks cover 10 s, spanning 9.95 s between samples at k=1.
5. Verify both versions 1.0, archived request and SHA-256, completion, requested versus actual vehicle counts, final frame and stream totals. Require explicit YAML counts. Decode every indexed file and table row by actor, sensor and frame including raw semantics and flow. Check attributes, finite poses and consistency. Identical static pixels alone cannot prove timing.
6. Count events separately. Preserve DVS nanoseconds and CAM generation times. Empty DVS callbacks can produce zero rows. Missing callbacks in strict sync time out with partial data. Verify physical accuracy, radio limits and endurance separately.

## Supported types and tests

- [9 cameras](SENSOR_CAMERAS.md) cover pinhole and fisheye RGB, RT distance and instance, depth, semantics, instance, flow and DVS.
- [8 other types](SENSOR_LIDAR_NAV_V2X.md) cover rotating, semantic and HSS LiDAR, radar, IMU, GNSS, CAM and custom V2X.
- [13 configurations and 4 captures](../tests/smoke_sensor_profiles.py) · [Mixed rates](../tests/smoke_multirate.py) · [Reference](../tests/smoke_sensor_reference.py) · [Verifier](../core/verification/) · [Integration](../tests/validate_sensor_recording.py)

## Local results

Linux RTX 4090 runs under `raw_data/record_2026_1130_`. Counts below describe these historical tests.

| Suffix | Evidence |
| --- | --- |
| `2250` | Town12 HardRainNight, 20 Hz. One ego, five background cars, 200 groups, 400 files. `2249` timed out loading the map. |
| `2253`, `_1`–`_3` | 15 types, 97 observations. Fisheye 19/30 under 3 px, median 1.15 px. Each car received 13 CAMs. All 175 static radar returns passed. |
| `2256` | [Town01_Opt 6 m rig](SENSOR_CAMERAS.md), nine streams × six frames. Last three depth medians 0.315 mm, road 100%, HSS 2,044 ROI points per frame, elevation P95 <0.001 mm. |
| `2304`, `_1`–`_3` | Clock, optical axes and radio wait fixes passed 15 types, 97 observations and 117 offline tests. Fisheye median 1.46 px. CAM active on 15 frames per car. |
| `2335_1` | Town01_Opt Epic, 64 spp, frames 1377991–1378090. All 100 PNG/PLY pairs synchronized over 4.95 s, 46,461–50,522 points each. Tick plus save median 131 ms, all >50 ms. Fisheye 25/32 under 3 px, median 1.06 px. Pausing 0.10 s left the clock unchanged. |

[Motion and brightness](CONTROLLED_MOTION.md) · [Colors, planes, occlusion and radio range](CONTROLLED_TARGETS.md)

## 11 unregistered blueprints

Require CLI capture, offline decoding, controlled tests and negative cases before registration. Prefix the names below with `sensor.`.

| Blueprint | Proposed checks |
| --- | --- |
| [camera.normals](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#normals-camera) | Raw BGRA. On a horizontal road decode RGB as 2v/255−1. Central 9×9 median norm 1±0.03, vertical median >0.95. |
| [camera.rgb_fisheye](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#fisheye-cameras) | Preserve pixels and calibration. Co-located Kannala–Brandt needs ≥12 matches under 3 px and median <3 px. Check primary patches after Low texture/color anomalies. |
| [camera.depth_fisheye](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#fisheye-cameras) | Decode raw RGB24. Central plane median error ≤0.15 m against rays. Check two off-axis angles, depth convention, projection and mask. |
| [camera.semantic_segmentation_fisheye](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#fisheye-cameras) | Compare raw labels to paired instance images. Road and car interiors each ≥99% correct. |
| [camera.instance_segmentation_fisheye](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#fisheye-cameras) | Two same-class cars, distinct codes stable over three static frames, ≥99% purity each. Test low G, high B. |
| [other.collision](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#collision-detector) | No isolated events. Slow contact must yield both IDs, frame and finite nonzero impulse (N·s). Replay two hits in one frame without loss. |
| [other.lane_invasion](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#lane-invasion-detector) | No in-lane events. Require ≥1 crossing event, recording all markings against OpenDRIVE. |
| [other.obstacle](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#obstacle-detector) | Known radius and range. Match target and surface distance within 0.2 m. No events out of range or on empty roads. |
| [other.autoware_gnss](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#autoware-gnss-sensor) | Three noiseless paired GNSS frames. Map errors ≤1e-6° and ≤0.10 m. Check ROS 2 MGRS separately. |
| [other.vehicle_status](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#vehicle-status-sensor) | Python only reports frame, time and transform. Verify three frames. Match motion/control via `carla.Vehicle` and `vehicle_status.csv`. Check six ROS 2 reports separately. |
| `other.rss` | Unavailable. Wheel lacks `RssSensor` and `RssResponse`. Require valid decoded responses and compare per-frame constraints on clear roads and behind a nearby slow car. |

## Rerun

Run the offline tests from the repository root.

```sh
uv run -m unittest discover -s tests
```

**Terminal 1.** Reserve ports 2000–2003 and Traffic Manager port 8000. Start a dedicated server and wait for `Ready`.

```sh
uv run docs/examples/server.py
```

**Terminal 2.** Run these tests one at a time. They switch maps and need exclusive recording access. Press Ctrl+C in terminal 1 when finished.

```sh
uv run tests/smoke_sensor_profiles.py
uv run tests/smoke_sensor_reference.py
```

After shutdown, reserve ports 3700–3703. This command starts its own server, records the [Town12 rainy night](../config/examples/capture.yaml) and checks every frame. Verification failures return nonzero and identify the frame, file or sensor and cause.

```sh
bash docs/examples/sensors.sh sample
```
