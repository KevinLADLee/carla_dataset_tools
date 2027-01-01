# Raw sensor data acceptance for CARLA 1.0

[Chinese version](SENSOR_ACCEPTANCE_CN.md)

The unit under test is a run directory produced by the standard recorder that another researcher can decode offline. The Python 3.12 wheel from the Linux release and the server's actual blueprint library determine the supported version. The local server lists 28 sensor blueprints. The recorder implements 17 of them. The official manual defines the measured quantities, units and encodings. This repository defines the test scenes, tolerances and pass criteria. [Release sensor manual at a fixed commit](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md) · [Official guide to synchronous time](https://carla-ue5.readthedocs.io/en/latest/core_synchrony/)

<a name="all-sensor-smoke-test"></a>

## One-second regression for all supported sensors

Run the following command from the repository root after [local setup](../AGENTS.md). The test starts and stops a dedicated CARLA 1.0 Linux server with Epic offscreen rendering, 64 samples per pixel for fisheye cameras and blocking readback. It uses ports 3700–3703 by default. Use `--port` to change the first port.

```sh
.venv/bin/python tests/smoke_all_sensors.py
```

Each run creates a new `all-sensors-*` directory under `raw_data/` containing `capture.log`, the raw recording directory and `report.json`. The command also writes JSON to standard output. Automation should require exit code 0 and `passed=true` at the top level. Capture or verification failure returns 1. Inspect `error`, `failure_reason` and `last_verified_frame`.

To specify an output directory and repeat verification offline, use the following commands. Read only trusted local recordings.

```sh
set -e
out="raw_data/all-sensors-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python tests/smoke_all_sensors.py --output "$out" --port 3700
.venv/bin/python tests/smoke_all_sensors.py --verify-only "$out"/record_* > "$out/replay.json"
```

`--output` rejects an existing directory. `--verify-only` runs without a server and requires a byte-for-byte match between the recorded YAML and the [smoke test configuration](../tests/fixtures/all_sensors.yaml) in the repository. Use `tools/verify_recording.py` for other configurations.

### Smoke test pass criteria

- Use Town02_Opt, ClearNoon and seed 42. Two vehicles and a roadside unit share a 20 Hz world clock for 20 consecutive frames. The ego vehicle carries all 17 registered sensor types. The other vehicle carries both radio types and the roadside unit carries a custom radio. This yields 20 streams and 400 observations. The test fails before launch if a newly registered type is missing, the ego vehicle carries duplicate sensors of one type or a decoder is missing.
- The recorder must exit successfully, the new directory must contain exactly one recording and the manifest must report `complete`. The standard verifier checks the request SHA-256, manifest, world snapshots, poses, calibration and indices as it decodes each frame. Each stream must contain 20 observations with timestamps aligned to within 1 µs. Missing files, corruption or an index that points to the wrong frame fail the test.
- Check each frame for grayscale variation in both pinhole and fisheye RGB, variation in depth, and a mix of semantic classes and instance codes. All three LiDAR types must produce points in every frame. At least one optical flow frame must have a normalized component with absolute value above `1e-5`. The run must include DVS events and radar detections. IMU and GNSS values must be valid in every frame. At least one sample must have a nonzero acceleration component and at least one must have a nonzero latitude or longitude component.
- Check calibration and measured extrinsics for the [three co-located ray-traced streams](RT_LENS.md) on every frame. The distance miss mask and instance sky mask must agree on at least 99.9% of pixels. Among valid hits, each frame must show variation in RGB grayscale, distance in meters, semantic classes and instance keys.
- Each vehicle must receive CAM messages from its sole peer in at least two frames. Each custom V2X receiver must receive messages from both other stations. Check station IDs, names in message bodies and roles. Obtain the virtual roadside unit's station ID from its radio metadata. A frame may contain no messages. Count packets and files separately.

### Reading the report

`rt_lens` summarizes the frame and pixel counts, sky mask mismatches and maximum pose difference for the co-located cameras. See the [live results and fault injection for 17 sensor types](RT_LENS.md#automated-regression).

`coverage` lists registered and passing type counts, failed types and unverified types. Look up a stream such as `streams["ego/hss"]` for its observation count, active frame count and maximum pose timestamp offset from the master clock. Interpret `total` according to `unit`, which can count points, events, detections, messages or active frames. Radio entries also list `messages_from`. If general verification fails, pending content checks remain `unverified`. A content failure in one stream does not stop the remaining checks. A sensor type passes only if all its receivers pass.

`unregistered_1_0` lists blueprints from the Linux release inventory below that the recorder has yet to support. The pass rate excludes them. The smoke test checks synchronized multi-sensor capture and basic signals. Controlled scenes test physical accuracy and communication limits. Long recordings test sustained stability.

## Offscreen rendering and synchronized timestamps

The default profile sets `frame_step=1`. The world and Traffic Manager run synchronously with a fixed step of `fixed_delta_seconds`. Before saving, the recorder compares the absolute frame ID returned by `world.tick()` with the snapshot frame ID. It then checks the native `frame` and `timestamp` of periodic sensors against the snapshot with a time tolerance of 1 µs. The recorder requests the next tick only after writing every expected observation. Rendering and periodic callbacks each have a 120-second wall-clock timeout. Explicitly subsampled profiles use their configured save interval for verification. The recorder preserves individual nanosecond event times inside DVS packets and generation times inside CAM messages. [Official synchronization guide](https://carla-ue5.readthedocs.io/en/latest/core_synchrony/)

Production scenes use Epic offscreen rendering. The `sensor.camera.rt_lens` fisheye defaults to 64 samples per pixel, with denoising enabled on moving platforms and the AutomotiveHDR profile. Custom YAML can override these attributes. The server must allow at least 64 path tracing samples per frame and set `carla.RTLens.SyncModeBlockingReadback` to 1. The paired HSS scans a 120° field of view at 0.1° angular spacing. Check lens reprojection and point clouds frame by frame. Validate measurement and class images in their native encodings. [Server startup commands](../AGENTS.md) · [Official ray-traced lens attributes](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#ray-traced-lens-camera)

Synchronous capture requires `synchronous_mode: true`. For slower periodic sensors, `sensor_tick` must be an integer multiple of the world step, and that integer must divide `frame_step` evenly. The recorder uses warm-up callbacks to identify the first common sampling frame, discarding warm-up and unselected frames. If the streams have no common sampling phase or a callback queue overflows, the recorder fails and retains the reason. V2X is event-driven and does not participate in periodic phase alignment. [Mixed-rate reruns and limitations](CARLA_1_0_REVIEW.md)

## The 17 supported sensor types

| Responsibility and entry point | Data requirements |
| --- | --- |
| Cameras, 9 types | Pinhole RGB, ray-traced fisheye RGB, ray-traced distance, ray-traced instance, depth, semantic segmentation, instance segmentation, optical flow and DVS. Each entry specifies raw channels, calibration, positive and negative cases, and physical references. [Camera acceptance criteria](SENSOR_CAMERAS.md) |
| Point clouds, navigation and communications, 8 types | Rotating, semantic and hybrid solid-state LiDAR, radar, IMU, GNSS, CAM and custom V2X. Each entry specifies field types, units, allowed empty observations and scene criteria. [Non-camera acceptance criteria](SENSOR_LIDAR_NAV_V2X.md) |
| Capture and integration | Verify YAML, run outcomes and complete frame groups from the archived configuration down to the actual bytes. The live checks cover 13 profiles and four short runs. Additional cases cover mixed rates, static physical references and a 200-frame rainy night in Town12. [All-sensor capture](../tests/smoke_sensor_profiles.py) · [Mixed rates](../tests/smoke_multirate.py) · [Physical references](../tests/smoke_sensor_reference.py) · [Offline verification library](../core/verification/) · [Integration test](../tests/validate_sensor_recording.py) |

### Common pass criteria

1. One client advances the synchronous world on a dedicated server using a fixed step. Before writing, compare each native frame ID and timestamp with the corresponding snapshot. For callback sensors, use the world pose attached to the measurement. A complete run must record version 1.0 for both client and server, archive the original or effective configuration and retain the SHA-256, success status and requested and actual vehicle counts. The number of vehicles must meet the explicit YAML request.
2. For N world steps, save every k steps starting at the first step. The expected number of complete groups is ⌈N/k⌉. Absolute frame IDs in the master index must increase by k, and each simulation time interval must equal k times the fixed step to within 10 µs. Vehicle records, sensor indices and poses must be within 1 µs of the master clock. The last complete frame and per-stream counts must match the files on disk. At 20 Hz, 200 steps span 10 seconds of simulation. The first and last samples should be 9.95 seconds apart.
3. Locate observations by parent actor and sensor name. Check the blueprint, explicit attributes and finite pose values. Decode every indexed file or the row for the absolute frame in an aggregate table. Raw semantic and optical flow files must also decode. Where fields expose a mismatch, the checks must reject renamed files from other frames, frame shifts, truncation and conflicts between metadata and content. Static scenes may generate identical pixels across frames. Filenames and content alone cannot establish callback timing, so check native measurement frame IDs during capture as well.
4. Count events separately from frame groups. A stationary DVS or V2X setup with no receiver may be silent. Exercise the data path with a positive trigger case. In strict synchronous mode, a missing DVS callback for an entire frame causes a timeout and leaves partial results. A received packet with zero events can be saved as a zero-row array. S1 covers long-term aggregation of asynchronous events. In the two-vehicle CAM case, each receiver must identify its sole peer and receive messages in at least two frames. Retain separate evidence for formulas, ranges, same-frame associations and reference scenes. Moving, stimulus and fault cases that await execution in the detailed tables remain pending.

## Local test results

The test machine ran matching 1.0 client and server builds on Linux with an RTX 4090 and offscreen rendering. The following directories are under the project's `raw_data/` directory. Raw recordings remain on the development machine. The archived YAML can regenerate the runs for independent verification on another instance.

| Scene | Evidence and results |
| --- | --- |
| Town12, HardRainNight, 20 Hz | `record_2026_1130_2250` captured 1 ego vehicle and 5 background vehicles. All 400 files from 200 consecutive frame groups decoded. The initial large-map loading timeout remains in `record_2026_1130_2249`. |
| Modalities, calibration and radio | `record_2026_1130_2253` and the directories with suffixes `_1`, `_2` and `_3` yielded 97 sensor frame records across 15 blueprints. Of 30 matched fisheye feature pairs, 19 had errors <3 px and the median was 1.15 px. Each vehicle received 13 CAM messages from its peer. All 175 static-target radar returns met the velocity tolerance. |
| Town01_Opt, fixed 6 m rig | `record_2026_1130_2256` recorded 9 streams × 6 frames for 54 observations. In each of the last three frames, the median depth error was 0.315 mm and road class agreement was 100%. Each HSS frame contained 2044 points in the reference road region, with P95 absolute elevation error <0.001 mm. These errors measure agreement between independent data interfaces within the same simulation. [Reference scene details](SENSOR_CAMERAS.md) |

The final writers check native measurement clocks, convert measured camera poses to optical coordinates and wait for radio callbacks. A full rerun of the four captures (`record_2026_1130_2304` and `_1` through `_3`) again passed all 15 types and 97 observations. The median fisheye reprojection error was 1.46 px. Both CAM receivers recorded 15 nonempty frames each. All 117 offline regression tests passed.

On 2026-11-30, after switching to Epic offscreen rendering and 64 samples per pixel, we recorded 100 consecutive 0.05-second simulation steps on `Town01_Opt`. All 100 fisheye PNGs and 100 HSS PLYs in `raw_data/record_2026_1130_2335_1` decoded. The maximum native timestamp offset from the master index was 0 seconds for both streams. Absolute frames 1377991–1378090 covered 4.95 seconds between the first and last samples, with 46461–50522 points per frame. The median combined wall time for a tick and a disk write was 131 ms. All 100 frames took longer than the 50 ms simulation step. An independent comparison with the same settings yielded 32 valid feature matches, 25 with reprojection error below 3 px. The median was 1.06 px. After one tick returned, we waited for both images and then paused for an additional 0.10 seconds. The world frame ID and simulation time stayed unchanged throughout.

Controlled runs also covered moving optical flow, DVS light transitions, moving radar targets, an RGB color chart, depth at two distances, occlusion between two vehicles of the same class and V2X range. [Motion and light transitions](CONTROLLED_MOTION.md) · [Colors, planes, instances and radio range](CONTROLLED_TARGETS.md)

## Requirements for the remaining 11 local blueprints

The following items await implementation. Before adding a writer to the supported list, verify it through the standard CLI, offline decoding, controlled scenes and negative regression tests. These thresholds apply to the project's initial controlled scenes.

| Full blueprint ID | Minimum live scene and criteria |
| --- | --- |
| `sensor.camera.normals` | Save raw BGRA. Look down at a known horizontal road surface and decode the RGB components using 2v/255−1. In the central 9×9 pixels, the median normal magnitude must be within 0.03 of 1 and the median vertical component must exceed 0.95. [Normals](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#normals-camera) |
| `sensor.camera.rgb_fisheye` | Save raw pixels and rasterized lens parameters. Compare co-located cameras with a fixed Kannala–Brandt model. Require at least 12 feature pairs with reprojection error <3 px and a median match error <3 px. Check the dominant channel separately for red, green and blue targets. Linux raster samples at Low quality showed color and texture artifacts. Repeat the test with the intended render settings. [Fisheye cameras](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#fisheye-cameras) |
| `sensor.camera.depth_fisheye` | Decode lossless raw RGB24 into meters. At the optical center, compare against a known plane and ray-cast distance. Require median error ≤0.15 m. Repeat ray and plane comparisons at two off-axis angles. Record the observed depth convention, projection and validity mask. [Fisheye cameras](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#fisheye-cameras) |
| `sensor.camera.semantic_segmentation_fisheye` | Save raw class IDs. Compare with the instance channel at the same pose and lens settings. In road and vehicle regions away from contours, ≥99% of pixels must match the known class for each region. [Fisheye cameras](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#fisheye-cameras) |
| `sensor.camera.instance_segmentation_fisheye` | Select one interior region per vehicle in a frame containing two vehicles of the same class. Require ≥99% of each region to share one instance code. The vehicles must have different codes and retain their associations over three stationary frames. Test known bytes to confirm that G is the low byte and B the high byte. [Fisheye cameras](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#fisheye-cameras) |
| `sensor.other.collision` | In one simulation, park in isolation and then make low-speed contact with a known fixed obstacle. Expect zero events while parked. Contact must return both actor identities, the absolute frame and a finite impulse with positive magnitude (N·s). Retain separate collisions with multiple objects in one frame. Replay a pair of events to check for overwrites. [Collision](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#collision-detector) |
| `sensor.other.lane_invasion` | Follow a lane and then cross a known lane marking. Require zero events in the first segment and at least one during the crossing. Match the marking type to OpenDRIVE for the road segment and retain all markings in each event. [Lane invasion](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#lane-invasion-detector) |
| `sensor.other.obstacle` | Set a finite detection range and known radius. Test the same stationary target inside and outside the range. An in-range event must identify the target and report distance in meters within 0.2 m of the true distance along the path to the target surface. Require zero events outside the range and on an empty road. [Obstacle detection](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#obstacle-detector) |
| `sensor.other.autoware_gnss` | Record three noise-free frames alongside a standard GNSS sensor at the same pose. Compare against the map projection. Latitude and longitude errors must be ≤10⁻⁶ degrees and elevation error ≤0.10 m. Check the Python output in geographic coordinates. The ROS 2 MGRS topic is a separate interface. [Autoware GNSS](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#autoware-gnss-sensor) |
| `sensor.other.vehicle_status` | Python callbacks expose only frame, time and transform. Check mount geometry and clocks over three frames. For vehicle motion and control values, compare `carla.Vehicle` with the existing `vehicle_status.csv` at the same frame. If the six ROS 2 report types are integrated separately, check the message type, timestamp and fields of each. [Vehicle status](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#vehicle-status-sensor) |
| `sensor.other.rss` | The local server lists the blueprint, but the bundled wheel does not export `RssSensor` or `RssResponse`. First obtain a valid, decodable response from matching client and server versions. Then compare an empty road with a nearby slow lead vehicle to verify that constraints change with risk. Save response validity, frame IDs and applied constraints. This capability is unavailable with the current release combination. |

## Rerun locally

Start a dedicated CARLA 1.0 rendering server and run the commands in sequence on its port. The last command also works offline. Substitute the actual recording directory. On corruption it returns a nonzero exit code and identifies the file or sensor, frame and cause.

```sh
.venv/bin/python -m unittest discover -s tests
.venv/bin/python tests/smoke_sensor_profiles.py --port 2000
.venv/bin/python tests/smoke_sensor_reference.py --port 2000
.venv/bin/python data_recorder.py --config config/examples/capture.yaml --port 2000
.venv/bin/python tests/validate_sensor_recording.py raw_data/record_YYYY_MMDD_HHMM --config config/examples/capture.yaml
```
