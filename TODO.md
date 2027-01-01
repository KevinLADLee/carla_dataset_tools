# CARLA 1.0 migration checklist

`migration/carla-1.0` started at `dev@633fa9a`. Use [CARLA 1.0 and its matching wheel](AGENTS.md). Preserve the raw layout for all 17 supported sensor types.

## First release priorities

- [ ] **Release candidate.** Repeat basic capture, [all sensors](docs/SENSOR_ACCEPTANCE.md#all-sensor-smoke-test), [19-stream lossless recording](docs/RT_DISTANCE_STORAGE.md) and [long runs with dual-server recovery](docs/POST_REFACTOR_REGRESSION.md). Verify clocks, frame IDs, readable committed groups and exactly one publication per job. Save config, revision and reports.
- [ ] **T4 human handoff.** Have another user repeat [A1–A6](docs/CAPTURE_HANDOFF.md) in a fresh environment. Log commands, hashes, exits and paths. Automation passed.

### Nonblocking follow-ups from the P0 review

- [ ] **V2X.** Test sender sequence and step within 100 bytes. Track late, missing and duplicate packets separately. Retain legitimate repeats by receiving frame.
- [ ] **Same-name file swaps.** Benchmark hashing serial files and IMU/GNSS rows. Test valid RGB and adjacent-frame values. Keep distance hashes, parallel provenance and clock checks.
- [ ] **Physics.** `kitti` and `bev` warned on `max_substeps: 20`. `cosmos` shares it. Keep 0.1 s ticks, adjust substep duration and count together (1–16), then verify trajectories and old archives.
- [ ] **Tools.** Test GUI and Graphviz. Make `viz_map.py` output configurable (now `/tmp/map_info.pkl`). Isolate batch inputs from shared JSON until `config_convert.py` can filter entry files.

## Known issues and follow-up work

- [ ] Evaluate separate Traffic Manager (TM) connection and recovery limits. Preserve 120 s for rendering.
- [ ] [Client RSS](docs/S1_CAPTURE.md) grows about 0.19 KiB/frame. Measure sustained six-fisheye and HSS throughput, disk and memory before longer or concurrent runs.
- [ ] Retain `record_2026_1130_2300` for fisheye pose/extrinsic mismatch from frame 4416053. Time Town12 reload at shutdown.

## After the first release

- [ ] **Optional MCAP.** Exclude MCAP dependencies from the first release. Export via [RecordingReader.frame_groups()](docs/RECORDING_READER.md). Compare all 1,140 Town10HD observations across 19 streams, calibration, frames, simulation times and original distance hashes. Benchmark sharding, disk, seeks, truncation recovery and Foxglove before wider support or native writes.
- [ ] Keep KITTI and YOLO. Assess COCO and other exports after capture and decoding stabilize.

## First release evidence

- [x] **Clean install, 2026-12-26.** `644228a`, isolated CPython 3.12, bundled wheel. [Dependencies](requirements.txt), [444 tests](#evidence-1) and [two three-frame Town01_Opt runs](#evidence-2) passed. Server ticks resumed after each.
- [x] [Town02_Opt](#evidence-3) recorded 17 types, 20 streams, 400 observations in 1 s without skew. Town10HD replay passed [ZST](#evidence-4) and [NPY](#evidence-5), each 19 streams, 60 frames and 1,140 observations.
- [x] OpenCV Inferno replaced Matplotlib. XYZ and colors passed [66 offscreen LiDAR, semantic and HSS frames](#evidence-6). [445 tests](#evidence-7) include channel order.
- [x] [P0 review](docs/P0_FUNCTIONAL_REVIEW.md) passed 471 tests across capture, decoding, scheduling and tools. Verified 17 types, a 19-stream rig and eight recovery jobs. Detected five corruptions with no lost or duplicate publications. Extra V2X check failed.

## Baseline before migration (633fa9a)

- [x] Linux release and AdditionalMaps matched `carla-1.0-Linux`. Verified 35 files, 16 maps including 12 additions.
- [x] uv, CPython 3.12.3 and bundled wheel passed `uv pip check`. Client and server reported 1.0.
- [x] Offscreen RTX 4090 switched to Town01_Opt (255 spawns). API returned 320 × 240 RGB (307200 bytes) and nonempty LiDAR.
- [x] 65 tests passed. Three-frame capture failed before spawning at `self.tm.set_respawn_dormant_vehicles(True)` in `DataRecorder.setting_world_and_actors`.

## Completed migration work

### Recorder and sensors

- [x] **P0 TM.** CARLA 1.0 autopilot passed. Spawn conflict identified the failed vehicle and exited 1. Cleanup cleared actors and restored async ticks.
- [x] **P0 capture.** Both Town01_Opt runs passed the checks below.
- [x] **P1 profiles.** 13 profiles and three replacement vehicles passed the checks below.
- [x] **P1 sensors.** `fisheye_hss` passed calibration and alignment. `full_sensors_test` and `v2x_test` verified files, poses and broadcasts over three frames.
- [x] [Distance storage](docs/RT_DISTANCE_STORAGE.md) tested nine methods. Horizontal integer deltas, byte shuffle and Zstandard 1 saved 56.08%. All 360 hashes and legacy NPY reads passed.
- [x] [RT lenses](docs/RT_LENS.md) share RGB, distance and instance calibration and decoding. Six Town10HD views plus HSS passed 1,140 observations. Investigate long-range HSS visibility.
- [x] [Initial Town02_Opt smoke test](docs/SENSOR_ACCEPTANCE.md#all-sensor-smoke-test) covered 15 types, 18 streams, 360 observations and three radios. Offline checks caught a missing fisheye frame, truncated HSS, wrong CAM/custom IDs, black RGB and zero IMU.
- [x] [Surround IPM](docs/SENSOR_CAMERAS.md#surround-view-and-ipm) decoded 1,620 observations over 180 `surround_demo` frames. Overhead RGB/depth checked six seams and outer fields. Offline video and scaled IPM export passed.
- [x] [T1/T2](docs/SENSOR_ACCEPTANCE.md) initially covered 15 writers and specified 13 more blueprints. Regressions covered raw semantics, float32 flow, semantic LiDAR and both V2X types. Town12 passed 200 rainy-night groups.
- [x] [Unnamed actors](docs/CONTROLLED_MOTION.md) in `default` resolved from manifest and indexes. Six actors, seven streams, 21 observations in three frames.
- [x] [Motion controls](docs/CONTROLLED_MOTION.md) checked 16 flow frames, six DVS transitions and 1,200 radar returns. Checks detected component and sign errors.
- [x] [Controlled targets](docs/CONTROLLED_TARGETS.md) verified palette, two depth planes, first-frame instance recovery and bidirectional CAM/custom range at 35 m. Retained the Low rendering failure and two corrected reruns.
- [x] [API review](docs/CARLA_1_0_REVIEW.md) fixed static boxes, roadside poses, DVS axes, mixed-rate phases, route freezing, navigation, BEV and KITTI.

### Town10HD traffic and occlusion

- [x] [pedestrian_crossing](docs/PEDESTRIAN_CROSSING.md) aligned stationary fisheyes, HSS, instance images and tracks for 210 frames. Joint checks passed 138 consecutively.
- [x] [Moving ego](docs/PEDESTRIAN_OCCLUSION.md) tracked two pedestrians in traffic for 480 aligned frames. Front-left recovered the same identity after 71 hidden frames.
- [x] [Three routes](docs/TOWN10HD_BATCH.md) ran 120 s each, seeds 17, 73 and 131. All 7,200 frames aligned. The 23.35 s reel shows three events and checkpoints.
- [x] [Labels](docs/TOWN10HD_BATCH.md#labels-and-missing-frames) join poses and world data by absolute frame and time. KITTI checks pinhole cameras. Batch preview, 12 events and pairing after one deletion per route passed.
- [x] [Epic comparison](docs/TOWN10HD_RENDER_AB.md) passed three first-frame returns under stock and corrected rendering, 480 synchronized frames each. Single and batch launchers support corrected settings.
- [x] [Corrected batch](docs/TOWN10HD_CORRECTED_BATCH.md) aligned 93,600 observations across 7,200 frames. Three cars and six pedestrians retained IDs on reappearance. Demo 50.45 s.
- [x] [Traffic YAML](docs/TRAFFIC_FLOW.md) controls vehicles, crossings and signal timing/logging. Traffic produces occlusions naturally.
- [x] [Occlusion QA](docs/OCCLUSION_QA.md) keeps probes out of routine capture. Two 480-frame runs aligned 12,480 observations. Three first-frame returns passed. Wrong IDs and shifted HSS failed.
- [x] [Population](docs/TRAFFIC_POPULATION.md) supports independent counts, radii and seeds. TM and controllers moved eight cars and twelve pedestrians. Six fisheyes, HSS and tracks passed 120 frames.
- [x] [Traffic modules](docs/ARCHITECTURE.md#traffic-module-responsibilities) share settings, isolate candidates and seeds, retain IDs on failure. Two reruns matched trajectories and five reports stayed identical.

### Handoff, recovery and architecture

- [x] [T3 skill](.agents/skills/carla-dataset-capture/SKILL.md) passed [A1–A6](docs/CAPTURE_HANDOFF.md) including offline generation, MCP preflight, standard capture, independent CLI rerun and single/batch checks.
- [x] Background sampling and TM share `recording.seed` (default 42), logged in the manifest. Five initial positions matched across two Town12 runs and changed with seed 17.
- [x] [S1](docs/S1_CAPTURE.md) and [reader](docs/RECORDING_READER.md) passed one simulated Town01_Opt hour, 360 commits, 72,000 groups and 144,000 RGB/LiDAR observations. Checked decoding, trajectories, clocks, calibration and interruption recovery.
- [x] [Serial S2](docs/S2_BATCH.md) persisted plans, heartbeats and bounded retries. After camera timeout and restart, 101 attempts published 100 jobs once across two maps and two presets. Verified 1,000 groups and 2,000 observations.
- [x] [Parallel S2](docs/S2_PARALLEL.md) recovered two active recordings after outage and restart. Only job 41 retried. No mixing, gaps or duplicates. Speedup 1.68× overall, 1.94× for 40 fault-free jobs.
- [x] [Separate APIs](docs/ARCHITECTURE.md) for sessions, batches and verification. Vehicles and roadside units share spawning. One pass reads all actors. Passed 328 tests, 15 live types, two hooks, eight jobs per mode. Two 100-job reports matched bytewise.
- [x] [Unified requests, checkpoints and publication](docs/ARCHITECTURE.md) isolate simulator and preview dependencies. [Regression](docs/ARCHITECTURE_REGRESSION.md) passed three Town10HD runs, 32 groups and 272 observations. No recapture. Both historical reports matched.
- [x] [Post-refactor](docs/POST_REFACTOR_REGRESSION.md) checks passed three 120 s runs, 93,600 observations and nine immediate returns. Dual servers recovered two jobs among 100 with one retry and no gaps, mixing or duplicates.

## Repeat the map and sensor checks

Use a dedicated offscreen CARLA 1.0 server with AdditionalMaps and hardware ray tracing. From the repository root, set `--port` to its RPC port. Keep TM port 8000 free.

```sh
unset CARLA_MAP
.venv/bin/python data_recorder.py --profile fisheye_hss --port 2000
.venv/bin/python tests/smoke_sensor_profiles.py --port 2000
```

### Acceptance criteria for maps and new sensors

| Check | Required result |
| --- | --- |
| Profiles | Load all without overrides. Resolve custom maps against installed names. Check spawn indices, drivable lanes and vehicle blueprints. Name missing maps. |
| Attributes | Apply and read back every explicit sensor field, including nested `attributes`, through the recorder. Identify invalid sensor and field. |
| Timing | Decode ≥3 consecutive synchronized frames. Match file, index and pose by absolute frame and time. |
| [Fisheye](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#ray-traced-lens-camera) | `sensor.camera.rt_lens`, Kannala–Brandt, 640 × 480 PNG. Focal lengths (211.2, 211.2) px, center (320, 240). Check normalized and pixel intrinsics and four ordered distortion terms in `sensor_metadata.json` and `camera_info.csv`. Verify optical axes, mount and world pose. Co-located pinhole reprojection requires ≥12 matches below 3 px and filtered median <3 px. |
| HSS | `sensor.lidar.hss_lidar`, 128 channels. Verify horizontal resolution, indexed PLY counts, finite float32 XYZ and intensity. Axes forward/left/up. Unit-test Y sign and intensity. |
| Regression | Pass unit, targeted format/config and both P0 runs. Log maps, profiles and results. |

Verify custom V2X broadcasts between two cars and one roadside unit. JSON retains payloads and frame IDs. `dataset_info.json` keys duplicate sensors by `actor_name/sensor_name`, others by name.

**2026-11-30.** 87 tests passed. Spawn counts for Town01_Opt, Town02_Opt, Town03_Opt and Town10HD_Opt were 255, 101, 265 and 155. Checked 88 sensor setups and Lincoln MKZ, Dodge Charger police and Mini Cooper mounts.

`raw_data/record_2026_1130_2203` covered frames 6814685–6814687 at 0.05 s with 23773, 23559 and 23524 points. Reprojection passed 20/29 matches, median 1.29 px. Rasterized `sensor.camera.rgb_fisheye` showed artifacts on Linux RTX 4090 at Low.

## Repeat the P0 live check

```sh
.venv/bin/python tests/smoke_recording.py --port 2000
```

The `simple` test runs twice without traffic. Each `raw_data/record_*` contains three 800 × 600 front PNGs and nonempty roof PLYs. Verify point counts, ego metadata and clocks across `poses.csv`, `vehicle_status.csv`, `master_index.csv` and `sensor_index.csv`. Check the server ticks independently after each run. Save printed directories and frame IDs.

## Local evidence

Under `raw_data/audits/first_release_20261226-NI1aQo4Q/` on the capture host, outside Git.

- <a name="evidence-1"></a>444 tests — `source-unit.log`
- <a name="evidence-2"></a>Basic runs — `p0.log`
- <a name="evidence-3"></a>All sensors — `live/report.json`
- <a name="evidence-4"></a>ZST — `town10.json`
- <a name="evidence-5"></a>NPY — `npy.json`
- <a name="evidence-6"></a>Clouds — `clouds.json`
- <a name="evidence-7"></a>445 tests — `final-unit.log`
