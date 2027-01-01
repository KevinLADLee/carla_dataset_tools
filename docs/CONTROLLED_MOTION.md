# Live acceptance tests for unnamed actors and sensor motion

[Chinese version](CONTROLLED_MOTION_CN.md)

Record with matching CARLA 1.0 client and server versions in synchronous mode at a fixed time step. Save the effective configuration, world frame IDs, simulation times, independent references and per-frame measurements. We set the following criteria before capture.

| Test | Pass criteria |
| --- | --- |
| Default profile manifest | Use the standard recorder with the actors, sensors, map and sampling settings in `default`. Shorten the run to three frames. Starting only from the run directory and `dataset_info.json`, use the registered actors, sensors and indices to locate 6 distinct actors and 7 observation streams. Decode 21 observations across three consecutive frames. For every stream, verify type, payload, pose, frame association and timestamp alignment (≤1 µs). Sensors that share a name across actors must never overwrite each other. |
| Optical flow in motion | Fix a high-contrast textured reference. Include a stationary segment and separate single-axis motions along both axes. In the stationary interior ROI, median displacement magnitude must be <0.5 px. Use at least 12 unoccluded interior RGB features for each horizontal and vertical test with reference displacements of 5–20 px. Compare raw flow to displacement of matched RGB features in each frame. Require median vector error <2 px in moving frames. Swapping components or reversing direction must fail. |
| DVS light transitions | Fix camera pose, exposure and thresholds. Disable positive and negative threshold noise. Repeat dark → bright → dark three times in the same ROI. Verify the direction of each stimulus with independent RGB images. Require ON events in each brightening window and OFF events in each darkening window. Retain native pixel coordinates, nanosecond event times, polarities and callback status for each stationary frame. Report both polarity counts for all six transitions. Reversing polarity must fail. |
| Moving radar target | Fix the radar and retain the vehicle's identity, actual velocity and pose. Drive toward and away from the radar along the line of sight. Require at least one confirmed target return in each segment. Report target return counts and measured and reference radial velocities per frame. Compare each return against the velocity projection along its own line of sight using the native CARLA 1.0 sign convention. Require an error ≤0.25 m/s for every target return. Reversing the velocity sign must fail. |

See the [camera checks](SENSOR_CAMERAS.md) and [radar checks](SENSOR_LIDAR_NAV_V2X.md) for raw formats, coordinate conventions and independent reference methods for optical flow, DVS and radar.

## Live results from 2026-12-05

We used a CARLA 1.0 server and its matching Python wheel. We recomputed each result offline from local raw files. The following links are relative to the local repository. Git ignores raw recordings.

| Recording | Results |
| --- | --- |
| Default profile, Town02_Opt, 68801–68803 | The run retained the five default recording vehicles, one roadside unit and 63 background vehicles. All 63 spawned. Given only the run directory, the reader used the manifest and indices to locate six RGB streams and one rotating LiDAR stream. All 18 PNGs and 3 nonempty PLYs decoded. Across 21 observations, the maximum pose timestamp offset from the world frame was 0. Replaying the incomplete manifest from before the fix still detected the error. [Per-file inventory](#evidence-1) |
| Optical flow in motion, Town02_Opt, 514389–514411 | All 7 stationary frames had a median ROI displacement of 0 px. Motion to the left, right, down and up covered 4 frames each, yielding 2,803 independent RGB feature pairs at 171–177 pairs per frame. The highest per-frame median endpoint error was 0.6051 px. Swapping the components and reversing both signs each failed 16/16 moving frames. Convert raw floating-point flow to pixel displacement positive to the right and down with `(u × W / 2, −v × H / 2)`. [Per-frame errors](#evidence-2) |
| DVS, Town02_Opt, 41–82 | A fixed camera faced traffic light 465 in OpenDRIVE. An RGB camera at the same pose independently measured the brightness of the middle lamp. Native DVS callbacks arrived in all 42 frames. In all 6 transition windows, the dominant polarity agreed with the RGB change for both the whole window and its first frame. Reversing polarity in a temporary copy of all 42 raw packets left every RGB check passing and failed all 6 polarity checks. [Per-frame counts](#evidence-3) · [Reversed polarity control](#evidence-4) |
| Moving radar target, Town10HD_Opt, 275463–275522 | With the radar fixed and gravity disabled for the single target vehicle, the vehicle remained stationary, approached at 4 m/s and receded at 4 m/s along a level path above the road. Each segment lasted 20 frames. World rays and the vehicle bounding box independently identified target returns for each beam. The same frame's vehicle velocity supplied the line-of-sight projection. All 400 target returns in each segment passed. Maximum radial velocity error was 2.40 × 10⁻⁷ m/s and maximum stationary slant range error was 0.1241 m. Reversing the signs of all 800 moving returns put each outside tolerance. The checks also detected a single sign reversal and a one-tick pose shift in one frame. [Per-return comparison](#evidence-5) · [Single-error controls](#evidence-6) |

### Six DVS transitions

Each stimulus lasted 6 frames at 0.05 s per step. Brightness below is the 95th percentile grayscale value of a fixed ROI in the frame before the transition and in the window's last frame. Even with threshold noise disabled, the first 6 static dark frames produced 40,581 events in this ROI. We retained both polarity counts and compared the dominant polarity with independent RGB measurements. [Full window report](#evidence-7)

| World frames | Stimulus | RGB grayscale | Window ON / OFF | First frame ON / OFF |
| --- | --- | --- | --- | --- |
| 47–52 | Brighten | 114 → 255 | 24,237 / 18,084 | 14,942 / 7,029 |
| 53–58 | Darken | 255 → 113 | 24,340 / 31,841 | 6,831 / 14,283 |
| 59–64 | Brighten | 113 → 255 | 25,194 / 17,783 | 15,825 / 6,708 |
| 65–70 | Darken | 255 → 112 | 25,337 / 31,382 | 7,438 / 14,425 |
| 71–76 | Brighten | 112 → 255 | 24,314 / 18,104 | 14,840 / 6,798 |
| 77–82 | Darken | 255 → 113 | 24,999 / 31,465 | 6,840 / 14,545 |

## Rerun the tests

Use the matching virtual environment from the repository root. The capture scripts require a dedicated CARLA server. On a single GPU with limited memory, run the tests sequentially. Give each test a fresh output directory. The DVS and radar tests control stimuli through the Python API and use the project's sensor writers. Radar uses the server's current empty scene. The commands below load Town10HD_Opt before radar capture to reproduce the test scene.

```sh
.venv/bin/python -c "from pathlib import Path; import yaml; p = yaml.safe_load(Path('config/profiles/default.yaml').read_text()); p['recording']['frame_total'] = 3; Path('raw_data/default-three.yaml').write_text(yaml.safe_dump(p, sort_keys=False))"
.venv/bin/python data_recorder.py --port 2000 --config raw_data/default-three.yaml --output-root raw_data/default-three
.venv/bin/python tests/smoke_motion_flow.py --port 2000 --output-root raw_data/controlled-flow
.venv/bin/python tests/smoke_dvs_stimulus.py raw_data/controlled-dvs --port 2000
.venv/bin/python -c "import carla; c = carla.Client('127.0.0.1', 2000); c.set_timeout(90); c.load_world('Town10HD_Opt')"
.venv/bin/python tests/smoke_moving_radar.py raw_data/controlled-radar --port 2000 --record
```

To check this run offline, only the saved files and the virtual environment are required.

```sh
audit=raw_data/audits/manifest-motion-qh0clu
.venv/bin/python tests/smoke_default_manifest.py "$audit/manifest/recordings/record_2026_1205_2245"
.venv/bin/python tests/smoke_motion_flow.py --verify "$audit/flow/record_2026_1205_2244"
.venv/bin/python tests/smoke_dvs_stimulus.py "$audit/dvs/record02" --check-only
.venv/bin/python tests/smoke_moving_radar.py "$audit/radar/recording"
```

## Local evidence

Paths are relative to the repository root on the capture machine. Git excludes recordings and generated reports.

- <a name="evidence-1"></a>Per-file inventory — `raw_data/audits/manifest-motion-qh0clu/manifest/acceptance.json`
- <a name="evidence-2"></a>Per-frame errors — `raw_data/audits/manifest-motion-qh0clu/flow/record_2026_1205_2244/motion_flow_acceptance.json`
- <a name="evidence-3"></a>Per-frame counts — `raw_data/audits/manifest-motion-qh0clu/dvs/record02/measurements.csv`
- <a name="evidence-4"></a>Reversed polarity control — `raw_data/audits/manifest-motion-qh0clu/dvs/inverted-control.json`
- <a name="evidence-5"></a>Per-return comparison — `raw_data/audits/manifest-motion-qh0clu/radar/recording/per_hit.csv`
- <a name="evidence-6"></a>Single-error controls — `raw_data/audits/manifest-motion-qh0clu/radar/negative_faults.json`
- <a name="evidence-7"></a>Full window report — `raw_data/audits/manifest-motion-qh0clu/dvs/record02/acceptance.json`
