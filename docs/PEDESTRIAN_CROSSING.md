# Town10HD pedestrian crossing

[Chinese version](PEDESTRIAN_CROSSING_CN.md)

## Repeat the run

Start an [Epic offscreen server](../AGENTS.md). From the repository root, substitute the recording path after capture.

```sh
.venv/bin/python data_recorder.py --profile pedestrian_crossing
.venv/bin/python tests/validate_pedestrian_recording.py raw_data/record_YYYY_MMDD_HHMM
.venv/bin/python tools/preview_recording.py raw_data/record_YYYY_MMDD_HHMM --crossing --full
```

In Town10HD_Opt, keep the ego vehicle stationary (`parked: true`) without background traffic. Set scene crossing probability and navigation seed. Each named `pedestrians.crossings` entry needs a release blueprint, walkable endpoints across the road (right-handed world meters) and speed in m/s. Hold within 0.5 m of arrival.

The synchronous client spawns each [walker](https://carla-ue5.readthedocs.io/en/latest/core_actors/#walkers) and `controller.ai.walker`. Report failures. On exit or initialization failure, stop controllers and destroy all spawned actors. Preserve pedestrian-free configurations.

## Acceptance

- Match `dataset_info.json` actor/controller IDs, blueprints and crosswalk polygons to `pedestrian_tracks.csv` poses, lane occupancy, arrival and world labels. Require one actor across both sides, endpoint errors ≤1.5 m, travel ≥5 m, ≥1 lane frame and step displacement ≤speed × Δt + 0.15 m.
- Check calibration. Align six BGRA fisheyes, instance reference, HSS PLY, tracks and world objects by master frame within 1 µs. Lock the first unique 16-bit instance match. Visibility varies by view.
- Require ≥10 consecutive frames with ≥5 instance pixels, ≥80% projected inside the co-mounted fisheye box, median foreground difference ≥8 gray levels and ≥3 HSS hits in the oriented box above its bottom 18 cm. Use the pixelwise median of 11 evenly spaced frames as background. Log zeros too. HSS supports geometry only.
- Decode the preview to check frame count, duration and size. Match raw views, orange PLY points and green tracks by source frame.

## First run

2026-12-04 · CARLA 1.0 · RTX 4090 · clean `381bd16` · `raw_data/record_2026_1204_2206`

| Check | Result |
| --- | --- |
| Frames | 517846–518055 at 0.05 s. All 1260 fisheye, 210 instance and 210 HSS files decoded. Maximum offset 0 s. |
| Walker / controller / instance | 58 / 59 / 1769. Travel 16.43 m, crosswalk and lane overlap 74 frames, final error 0.47 m. |
| Stable code for 210 frames | ≥89.95% inside, 43–156 returns. 181 passed, 138 consecutive. Only brightness failed in 29. |
| `crossing_preview.mp4` | 252 frames, 1440 × 810, 24 fps, 10.5 s. Restored async mode with no walkers or controllers left. |
