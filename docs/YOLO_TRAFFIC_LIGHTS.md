# YOLO checks for multiple traffic lights

[Chinese version](YOLO_TRAFFIC_LIGHTS_CN.md)

Use a dedicated CARLA 1.0 server in Town02_Opt. Freeze separate, visible signal heads 477 and 465 (OpenDRIVE). Classify red as 82, green as 81, yellow, off or uncertain as 9, signs as 80.

| Check | Required for every frame |
| --- | --- |
| Sync | Warm up co-located pinhole RGB, semantic and instance cameras with matching intrinsics. Require one image each per consecutive tick, actual actor IDs and states from `get_state()` after tick, world frame and simulation times within 1 µs. Reject any rendering lag. |
| Reference | Project [get_light_boxes()](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/python_api.md#carla.TrafficLight) centers into the instance mask. Use tight half-open boxes around fully visible connected components ≥150 px² by box area. |
| Export | Feed only RGB and semantic colors to YOLO. Convert TXT to pixels. Require a one-to-one match including signs, IoU ≥0.90, correct classes and in-bounds boxes regardless of position or contour order. Run all unit tests. |

## Red/green swap

Record ≥40 frames, ≥20 per phase. Replace `RUN` with the printed directory name after each capture.

```sh
.venv/bin/python tests/record_yolo_traffic_lights.py --port 2940 --output-root raw_data/yolo_lights
# Set RUN to the directory name printed at the end of the recording script, e.g. record_2026_1205_2215.
RUN=record_2026_1205_2215
.venv/bin/python label_tools/yolo_label.py -r "raw_data/yolo_lights/$RUN" -v junction -c rgb -s semantic
.venv/bin/python tests/validate_yolo_traffic_lights.py "raw_data/yolo_lights/$RUN" \
    "dataset/yolo_lights/$RUN/junction/yolo" --output "raw_data/yolo_lights/$RUN/evaluation"
```

On 2026-12-05, fixed ClearNight at 20 Hz covered 1832659–1832738, swapping both lights at 1832699. On identical inputs, errors fell from 122 (`fcabebb`) to 0. All 160 boxes matched exactly, 80 per color, 0 µs skew. Signs at 140 and 85 px² fell below threshold.

## Four states by day and night

Run each weather separately at 20 Hz, fixed 2560 × 600. Require 108 frames matching this schedule, 12 per phase. Validate both lights through all 8 changes including the first new frame.

| ID | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 477 | Red | Yellow | Yellow | Off | Off | Green | Green | Red | Red |
| 465 | Green | Green | Off | Off | Yellow | Yellow | Red | Red | Green |

Distinguish class 9 states in raw RGB by light and weather. Use opposite-parity references from each phase's second half. Within the box's middle third, choose the 32 instance pixels with greatest yellow/off contrast. Reference means must differ by ≥15 grayscale levels (8-bit). Save brightness and threshold per frame. Yellow must exceed the midpoint and off must fall below it.

```sh
.venv/bin/python tests/record_yolo_traffic_lights.py --port 2940 --four-state ClearNoon --output-root raw_data/yolo_four/day
.venv/bin/python tests/record_yolo_traffic_lights.py --port 2940 --four-state ClearNight --output-root raw_data/yolo_four/night

# Daytime example. For night, set PERIOD to night and WEATHER to ClearNight and use the nighttime RUN.
PERIOD=day
WEATHER=ClearNoon
RUN=record_2026_1205_2222
RUN_PATH="yolo_four/$PERIOD/$RUN"
.venv/bin/python tests/validate_sensor_recording.py "raw_data/$RUN_PATH"
.venv/bin/python label_tools/yolo_label.py --record "raw_data/$RUN_PATH" -v junction -c rgb -s semantic
.venv/bin/python tests/validate_yolo_traffic_lights.py "raw_data/$RUN_PATH" "dataset/$RUN_PATH/junction/yolo" \
    --four-state "$WEATHER" --output "raw_data/$RUN_PATH/evaluation"
```

Check `boxes.csv` for both boxes, classes, IDs, time and IoU. In `transitions.csv`, `boundary_offset` spans −1, 0, 1 and `role` identifies changing and steady lights. `acceptance.json` summarizes counts, transition frames, minimum IoU and brightness references.

| Weather | World frames | Yellow, off each | Red, green each | First-frame boxes |
| --- | --- | --- | --- | --- |
| ClearNoon | 138141–138248 | 48/48 | 60/60 | 16/16 |
| ClearNight | 245045–245152 | 48/48 | 60/60 | 16/16 |

All streams passed with 0 µs skew, 216 exact boxes per run and 192 brightness checks overall. For 477 switching off, day/night levels fell 139.2→49.2 and 255.0→46.5. For 465 switching to yellow they rose 52.5→138.4 and 18.8→255.0. Reusing the previous RGB at 138177 kept class 9 but triggered exactly one brightness error.
