# YOLO acceptance tests for multiple traffic lights in one frame

[Chinese version](YOLO_TRAFFIC_LIGHTS_CN.md)

These tests cover visible, spatially separated signal heads in CARLA 1.0. They use the project's training classes. Red lights use class 82 and green lights use class 81. Yellow lights, unlit signals and signals with insufficient color evidence use the generic traffic light class 9. Traffic signs use class 80.

| Check | Pass criteria |
| --- | --- |
| Recording and phase changes | Record at least 40 consecutive world frames with co-located pinhole RGB, semantic and instance cameras that share the same intrinsics. Include at least two independently controllable traffic lights in the image. Swap red and green between two phases lasting at least 20 frames each. Read the actual states of both actors for every retained frame and record their IDs, the world frame number and the simulation time. |
| Synchronization | Each frame must have exactly one matching RGB image, semantic image, instance image and actor state record. World frames must be consecutive and timestamps must agree within 1 µs. Warm up before recording. Any discrepancy between the rendered image and the recorded state during capture fails the test. |
| Per-box validation | Determine visible object boxes independently from instance masks and actor positions. Convert the TXT output of the production YOLO CLI back to pixel coordinates and match exported boxes to reference boxes one to one. Each eligible object must have an IoU ≥ 0.90 and a class that exactly matches its actor state in that frame. Check every exported box in every frame. No missing, extra, duplicate or out-of-bounds boxes are allowed. Also verify the boxes and classes of any traffic signs. |
| Regression | Each signal head must retain the correct classification after swapping the image positions of the red and green lights or changing the contour traversal order. Yellow signals and heads without color evidence must retain the generic class. Run the repository's full unit test suite. |

Each reference box tightly encloses one visible connected component of an instance. Coordinates include the lower bound and exclude the upper bound on each axis. Evaluate fully visible objects using the exporter's minimum box area of 150 px². Per-box results retain the frame number, timestamp, actor ID, reference and exported boxes, both classes and IoU.

## Day and night acceptance criteria for four signal states

Use the same fixed viewpoint and three 2560 × 600 cameras. Record one run each in `ClearNoon` and `ClearNight` at 20 Hz, with 108 consecutive world frames per run. Follow the table from left to right, holding each phase for 12 frames and changing only one light at a time. Warm up before the first recording. Include the first frame after each phase change in the test.

| OpenDRIVE ID | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 477 | Red | Yellow | Yellow | Off | Off | Green | Green | Red | Red |
| 465 | Green | Green | Off | Off | Yellow | Yellow | Red | Red | Green |

Evaluate the two runs independently. Each must meet all of the following criteria.

- Use the actual states read from both lights after each tick as ground truth. They must match the schedule exactly. Export red as 82 and green as 81. Keep distinct boxes for yellow and unlit signals and export both as 9. Each run must contain 216 traffic light boxes, including 48 yellow and 48 unlit signals. Counts of incorrect classes and missing, extra, duplicate or out-of-bounds boxes must all be 0. Each box must have an IoU ≥ 0.90. State and sensor timestamps must agree with world time within 1 µs.
- For each transition, check the frame before the change, the first frame of the new phase and the following frame individually. Each run has 8 first frames. The results for both the light that changes and the light that holds its state must be correct. Per-box records identify the light's OpenDRIVE ID, position relative to the transition, actual state and exported class.
- Yellow and unlit signals share class 9. Verify the actual transitions separately using raw RGB. For each weather setting and signal head, select the 32 instance pixels in the middle third of the instance box with the largest brightness difference between yellow and off. Use stable frames from the second half of each phase as references. Cross-validate by frame parity, comparing each frame only against references from the opposite group. Mean reference brightness must differ by at least 15 levels on an 8-bit grayscale. Every yellow observation must be brighter than the midpoint of the two references and every unlit observation must be darker. This includes the first frame of direct transitions from yellow to off and from off to yellow. Save the brightness and threshold for each frame.

## Reproduction steps and live recording results

Run the commands below on a dedicated CARLA 1.0 server. The recording script loads Town02_Opt, freezes automatic traffic light cycles, locates the lights with OpenDRIVE IDs 477 and 465 and swaps their states before frame 41. It calls `get_state()` after each world tick. The validator projects the signal head centers returned by `get_light_boxes()` onto an independent instance image to associate actors with visible boxes. The YOLO exporter uses only RGB and the semantic palette. See the [CARLA 1.0 TrafficLight API](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/python_api.md#carla.TrafficLight).

```sh
.venv/bin/python tests/record_yolo_traffic_lights.py --port 2940 --output-root raw_data/yolo_lights
# Set RUN to the directory name printed at the end of the recording script, e.g. record_2026_1205_2215.
RUN=record_2026_1205_2215
.venv/bin/python label_tools/yolo_label.py -r "raw_data/yolo_lights/$RUN" -v junction -c rgb -s semantic
.venv/bin/python tests/validate_yolo_traffic_lights.py "raw_data/yolo_lights/$RUN" \
    "dataset/yolo_lights/$RUN/junction/yolo" --output "raw_data/yolo_lights/$RUN/evaluation"
```

On 2026-12-05, a fixed-camera recording in Town02_Opt under ClearNight at 20 Hz covered world frames 1832659–1832738. The two signal heads swapped states simultaneously in frame 1832699, with 40 frames per phase. The maximum time offset between the three cameras and the actor states was 0. Running the exporter from commit `fcabebb` and the corrected exporter on identical input reduced classification errors from 122 to 0 across 160 boxes. The corrected output contained 80 boxes each for red and green. All matched their instance reference boxes pixel for pixel. The source images also contained two connected traffic sign components with box areas of 140 and 85 px², both below the export threshold.

### Day and night recordings of all four states

| Weather | World frame range | Yellow exported as 9 | Off exported as 9 | Red exported as 82 | Green exported as 81 | Correct boxes on the first frame after a change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ClearNoon | 138141–138248 | 48/48 | 48/48 | 60/60 | 60/60 | 16/16 |
| ClearNight | 245045–245152 | 48/48 | 48/48 | 60/60 | 60/60 | 16/16 |

In each run, all 108 raw frames from each RGB, semantic and instance camera passed validation. All 432 exported boxes matched the reference boxes pixel for pixel. The maximum time offset was 0. All 192 observations of yellow and unlit signals passed the brightness check for the middle lamp. When light 477 switched from yellow to off, brightness fell from 139.2 to 49.2 during the day and from 255.0 to 46.5 at night, measured from the preceding frame to the first frame of the new phase. For light 465 switching from off to yellow, the corresponding values were 52.5 → 138.4 during the day and 18.8 → 255.0 at night. All values are 8-bit grayscale levels. In a control experiment, we replaced the RGB image of the first daytime yellow-to-off transition frame (138177) in memory with the previous frame's image. The exported class remained 9. The brightness check correctly reported one error for that light in that frame.

Record each run in sequence on a dedicated server. After each run, set `RUN` to the directory name printed by the recording script and `WEATHER` to the weather used for that run.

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

`boxes.csv` stores every exported box and its instance reference box. `transitions.csv` records both lights for each of the 8 transitions, covering the previous frame, the first frame of the new phase and the following frame. The corresponding `boundary_offset` values are −1, 0 and 1. The `role` field indicates whether the light changes or holds its state at that boundary. `acceptance.json` contains box counts by state, transition frame numbers, minimum IoU and brightness references.
