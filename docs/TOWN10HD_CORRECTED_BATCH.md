# Town10HD batch with corrected rendering

[Chinese version](TOWN10HD_CORRECTED_BATCH_CN.md)

## Acceptance criteria set before capture

1. Use CARLA 1.0, Town10HD_Opt, Epic quality, 64 samples per fisheye pixel, blocking readback and the three occlusion corrections in a separate user directory. Retain the original batch's strict routes and seeds, using seed 17 for the westbound route, 73 for the eastbound route and 131 for the southbound route. Reuse the parked Tesla, van, background traffic and four pedestrians driven by CARLA controllers from the earlier comparison. Start a separate server for each segment and save the manifest, actual YAML, render settings and configuration hash.
2. At 20 Hz, each 120-second segment must have 2,400 consecutive ticks spanning 119.95 seconds between first and last timestamps. Decode all PNGs and PLY files for 2,400 frames from each of the six fisheyes, six co-located instance references and HSS. Frame IDs and timestamps must increase in step with the master index. Require zero missing, duplicate, out-of-order or extra frames and an absolute timestamp error of at most 1 µs. Verify vehicle status, world snapshots, pedestrian tracks and paired camera poses. Check fisheye reprojection frame by frame and report zero HSS returns inside a box separately.
3. The ego vehicle must travel at least 50 m and come within 10 m of its original route checkpoint. At least one background vehicle must travel 5 m. All four pedestrians must reach the opposite side with continuous tracks and stable world IDs.
4. For each named target, record physical rays and instance images at all six camera positions on every frame. Lock the original instance code before occlusion. Require at least 3 consecutive frames of independently confirmed geometric occlusion with no pixels of the original instance anywhere in the image. On the first subsequent frame where at least two rays confirm visibility, the original instance must appear in the projected box and at least one ray-hit pixel must carry its code. Report the first silhouette pixel, first geometrically confirmed frame, target pixel count and corresponding HSS point count inside the box separately. Include all complete events, with at least one vehicle and one pedestrian event per segment. Count entries from outside the field of view, partial occlusions and uncertain geometry separately. A correct result one frame later cannot substitute for a missing first-frame match.
5. Use all three new segments for the demonstration video. Include representative vehicle and pedestrian reappearances and all three routes. Retain source frame IDs, seeds, camera names, instance codes and an edit list. Fully decode the H.264 MP4 at 20 fps and verify dimensions, frame count and source ranges for each clip.

## Repeat and inspect the run

Run the commands below from the repository root with a new output directory. The first run creates a batch plan and archives each segment's actual configuration. After interruption, repeat the command in the same directory to reuse complete segments that pass configuration checks.

```sh
.venv/bin/python tools/town10hd_batch.py raw_data/batches/town10hd_corrected_repeat --port 3140 --reappearance
```

`--reappearance` enables the rendering corrections and records independent geometric evidence at all six camera positions. The seeds and ego routes come from the original batch YAML. The added targets use the definitions from the earlier 480-frame comparison. Each recording directory contains the input `capture.yaml`, rendering settings `Engine.ini`, geometric reference `visibility_rays.jsonl`, per-frame identities `reappearance_frames.csv`, reappearance events `reappearance.json` and full multi-sensor checks `occlusion_acceptance.json`. The batch's `edit.json` maps video frames to source recordings. Circles mark geometric sample centers in the video. Mint green highlights the original instance code in the detail view. HSS counts inside the box refer to the first frame with geometric confirmation.

The six instance references cover delivery_van, traffic_sedan, traffic_suv, parked_target and four crossing pedestrians. Independent rays sample up to 65 m. A complete vehicle occlusion requires every ray to hit another vehicle first and the original instance to disappear entirely. At each camera, discard votes assigning one instance code to multiple targets, then combine evidence from all cameras at the same world tick. Ambiguous views abstain. Each tick contributes at most one vote. A unique association must hold across at least three distinct world frames before it becomes fixed. A reappearance also requires a pre-occlusion hit with the same code in that camera. Each run establishes its own associations. The same vehicle or pedestrian can have a different code under another seed.

## Negative controls on recorded data

In a copy of the seed 17 recording, we swapped the parked Tesla's code 1931 with the occluding van's 1708 at frame 8,281. The Tesla's projected box still contained 37,371 pixels with its original code, but none of the reference pixels that hit the Tesla had that code. The check correctly failed. Swapping 2276 and 2262 on the pedestrian's first frame, 8,251, also triggered an error on that frame. Shifting one HSS timestamp by 50 ms failed the clock check even though the index still had all 2,400 entries. The original file SHA-256 hashes remained unchanged. [Fault injection on recording copies](#evidence-1)

## Batch provenance

We compared all three original recording YAMLs against the current settings field by field. Each seed retained the ego spawn point, all strict route waypoints and speeds, 13 sensor streams, world time step and recording settings. Each segment used a fresh CARLA server, a separate render directory and its own world frame IDs. [Three-route comparison](#evidence-2)

The first westbound attempt received a termination signal after writing 787 groups of visibility records. We archived it separately. A subsequent server launch also produced no complete recording. The accepted westbound segment started over and recorded all 2,400 frames. The batch report and video reference only complete runs. [Interruption log](#evidence-3)

## Live results from 2026-12-06

All three segments passed the predefined criteria. Each covered 120 seconds and 2,400 consecutive world frames. All four pedestrian tracks reached the opposite side. Events in the table count each camera independently. [Batch acceptance JSON](#evidence-4)

| Seed and route | World frames | Ego distance | Closest checkpoint distance | Vehicle / pedestrian reappearances | Missing or incorrect first-frame codes |
| --- | --- | ---: | ---: | ---: | ---: |
| [17 · Westbound](#evidence-5) | 8058–10457 | 216.26 m | 0.36 m | 1 / 2 | 0 |
| [73 · Eastbound](#evidence-6) | 9166–11565 | 235.22 m | 0.18 m | 1 / 2 | 0 |
| [131 · Southbound](#evidence-7) | 8888–11287 | 196.32 m | 0.18 m | 1 / 2 | 0 |

### First frame after occlusion

We checked 345,600 records frame by frame for 4 named vehicles and 4 pedestrians across six camera positions. All eight targets in each run had unique associations. The three routes share the same initial stretch. All nine complete events involved the same parked Tesla and the same crossing pedestrian, who experienced full occlusion in two cameras. Another 19 candidate transitions reached only partial occlusion. Two unnamed background vehicles participated in the scenario and world trajectory checks. Pixel-level first-frame verification covered the eight named targets.

| Seed | Target and view | Original code | Consecutive fully occluded frames | First silhouette frame | First geometric confirmation | Target pixels at confirmation | HSS points inside box in that frame |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | Pedestrian return_02 · front | 2276 | 52 | 8249 | 8251 | 243 | 0 |
| 17 | Pedestrian return_02 · front-left | 2276 | 92 | 8275 | 8275 | 176 | 93 |
| 17 | Tesla · front-left | 1931 | 62 | 8276 | 8281 | 4533 | 398 |
| 73 | Pedestrian return_02 · front | 2246 | 52 | 9357 | 9359 | 243 | 0 |
| 73 | Pedestrian return_02 · front-left | 2246 | 92 | 9383 | 9383 | 176 | 78 |
| 73 | Tesla · front-left | 1931 | 62 | 9384 | 9389 | 4533 | 412 |
| 131 | Pedestrian return_02 · front | 2258 | 52 | 9079 | 9081 | 243 | 0 |
| 131 | Pedestrian return_02 · front-left | 2258 | 92 | 9105 | 9105 | 176 | 90 |
| 131 | Tesla · front-left | 1931 | 62 | 9106 | 9111 | 4533 | 446 |

In every event, at least one independent ray hit a pixel with the original instance code on the first frame of geometric visibility. Silhouette pixels appeared 5 frames earlier for the front-left Tesla and 2 frames earlier for the front pedestrian. The front-left pedestrian's pixels appeared at geometric confirmation. The three front-view pedestrian reappearances had zero HSS returns inside the target box. Each of those world frames still had a complete, synchronized HSS point cloud. [Westbound frame evidence](#evidence-8) · [Eastbound frame evidence](#evidence-9) · [Southbound frame evidence](#evidence-10)

### Sensors and world tracks

Across three segments, we decoded 43,200 fisheye RGB images, 43,200 paired instance images and 7,200 HSS frames. All 13 stream indices had zero missing, duplicate, out-of-order or extra frames. The maximum offset from the master clock was 0 s. At each tick, we reprojected the instance boundaries onto the recorded fisheye RGB images at all six camera positions. Each segment and camera had a median edge distance of 0.955 pixels. The mean fraction within 3 pixels ranged from 93.21% to 97.04%.

In each segment, 154 world object IDs, including vehicles on the map, covered all 2,400 frames with timestamps matching the master index. The maximum position discrepancy between status records and world coordinates for the five named vehicles was 0 m. The largest displacement between adjacent frames over all objects was 0.2921, 0.2925 and 0.2964 m for the three runs respectively. [Westbound tracks](#evidence-11) · [Eastbound tracks](#evidence-12) · [Southbound tracks](#evidence-13)

### Demonstration video

Each route contributes three clips showing the first pedestrian reappearance frame, the first vehicle reappearance frame and the route checkpoint, for nine clips in total. The six fisheye views, highlighted original instance and HSS points share the same world frame. The checkpoint shows a ground-plane IPM stitched from all six views. The H.264 video runs for 50.45 seconds at 1440 × 810 and 20 fps. An independent check decoded all 1,009 frames and compared each clip range, configuration hash, event instance and the contents of nine key frames with the original master index. [Watch the demonstration](#evidence-14) · [Edit and source frame mapping](#evidence-15) · [Video verification](#evidence-16)

## Local evidence

Paths are relative to the repository root on the capture machine. Git excludes recordings and generated reports.

- <a name="evidence-1"></a>Fault injection on recording copies — `raw_data/batches/town10hd_corrected_20261206/west_avenue/record_2026_1206_1223/negative_controls.json`
- <a name="evidence-2"></a>Three-route comparison — `raw_data/batches/town10hd_corrected_20261206/route_comparison.json`
- <a name="evidence-3"></a>Interruption log — `raw_data/batches/town10hd_corrected_20261206/preflight/interrupted_west/interruption.json`
- <a name="evidence-4"></a>Batch acceptance JSON — `raw_data/batches/town10hd_corrected_20261206/batch_acceptance.json`
- <a name="evidence-5"></a>17 · Westbound — `raw_data/batches/town10hd_corrected_20261206/west_avenue/record_2026_1206_1223/batch_validation.json`
- <a name="evidence-6"></a>73 · Eastbound — `raw_data/batches/town10hd_corrected_20261206/east_avenue/record_2026_1206_1308/batch_validation.json`
- <a name="evidence-7"></a>131 · Southbound — `raw_data/batches/town10hd_corrected_20261206/south_corridor/record_2026_1206_1403/batch_validation.json`
- <a name="evidence-8"></a>Westbound frame evidence — `raw_data/batches/town10hd_corrected_20261206/west_avenue/record_2026_1206_1223/reappearance_frames.csv`
- <a name="evidence-9"></a>Eastbound frame evidence — `raw_data/batches/town10hd_corrected_20261206/east_avenue/record_2026_1206_1308/reappearance_frames.csv`
- <a name="evidence-10"></a>Southbound frame evidence — `raw_data/batches/town10hd_corrected_20261206/south_corridor/record_2026_1206_1403/reappearance_frames.csv`
- <a name="evidence-11"></a>Westbound tracks — `raw_data/batches/town10hd_corrected_20261206/west_avenue/record_2026_1206_1223/world_id_continuity.json`
- <a name="evidence-12"></a>Eastbound tracks — `raw_data/batches/town10hd_corrected_20261206/east_avenue/record_2026_1206_1308/world_id_continuity.json`
- <a name="evidence-13"></a>Southbound tracks — `raw_data/batches/town10hd_corrected_20261206/south_corridor/record_2026_1206_1403/world_id_continuity.json`
- <a name="evidence-14"></a>Watch the demonstration — `raw_data/batches/town10hd_corrected_20261206/highlights.mp4`
- <a name="evidence-15"></a>Edit and source frame mapping — `raw_data/batches/town10hd_corrected_20261206/edit.json`
- <a name="evidence-16"></a>Video verification — `raw_data/batches/town10hd_corrected_20261206/video_validation.json`
