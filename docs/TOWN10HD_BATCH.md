# Multi-minute Town10HD batch baseline

[Chinese version](TOWN10HD_BATCH_CN.md)

## Acceptance criteria set before capture

- Capture three segments of 120 simulated seconds each in a single batch. Keep the moving occlusion scenario's 20 Hz rate, six 640 × 480 fisheyes at 64 samples per pixel, six co-located instance references, forward HSS and two pedestrians driven by CARLA controllers. Each segment requires 2,400 consecutive ticks at a fixed 0.05 s step. Wait for GPU readback and all writes to finish on every tick.
- Use separate random seeds and the three ego routes in the manifest. The routes share the crossing area to allow occlusion comparisons. Verify from the recorded trajectory that the ego vehicle comes within 10 m of its route's checkpoint after the routes diverge and travels at least 50 m. At least one named background vehicle must travel 5 m.
- For each segment, verify 2,400 master frames, 14,400 raw fisheye images, 14,400 instance images and 2,400 HSS frames. Decode every image and PLY file. Check source frame IDs, extrinsics, pedestrians, vehicle status and the world object index. No stream may have missing, duplicate, out-of-order or unreadable data. The maximum absolute timestamp offset from the master index is 1 µs.
- Both pedestrians must reach the opposite side in each segment. Their identities must persist throughout and their world tracks must agree with each tick's snapshot. Adjacent positions may differ by at most the configured speed times the time step plus 0.15 m. Each segment must contain at least one event in which the same camera sees the same instance become fully occluded and then reappear. Each of the three phases must last at least 3 consecutive frames. Confirm occlusion with vehicle geometry and instance pixels. Before and after occlusion, require at least 3 HSS returns inside the box in a frame where the fisheye sees the target. Run the full acceptance procedure from the original scene.
- Base the batch report on completed segments. For each, report the seed, configuration digest, actual route, sensor counts, clock offset, pedestrians and occlusion events. Include at least one complete event from each accepted segment in the demonstration video. Retain visible context on both sides, source frame IDs, seed and route ID. Decode the output video frame by frame and make each edit traceable to its source frames.

## Capture and rerun

To check first-frame vehicle and pedestrian identities on the same three routes and seeds, follow the [batch acceptance procedure](TOWN10HD_CORRECTED_BATCH.md) with physical rays at all six camera positions and corrected rendering.

Run these commands from the repository root to create a separate batch in a new directory. Each segment uses a dedicated offscreen server. The batch plan freezes the occlusion correction settings and their SHA-256. To reuse a running server, omit `--launch-server` and follow the [local setup instructions](../AGENTS.md).

```sh
.venv/bin/python tools/town10hd_batch.py raw_data/batches/town10hd_corrected --port 2000 --launch-server
```

The [batch YAML](../config/batches/town10hd.yaml) fixes the seeds at 17, 73 and 131. Each seed applies to Traffic Manager, pedestrian navigation and background blueprint selection. The ego vehicle uses the project's CARLA BasicAgent and GlobalRoutePlanner to drive toward the checkpoint beyond the crossing and then the route endpoint at a target speed of 8 km/h. The configured destinations use native CARLA coordinates. The checkpoints and output tracks use a right-handed coordinate system. Vehicles obey traffic signals and respond to traffic ahead. [CARLA Traffic Manager Python API](https://carla-ue5.readthedocs.io/en/latest/python_api/#carlatrafficmanager)

On a rerun in the same directory, the recorder verifies configuration hashes and reuses completed recordings that passed or await verification. It retains interrupted and rejected runs and allocates a new directory for each retry. A batch lock prevents concurrent writers. One synchronous client always advances the recording clock. Offline verification of one segment may overlap capture of the next. Use `--stage capture`, `--stage audit` and `--stage reel` to repeat stages separately. Each route directory contains its own segment logs.

After a successful batch, `batch_plan.json` stores the parameters and per-segment configuration hashes. `batch_acceptance.json` records frames near each route checkpoint, complete frame counts and occlusion events. Each recording directory also contains a full `occlusion_acceptance.json`. The `highlights.mp4` reel includes an occlusion clip and checkpoint footage for each route. `edit.json` lists source and output frames, seed, route and actual decoded frame count for each clip.

## First production batch

On 2026-12-05, a clean checkout of `f8a0930` recorded three segments using CARLA 1.0 on both client and server. Each covered 120 seconds and 2,400 consecutive world frames. Before production capture, the eastbound and southbound routes each passed a lightweight 1,800-frame check. The ego vehicle traveled 169.08 m and 140.53 m respectively and came within 0.18 m of each checkpoint. Both pedestrians reached the opposite side in both runs. See the [preliminary results](#evidence-1) in the batch directory.

| Route | Seed | World frames, inclusive | Ego distance | Closest approach to checkpoint | Reappearances |
|---|---:|---|---:|---:|---:|
| Westbound | 17 | 109674–112073 | 216.26 m | 0.36 m | 4 |
| Eastbound | 73 | 120297–122696 | 235.22 m | 0.18 m | 4 |
| Southbound | 131 | 131170–133569 | 196.32 m | 0.18 m | 4 |

Each of the six fisheye cameras produced 7,200 images. HSS supplied 7,200 frames, and each of the six co-located instance cameras produced 7,200 reference images. All 93,600 sensor observations decoded. Across all 39 route and sensor combinations, there were no missing, duplicate, out-of-order or extra frames. The maximum clock offset was 0 s. In each segment both pedestrians met the per-frame displacement limit. They traveled 16.57 m and 18.61 m and stopped 0.45 m and 0.46 m from their goals respectively. All three routes captured the same crossings before diverging. All 12 camera-level events involved `crossing_01` in the corresponding segment. This count includes different views of the same interval. [Batch results and sensor counts](#evidence-2)

| Reel start | Route and camera | Occlusion duration | Synchronized evidence |
|---|---|---|---|
| 0.00 s | Westbound, front fisheye | 62 frames, 3.10 s | HSS had no returns inside the box for 50 frames. The target reappeared in the image at frame 109765. HSS recovered to 8 returns inside the box at frame 109767. |
| 9.60 s | Eastbound, front-left fisheye | 59 frames, 2.95 s | There were no returns inside the box for 53 frames. At reappearance in frame 120398, the instance reference detected 82 pixels and HSS recorded 35 returns inside the box. |
| 19.00 s | Southbound, front fisheye | 5 frames, 0.25 s | The target had zero instance pixels in frames 131188–131192. HSS still recorded 14–24 returns inside the box and 17 at reappearance in frame 131193. |

Each segment ends with all six surround views and IPM at the route checkpoint. Full decoding verified the 23.35-second H.264 video with 467 frames at 1440 × 810 and 20 fps. The dedicated server returned to asynchronous mode after the recorder exited, with vehicles, pedestrians, controllers and sensors removed. [Demonstration video](#evidence-3) · [Frame list by clip](#evidence-4)

<a name="labels-and-missing-frames"></a>

## Label reading and missing-frame regression

Run the following offline checks from the repository root. The first lists production recordings. The second checks observation paths, pose timestamps and the world index for each stream and frame. The third also decodes world snapshots to verify pedestrian identity, occlusion and isolation of missing frames.

```sh
batch=raw_data/batches/town10hd_baseline
.venv/bin/python tools/preview_recording.py "$batch" --list
.venv/bin/python data_label.py "$batch" --with-world
.venv/bin/python tests/validate_label_batch.py "$batch"
```

Each recording contains 2,400 unique world frames and 31,200 observations from six fisheyes, six instance references and HSS. The label reader joins the master index, sensor indices, poses and world snapshots by absolute frame ID with a clock tolerance of 1 µs. When a frame is corrupt, the checker reports the stream name and frame ID, continues checking later frames and exits with a nonzero status. KITTI and YOLO exporters require all selected inputs before generating labels for a segment.

| Route / seed | Temporarily missing front instance frame | Correctly matched frames after the gap | Reappearing pedestrian's world actor ID | Image instance code | Verified camera-level events |
|---|---:|---:|---:|---:|---:|
| Westbound / 17 | 110874 | 1199 / 1199 | 188 | 2161 | 4 |
| Eastbound / 73 | 121497 | 1199 / 1199 | 259 | 45322 | 4 |
| Southbound / 131 | 132370 | 1199 / 1199 | 330 | 37580 | 4 |

The missing-frame test linked the recorded front fisheye, instance reference and HSS inputs into a temporary directory and omitted a single instance PNG in the middle of each run. The remaining 2,399 frames in each segment matched the original source files and simulation times. In all three segments, both pedestrians matched their tracks in every world snapshot. All 12 camera-level events in the table involved `crossing_01` in their respective segments. Vehicle boxes and occluding pixels confirmed occlusion. After reappearance, the same instance mask was projected into the corresponding fisheye and checked against the pedestrian's world box to verify identity.

In OpenCV channel order, the instance code is `G + 256 × B` and the semantic label is R. A separate check of the westbound front-left camera at frame 109700 found 39 visible pixels for pedestrian instance 2161. The viewer retains single-pixel targets by default. Use `--min-pixels` to set the display threshold.

```sh
.venv/bin/python tools/viz_instance_segmentation.py "$batch/west_avenue/record_2026_1205_0140/ego_vehicle/instance_front_left/0000109700.png" --no-plot
```

Both exporters accept the batch directory through `--record`. KITTI requires a pinhole RGB camera and LiDAR with intensity. YOLO TXT requires RGB and semantic palette images with the same camera model, intrinsics and mount pose. Its current classes are traffic signs and traffic lights. This batch pairs pinhole instance references with Kannala–Brandt fisheye RGB, suitable for the raw label checks above and calibrated reprojection. If you request direct KITTI export from a fisheye, the tool reports the actual projection model.

## Local evidence

Paths are relative to the repository root on the capture machine. Git excludes recordings and generated reports.

- <a name="evidence-1"></a>preliminary results — `raw_data/batches/town10hd_baseline/preflight/results.json`
- <a name="evidence-2"></a>Batch results and sensor counts — `raw_data/batches/town10hd_baseline/batch_acceptance.json`
- <a name="evidence-3"></a>Demonstration video — `raw_data/batches/town10hd_baseline/highlights.mp4`
- <a name="evidence-4"></a>Frame list by clip — `raw_data/batches/town10hd_baseline/edit.json`
