# Town10HD batch baseline

[Chinese version](TOWN10HD_BATCH_CN.md)

## Run or resume

Create a fresh batch from the repository root. Each segment gets a dedicated corrected server. Omit `--launch-server` for an [existing server](../AGENTS.md). For vehicle and pedestrian identity on the first visible frame use the [six-view ray test](TOWN10HD_CORRECTED_BATCH.md).

```sh
.venv/bin/python tools/town10hd_batch.py raw_data/batches/town10hd_corrected --port 2000 --launch-server
```

[Seeds](../config/batches/town10hd.yaml) control [Traffic Manager](https://carla-ue5.readthedocs.io/en/latest/python_api/#carlatrafficmanager), walker navigation and vehicle models. BasicAgent and GlobalRoutePlanner target 8 km/h through a shared crossing to individual checkpoints and destinations, respecting traffic. Destinations use CARLA coordinates. Checkpoints and tracks are right-handed.

Resume in place. A lock prevents competing writers. Verify settings and rendering SHA-256 against `batch_plan.json`. Reuse complete runs unless rejected. Keep failed attempts and retry in new directories. Check route logs. One client ticks while offline checks may overlap the next run. Repeat with `--stage capture`, `--stage audit` or `--stage reel`.

## Acceptance per route

- Record 120 s at 20 Hz. Wait for GPU readback and writes on all 2400 consecutive 0.05 s ticks. Decode 14,400 fisheyes (six views, 640 × 480, 64 samples/pixel), 14,400 paired instance images and 2400 forward HSS clouds. Match unique ordered frames, extrinsics, vehicle status and world tracks within 1 µs.
- Ego must travel ≥50 m and pass within 10 m of the checkpoint. One named background vehicle must travel ≥5 m. Both controlled walkers must reach the far side with stable IDs, matching snapshots and step displacement ≤speed × Δt + 0.15 m.
- Require a same-view, same-code event with visibility, full occlusion and reappearance each lasting ≥3 frames. Check vehicle boxes and pixels, reproject masks into fisheye boxes and require ≥3 HSS hits during visibility on both sides.
- Use `batch_acceptance.json` for counts, checkpoint frames and events, `occlusion_acceptance.json` for details. Each accepted route contributes a full event with context and a checkpoint IPM. Check `highlights.mp4` against `edit.json` for seed, route and source/output frames.

## CARLA 1.0 results

2026-12-05 · clean `f8a0930`. [Preflight](#evidence-1) east/south, 1800 frames each, covered 169.08/140.53 m within 0.18 m of each checkpoint. Both walkers crossed.

| Route | Seed | Frames | Ego / closest (m) | Events |
| --- | ---: | --- | --- | ---: |
| West | 17 | 109674–112073 | 216.26/0.36 | 4 |
| East | 73 | 120297–122696 | 235.22/0.18 | 4 |
| South | 131 | 131170–133569 | 196.32/0.18 | 4 |

[All 93,600 observations](#evidence-2) decoded across 39 route/stream pairs with 0 s offset and no gaps, duplicates, disorder or extras. Walkers traveled 16.57/18.61 m with 0.45/0.46 m final errors within speed limits. All 12 events tracked `crossing_01`, counting different views separately.

| [Reel](#evidence-3) | Camera | Hidden frames | [Source frames](#evidence-4) and HSS |
| --- | --- | ---: | --- |
| 0.00 s | West front | 62 | 50 empty. Image returned at 109765, eight hits at 109767. |
| 9.60 s | East front left | 59 | 53 empty. Frame 120398 had 82 pixels and 35 hits. |
| 19.00 s | South front | 5 | 131188–131192 had zero pixels but 14–24 hits. Frame 131193 had 17. |

Decoded 467 H.264 frames, 1440 × 810 at 20 fps, 23.35 s. Servers returned to async mode with spawned actors removed.

<a name="labels-and-missing-frames"></a>

## Read labels and test missing frames

List runs, join indexes and poses by absolute frame within 1 µs, then decode world snapshots and test frame isolation.

```sh
batch=raw_data/batches/town10hd_baseline
.venv/bin/python tools/preview_recording.py "$batch" --list
.venv/bin/python data_label.py "$batch" --with-world
.venv/bin/python tests/validate_label_batch.py "$batch"
```

On corruption the checker identifies stream and frame, continues and exits nonzero. In temporary links to front images and HSS, omit one instance PNG per route. All 2399 remaining frames matched source and time, including all 1199 after each gap.

| Route | Omitted | Actor/code |
| --- | ---: | --- |
| West | 110874 | 188/2161 |
| East | 121497 | 259/45322 |
| South | 132370 | 330/37580 |

OpenCV instance `G + 256 × B`, class R. West front-left 109700 showed 39 pixels for 2161. Single pixels display by default. Adjust `--min-pixels`.

```sh
.venv/bin/python tools/viz_instance_segmentation.py "$batch/west_avenue/record_2026_1205_0140/ego_vehicle/instance_front_left/0000109700.png" --no-plot
```

Both exporters take `--record` and require complete inputs. KITTI needs pinhole RGB and intensity LiDAR. YOLO signs and lights need RGB and semantic palette with identical model, intrinsics and mount. Reproject this batch's pinhole instances into Kannala–Brandt RGB. Direct KITTI export reports the unsupported model.

## Local evidence

Local files under `raw_data/batches/town10hd_baseline/`, excluded from Git.

- <a name="evidence-1"></a>Preflight — `preflight/results.json`
- <a name="evidence-2"></a>Batch — `batch_acceptance.json`
- <a name="evidence-3"></a>Reel — `highlights.mp4`
- <a name="evidence-4"></a>Edits — `edit.json`
