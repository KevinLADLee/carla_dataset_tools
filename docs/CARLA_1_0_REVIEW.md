# CARLA 1.0 capture and decoding review

[Chinese version](CARLA_1_0_REVIEW_CN.md)

2026-12-14 · Linux server and CPython 3.12 wheel at 1.0, RTX 4090, Epic offscreen. Four `_Opt` maps, 13 profiles, 88 sensor setups. Four runs decoded 97 observations from all 15 writers then available. [13 remaining blueprints](SENSOR_ACCEPTANCE.md)

## Live results

| Fix | Evidence |
| --- | --- |
| Keep model pose. Localize static box centers and rotations. Dynamic boxes are local. | All 143 Town10HD_Opt vehicle offsets exceeded 1 cm (max 2.463 m). Reconstructed corner errors now ≤0.00787 mm against a 1 mm limit. |
| Align first callback frames during warm-up. Fail if a stream queues over 8 packets. | Town02_Opt, 97 × 50 ms ticks. RGB/LiDAR/GNSS/roadside RGB at 100/150/200/50 ms. Six extra warm-up ticks, stride 12, 9 groups, 36 observations, zero clock skew. |
| Compose full roadside and mount matrices. | Over 9 frames, position error ≤0.0142 mm and rotation element error <1e-7. |
| Fix handoff, overrides, loops, controller timing, lane changes and speed units. | File route 14.51 m. With `mode: disabled`, Traffic Manager drove 4.02 m before braking. Town02/04 graphs matched all 88/657 edges. |
| [DVS](SENSOR_CAMERAS.md) shares RGB optical axes and intrinsics. | Town03_Opt, 597,466 events in three frames, identical poses and times. All 42 legacy callbacks replayed byte for byte. |
| Warm up after moves, check pose and time, blend RGB only and take BEV depth and semantics from one tile. | Four Town02_Opt tiles, 173,056 pixels. Non-source and zero depths fell from 13,934 and 4,956 to zero. |
| Derive KITTI yaw and observation angle from the optical long axis. | Three Town10HD_Opt frames, 27 upright boxes, corner errors <1e-12 m. Omitting pitch and roll costs up to 0.138 m. Three empty Town01_Opt frames yielded zero-byte labels. |

Both P0 exits left the server ticking. Three default frames covered 6 actors, 7 streams and 21 decodes. Six road-reference frames passed. [Three Town10HD archives](TOWN10HD_CORRECTED_BATCH.md) had 7,200 ordered frames and 93,600 aligned poses with no gaps or duplicates. Index and pose review only. Hour-long stress and recovery were pending.

## Read and repeat

New labels are right-handed. Routes and roadside metadata use native axes. For legacy files, check `pose_axes` before projecting DVS, recover static offsets from the map and restitch BEV from original tiles.

`dataset_info.json` records digests for the original `capture.yaml` and embedded-route `capture.resolved.yaml`. `ConfigManager.load_recording` verifies the selected copy without the external route.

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
uv run tests/smoke_recording.py
uv run tests/smoke_sensor_profiles.py
uv run tests/smoke_multirate.py
uv run tests/smoke_sensor_reference.py
```

To check file formats, stop the previous server and reserve ports 3700–3703. This example records a [rainy night in Town12](../config/examples/capture.yaml) on its own server, validates the recording and prints a ready-to-run offline command. Its `--data-dir` also accepts a trusted batch directory.

```sh
bash docs/examples/sensors.sh sample
```
