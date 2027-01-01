# Occlusion and instance identity checks

[Chinese version](OCCLUSION_QA_CN.md)

## Choose a test

Keep actors, paths, lights, sensors and settings in [scene YAML](../config/examples/town10hd_flow.yaml). Routine capture, traffic flow and S2 retain GPU corrections without probe setup, ray casts, files or manifest fields. Instance cameras remain optional for routine data.

| Goal | Evidence |
| --- | --- |
| Routine integrity check | Files, clocks, decoding, mounts and tracks, including declared QA artifacts. No occlusion required. |
| Natural occlusion (`--tracks-only`) | Reconnect pedestrian tracks across vehicle occlusion using world boxes, masks and HSS. `first_frame_identity` stays `null`. |
| First visible frame (probe run) | Check tracks and [physical visibility](TOWN10HD_CORRECTED_BATCH.md). Missing rays or qualifying events fail. Only the original world state can supply rays. |

Both occlusion audits target Town10HD with moving ego, six fisheye/instance pairs, HSS, multiple crossing pedestrians and ≥400 consecutive frames at 20 Hz. Traffic may yield no complete events.

### Routine run

Run both captures sequentially from the repository root in one shell on free ports. The optional last command saves per-camera visibility and intervals in `occlusion_acceptance.json`.

```sh
set -e
py=.venv/bin/python
cfg=config/examples/town10hd_flow.yaml
mkdir -p raw_data
out=$(mktemp -d "$PWD/raw_data/occlusion-qa-XXXXXXXX")
"$py" tools/config_validate.py "$cfg"
"$py" data_recorder.py --config "$cfg" --output-root "$out/normal" --port 3690 --launch-server
"$py" tools/verify_recording.py "$out"/normal/record_* --config "$cfg"
"$py" tools/occlusion_qa.py audit "$out"/normal/record_* --tracks-only
```

### Probe run

```sh
"$py" tools/occlusion_qa.py record --config "$cfg" --output-root "$out/qa" --port 3690
"$py" tools/verify_recording.py "$out"/qa/record_* --config "$cfg"
"$py" tools/occlusion_qa.py audit "$out"/qa/record_* --expected-frames 480
```

`record` manages a dedicated corrected server. All `ego_vehicle` instance cameras target other named vehicles and crossing pedestrians by default. Repeat `--visibility-probes CAMERA TARGET ...` to select subsets.

[QualityRecorder](../tools/quality/capture.py) runs `on_sample` after sensor writes and before index commit. It changes no ticks, scripts, actors or settings. `visibility_rays.jsonl` stores camera, world ID, blueprint, target and hits per frame. Out-of-view or beyond 65 m gives an empty list.

[Tracks](../tools/quality/trajectory.py) and [reappearance](../tools/quality/reappearance.py) bind actor IDs to codes per run. `reappearance_frames.csv` and `reappearance.json` separate physical occlusion, first silhouette, geometric return, original-code pixels and HSS hits by camera. Silhouettes can precede ray hits. HSS can miss the object.

After acceptance, test same-class swaps and 50 ms HSS shifts on copies. Check original hashes and `negative_controls.json`.

```sh
"$py" tests/check_reappearance_faults.py "$out"/qa/record_*
```

## Town10HD regression

In `raw_data/audits/occlusion_quality_20261218/` both CARLA 1.0 runs used identical westbound Town10HD_Opt YAML hashes, Epic settings, ClearNoon, seed 42, seven vehicles, four controlled walkers, original lights and mounts.

- At 20 Hz over 24 s each stream must yield 480 ordered, unique, matching samples. All 2880 fisheyes, 2880 instances and 480 HSS frames decoded per run. Maximum skew across sensors, actors, lights and world was 0 s (limit 1 µs).
- Ego traveled 52.17 m (minimum 10 m). Moving background vehicles traveled 89.26 and 124.83 m (one must reach 5 m). All four walkers crossed continuously.

### Natural events

`record_2026_1220_1638`, frames 6911–7390. Integrity passed without probe metadata or rays. Strict audit refused. Joint frames require image, track and in-box HSS returns. Timing can differ by view. Count these events separately from geometric results.

| Walker | View | Hidden | Frames | Joint before → after |
| --- | --- | --- | ---: | --- |
| `return_02` | Front left | 7036–7127 | 92 | 7034 → 7128 |
| `return_02` | Front | 7050–7101 | 52 | 7042 → 7127 |
| `crossing_01` | Front left | 6948–6994 | 47 | 6944 → 6998 |

### Geometric events

`record_2026_1220_1650`, frames 7480–7959. Six cameras tracked eight bound targets in 23,040 samples including empty lists. Require both vehicle and walker events. After ≥3 fully hidden frames, every event recovered its pre-locked code at hit pixels on the first geometrically visible frame in the same view. No misses or swaps.

| Target/view | ID/code | Hidden frames | Outline | Geometry | Same code/hit pixels | HSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `return_02` front | 75/2241 | 52 | 7671 | 7673 | 243/5 | 0 |
| `return_02` front left | 75/2241 | 92 | 7697 | 7697 | 176/8 | 78 |
| `parked_target` front left | 53/1931 | 62 | 7698 | 7703 | 4533/2 | 412 |

Frame 7673 had 80,935 valid HSS points outside the box. Rays and pixels established identity. Checks caught 1931 ↔ 1708 at 7703, 2241 ↔ 2227 at 7673 and a 50 ms HSS shift at 7703. All three originals retained their hashes.

### Repeatability

By relative frame, five named cars and four walkers differed by 0 m. All 7200 states matched across 15 OpenDRIVE lights, with 15 transitions per run. The routine run also matched the [earlier baseline](TRAFFIC_FLOW.md).

All 480 HSS pairs matched bytewise. Of 2880 instance pairs, 1.89% of pixels differed in class or code, 89.84% involving vegetation. Among 11,520 walker mask pairs, only front `crossing_01` frames 7143/7712 and 7149/7718 differed by one road-edge pixel each. Code 2195 persisted. Neither was a first return. Timing and identity held despite pixel variation. See `report.json` and `masks.json`.

## Migrate requests

Remove `occlusion` before submitting YAML or replaying jobs. Validation rejects it before launch. Probe options moved from `RecorderOptions` and `data_recorder.py` to `tools/occlusion_qa.py record`. Retain `--visibility-probes` there. `tools/town10hd_batch.py --reappearance` uses this path.

Preserve original CARLA 1.0 archives and published S2 hashes. Keep unfinished legacy plans intact. Queue only undelivered requests with the field removed. Capture probes separately.
