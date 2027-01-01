# Town10HD batch with corrected rendering

[Chinese version](TOWN10HD_CORRECTED_BATCH_CN.md)

## Record or resume

After [setup](USER_GUIDE.md#installation), use a ray-tracing GPU and free ports 3140–3143. Run from the repository root to record three two-minute routes with visibility probes.

```sh
uv run tools/town10hd_batch.py raw_data/batches/town10hd_probes --port 3140 --reappearance
```

Repeat to reuse complete, configuration-matched segments. Choose a new folder for a fresh batch. Check `batch_acceptance.json` and open `highlights.mp4` in the batch folder.

`--reappearance` runs one dedicated CARLA 1.0 server per strict Town10HD_Opt route. Fix Epic, 64 samples/pixel, blocking readback and three occlusion corrections in separate user directories. Retain manifests, hashes, `capture.yaml`, `Engine.ini`, `visibility_rays.jsonl`, `reappearance_frames.csv`, `reappearance.json` and `occlusion_acceptance.json`.

## Acceptance

- Per route decode 2400 consecutive ticks at 20 Hz (120 s, timestamp span 119.95 s). Match six fisheye/instance pairs and HSS exactly once per master frame, ordered within 1 µs. Check poses, RGB reprojection, world tracks and status. Ego ≥50 m, checkpoint distance ≤10 m, one background vehicle ≥5 m. Four controlled walkers cross with continuous IDs.
- Probe delivery_van, traffic_sedan, traffic_suv, parked_target and the four walkers in all six views within 65 m. Bind independently per run. Discard ambiguous code votes per camera, pool ≤1 vote per tick and require three distinct frames for a unique binding. Require a prior same-view hit.
- For ≥3 consecutive frames all valid rays must hit other vehicles first and the code must disappear entirely. On the first frame with ≥2 confirming rays require the original code at ≥1 hit pixel in the projected box, without delay. Count all complete events, requiring ≥1 event each for cars and walkers per segment. Separate new entries, partial occlusions and uncertainty.

## Provenance and controls

- [Seed 17 copies](#evidence-1) caught Tesla/van swap 1931↔1708 at 8281 despite 37,371 original-code pixels inside the box. No hit pixel retained the code. Walker swap 2276↔2262 failed at 8251. A 50 ms HSS shift failed despite 2400 entries. Original SHA-256 unchanged.
- [Original YAML comparison](#evidence-2) confirmed identical spawns, waypoints, speeds, 13 streams, timestep and recording settings. [Westbound interruption](#evidence-3) after 787 visibility groups and a failed restart were excluded. West was recorded again from scratch.

## 2026-12-06 results

[All routes](#evidence-4) passed. Four walkers finished per run. Counts are per camera.

| Seed / route | Frames | Ego / nearest (m) | Vehicle/walker events | Misses or swaps |
| --- | --- | --- | --- | ---: |
| [17 west](#evidence-5) | 8058–10457 | 216.26/0.36 | 1/2 | 0 |
| [73 east](#evidence-6) | 9166–11565 | 235.22/0.18 | 1/2 | 0 |
| [131 south](#evidence-7) | 8888–11287 | 196.32/0.18 | 1/2 | 0 |

### First visible frame

All eight targets bound across 345,600 records. Two anonymous cars contributed world tracks only. Nine events on the shared approach involved return_02 and the parked Tesla. Another 19 were partial. All nine recovered the code at ray hits. Front-view walker frames had valid clouds despite zero in-box returns.

| Seed | Target / camera | Code | Hidden frames | First outline | First geometric frame | Pixels | HSS |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | Walker front | 2276 | 52 | 8249 | 8251 | 243 | 0 |
| 17 | Walker front left | 2276 | 92 | 8275 | 8275 | 176 | 93 |
| 17 | Tesla front left | 1931 | 62 | 8276 | 8281 | 4533 | 398 |
| 73 | Walker front | 2246 | 52 | 9357 | 9359 | 243 | 0 |
| 73 | Walker front left | 2246 | 92 | 9383 | 9383 | 176 | 78 |
| 73 | Tesla front left | 1931 | 62 | 9384 | 9389 | 4533 | 412 |
| 131 | Walker front | 2258 | 52 | 9079 | 9081 | 243 | 0 |
| 131 | Walker front left | 2258 | 92 | 9105 | 9105 | 176 | 90 |
| 131 | Tesla front left | 1931 | 62 | 9106 | 9111 | 4533 | 446 |

Frame logs for [west](#evidence-8), [east](#evidence-9) and [south](#evidence-10) show Tesla outlines five frames early, front walkers two early, front-left walkers simultaneous.

### Sensors and tracks

All 43,200 RGB, 43,200 instance and 7200 HSS frames decoded in order, 0 s skew. Reprojected boundary median 0.955 px, mean within 3 px 93.21%–97.04%.

All 154 world IDs per run covered 2400 frames. Five named vehicles matched world positions within 0 m. Maximum steps were [west](#evidence-11) 0.2921, [east](#evidence-12) 0.2925 and [south](#evidence-13) 0.2964 m.

### Video

[Highlights](#evidence-14) show each route's walker, car and checkpoint IPM. Circles mark ray centers, mint marks the original code and HSS counts refer to geometric return. [Edits](#evidence-15) map output to source. [Verified](#evidence-16) nine intervals and keyframes, hashes and identities. Decoded 1009 H.264 frames at 1440 × 810, 20 fps, 50.45 s.

## Local evidence

Local files under `raw_data/batches/town10hd_corrected_20261206/`, excluded from Git.

- <a name="evidence-1"></a>Controls — `west_avenue/record_2026_1206_1223/negative_controls.json`
- <a name="evidence-2"></a>Routes — `route_comparison.json`
- <a name="evidence-3"></a>Interrupted — `preflight/interrupted_west/interruption.json`
- <a name="evidence-4"></a>Batch — `batch_acceptance.json`
- <a name="evidence-5"></a>West — `west_avenue/record_2026_1206_1223/batch_validation.json`
- <a name="evidence-6"></a>East — `east_avenue/record_2026_1206_1308/batch_validation.json`
- <a name="evidence-7"></a>South — `south_corridor/record_2026_1206_1403/batch_validation.json`
- <a name="evidence-8"></a>West frames — `west_avenue/record_2026_1206_1223/reappearance_frames.csv`
- <a name="evidence-9"></a>East frames — `east_avenue/record_2026_1206_1308/reappearance_frames.csv`
- <a name="evidence-10"></a>South frames — `south_corridor/record_2026_1206_1403/reappearance_frames.csv`
- <a name="evidence-11"></a>West tracks — `west_avenue/record_2026_1206_1223/world_id_continuity.json`
- <a name="evidence-12"></a>East tracks — `east_avenue/record_2026_1206_1308/world_id_continuity.json`
- <a name="evidence-13"></a>South tracks — `south_corridor/record_2026_1206_1403/world_id_continuity.json`
- <a name="evidence-14"></a>Video — `highlights.mp4`
- <a name="evidence-15"></a>Edits — `edit.json`
- <a name="evidence-16"></a>Check — `video_validation.json`
