# S1 · One hour on one CARLA server

[Chinese version](S1_CAPTURE_CN.md)

## Repeat the test

Use Linux, CARLA 1.0 and its matching wheel. This [profile](../config/examples/long_capture.yaml) runs Town01_Opt offscreen at Epic quality with seed 17. Traffic Manager drives one ego vehicle with front RGB (320 × 240) and rotating LiDAR (16 channels, 100,000 points/s, 20 Hz). From the repository root, reserve ports 3470–3473 for a dedicated server and use a new directory.

```sh
mkdir -p raw_data
audit=$(mktemp -d "$PWD/raw_data/s1-XXXXXXXX")
.venv/bin/python tools/capture_metrics.py --output "$audit/metrics.json" --data-dir "$audit/takes" \
  -- .venv/bin/python -u data_recorder.py --port 3470 --launch-server \
  --config config/examples/long_capture.yaml --output-root "$audit/takes" >"$audit/recording.log" 2>&1
.venv/bin/python tests/validate_long_capture.py "$audit"/takes/record_*
```

## Acceptance and results · 2026-12-15

| Check | Requirement | RTX 4090 result |
| --- | --- | --- |
| [Clock](#evidence-2) | Save every synchronous 0.05 s tick (±10 µs), span 3,599.95 s, align tables to 1 µs. | Frames 8695–80694 spanned 3,599.950054 s. Max step error ≤7.46 × 10⁻¹⁰ s. |
| [Decode](#evidence-5) | 72,000 ordered, unique, gapless groups. Check RGB, PLY, counts, positions, vehicle status, world IDs and extra rows. | 144,000 observations, 155,824,235 points. No frame or timing errors. |
| Poses | Vehicle to world and sensor to mount errors <1 mm. Rotation matrix error <0.0001 per element. | Ego 193 matched throughout 16.22 km. Max mount error 0.043 mm. |
| Turn | Groups 601–1,200 by default. Set zero-based `--turn-offset`. Require heading span >30° and peak absolute steering >0.1. | Frames 9295–9894, all 600 present, 92.09° and 0.80. |
| Buffers | At most one segment and 8 callbacks per stream. | 360 continuous segments, peak 200 groups and 1 callback per stream. |

### Capacity limits

[Metrics](#evidence-3) include server startup and shutdown. Per simulated hour the run took 1,575.44 s (45.70 groups/s) and allocated 11.49 GiB including logs and indexes. Save P95 including waits and commits was 25.765 ms. Client RSS peaked at 297.81 MiB. Whole-GPU memory sampled every 5 s peaked at 10,982 MiB including other processes.

- [Throughput](#evidence-4) per 12,000 groups fell from 64.82 and 65.99 to 43.24, 39.59, 39.19 and 39.46 groups/s. Plan from the later windows. Benchmark six fisheyes and HSS separately.
- [Synthetic index test](#evidence-6) added 520 KiB peak RSS with segments versus 108,068 KiB buffering the full run. Live RSS still grew about 0.19 KiB/frame after frame 10,000. Native client, callbacks and writers need separate profiling.

## Recover committed data

Every `recording.index_segment_frames` complete groups (default 200), the recorder appends and syncs three CSV levels. It atomically replaces `dataset_info.json` with the segment number, last frame and each index's committed byte count and cumulative SHA-256. Hashes cover indexes only. Decode payloads separately.

1. Inspect read-only first. Mark only a stopped recorder's `running` manifest. Recovery rejects locked or complete recordings and corrupt indexes and marks the take `partial` (`failed` if empty).

```sh
.venv/bin/python tools/recover_recording.py "$audit"/takes/record_*
# Run only after the recorder exits and only if the manifest still says running.
.venv/bin/python tools/recover_recording.py "$audit"/takes/record_* --mark-interrupted
```

2. Open the verified prefix with [RecordingReader](RECORDING_READER.md) and `allow_partial=True`. Labels and playback also ignore the untouched tail. Recapture in a new directory. Recovery cannot resume world state. Host power loss remains untested.

## Fault tests

Free port 8000 and the server ports. Each case signals only its own subprocesses.

```sh
.venv/bin/python -m unittest tests.test_index_checkpoint tests.test_recording_reader tests.test_capture_barrier
.venv/bin/python tests/smoke_capture_recovery.py "$audit/faults" --port 3470
```

- [Preflight](#evidence-1) committed 601 groups (8480–9080) as 200 + 200 + 200 + 1. Removing RGB or LiDAR at 8680 identified the frame and sensor. Both neighbors remained readable. A 50 ms pose shift, swapped images and truncated master index all failed.
- [Disconnect](#evidence-7) originally waited 120 s then retried destruction per actor. Stopped at 300 s, 20 groups recovered. After the hour test, cleanup changed to publish local results and failures first, skip unreachable actors and close local resources. [Retest](#evidence-8) exited partial in 122.13 s with 26 groups and 52 observations. [Normal exit](#evidence-11) passed 601 groups and 1,202 observations across four segments.
- With 20-group commits, [SIGTERM](#evidence-9) flushed 6 more groups. The take remained partial with 26 readable groups. [SIGKILL](#evidence-10) left 20 recoverable groups and 5 unpublished images. Both prefixes decoded, and the next frame was unreadable.
- [Injected ENOSPC and manifest failure](../tests/test_index_checkpoint.py) preserved the previous commit despite extra rows or invalid UTF-8 tails. Cleanup never appended twice.
- [Live regression](#evidence-12) passed six road frames, 13 profiles, 15 writers, mixed sampling and two three-frame runs. Old and new archives each matched full decoding across four takes, 15 types and 97 observations. [221 unit tests passed](#evidence-13).

## Local evidence

Relative to `raw_data/audits/s1_20261215/` on the capture host. Git excludes these files.

- <a name="evidence-1"></a>Controls — `negative_controls.json`
- <a name="evidence-2"></a>Manifest — `hour/record_2026_1215_0256/dataset_info.json`
- <a name="evidence-3"></a>Metrics — `hour.json`
- <a name="evidence-4"></a>Trend — `hour_resources.json`
- <a name="evidence-5"></a>Decode — `hour_validation.json`
- <a name="evidence-6"></a>Index RSS — `index_memory/results.json`
- <a name="evidence-7"></a>Disconnect — `faults/disconnect/recovered.json`
- <a name="evidence-8"></a>Retest — `faults_final/disconnect/result.json`
- <a name="evidence-9"></a>SIGTERM — `faults_final/sigterm/result.json`
- <a name="evidence-10"></a>SIGKILL — `faults_final/sigkill/result.json`
- <a name="evidence-11"></a>Normal exit — `check_final/record_2026_1215_0327/dataset_info.json`
- <a name="evidence-12"></a>Regression — `regression/`
- <a name="evidence-13"></a>Tests — `unit_final.log`
