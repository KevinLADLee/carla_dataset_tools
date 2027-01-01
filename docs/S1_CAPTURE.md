# S1 acceptance for long single-server captures

[Chinese version](S1_CAPTURE_CN.md)

On 2026-12-15, we tested a single instance at a fixed simulation step using the CARLA 1.0 Linux release and matching wheel. The run used Town01_Opt, seed 17, one ego vehicle under Traffic Manager control, front RGB, rotating LiDAR and Epic offscreen rendering. Capacity estimates apply only to this configuration.

## Acceptance criteria

1. Advance the world synchronously in 0.05 s steps and save every step. Run 72,000 consecutive steps for one hour of simulation. The first and last timestamps should span 3,599.95 s, allowing 10 µs of floating-point error per step. Require 72,000 consecutive frame groups and 144,000 sensor observations. For every frame, check raw payloads, poses, vehicle state, world IDs and the master clock. Cross-table offsets must stay within 1 µs. Reject missing, duplicate, out-of-order or mistimed frames.
2. Publish indices every 200 complete groups. Limit the production queue to eight callbacks per stream. Check sequence and time continuity at segment boundaries. Peak in-memory index size must fit in one segment. Track wall time, disk use, P95 write time, peak client RSS, GPU memory and trends across segments. Verify clocks, controls, trajectories and objects over a 600-frame turning or stopping window from a live run. Removing a file must produce an error naming the frame and sensor.
3. Test normal shutdown, SIGTERM, forced termination, an index write failure and a server outage separately. Published indices must remain verifiable and readable. Keep all uncommitted data invisible. Never promote a damaged or interrupted recording to complete or run repairs during capture. Existing recordings must remain readable in their original format.
4. Report live and synthetic results separately. Recovery retrieves the published prefix. Use a new directory for another capture. Recovery does not reconstruct CARLA's internal world state.

## Repeat the tests

Run these commands from the repository root with four consecutive free ports. The recorder starts and stops its own dedicated server. The metrics script measures Python client memory, samples GPU memory across the entire card and includes every file under the output root in disk usage. Use a new directory for each run.

```sh
audit=$(mktemp -d "$PWD/raw_data/s1-XXXXXXXX")
.venv/bin/python tools/capture_metrics.py --output "$audit/metrics.json" --data-dir "$audit/takes" \
  -- .venv/bin/python -u data_recorder.py --port 3470 --launch-server \
  --config config/examples/long_capture.yaml --output-root "$audit/takes" >"$audit/recording.log" 2>&1
.venv/bin/python tests/validate_long_capture.py "$audit"/takes/record_*
```

The verifier reads RGB, PLY, vehicle state and world snapshots frame by frame. It checks absolute frame IDs, timestamps, point counts, coordinates, extra rows and extrinsics. Vehicle position must agree with the corresponding world actor ID to within 1 mm. Reconstruct sensor poses from the vehicle pose and calibration. Position error must be below 1 mm and rotation matrix element errors below 0.0001. The default turning window covers groups 601–1,200. Use `--turn-offset` for a different zero-based starting offset. Heading must span more than 30°, and maximum absolute steering input must exceed 0.1.

### Committed data and recovery

`recording.index_segment_frames` specifies complete frame groups per segment and defaults to 200. Each segment appends rows to the existing three levels of CSV indices, avoiding a separate file merge. After synchronizing index writes, the recorder atomically replaces `dataset_info.json` to publish each index's committed byte count and cumulative SHA-256 together with the segment number and last frame. Readers verify this prefix and ignore any uncommitted tail. The hashes cover indices only. The verifier checks and decodes raw observations separately.

- On normal exit or SIGTERM, the recorder also commits completed groups in the last short segment. A recording interrupted by SIGTERM remains `partial`.
- Forced termination or a full disk can leave extra files or incomplete rows. First run the read-only check below. If the recorder has stopped and the manifest still says `running`, the second command marks the recording `partial`, or `failed` if there are zero frames. The command rejects directories still locked by a recorder, completed recordings and indices that fail verification.
- Use [RecordingReader](RECORDING_READER.md) with `allow_partial=True` for read-only access to the committed prefix. Uncommitted tails remain untouched and are excluded from labeling and replay. Recovery neither replays lost world state nor appends more capture data to the old directory. Tests covered process and server failures. Sudden host power loss remains untested.

```sh
.venv/bin/python tools/recover_recording.py "$audit"/takes/record_*
# Run only after the recorder exits and only if the manifest still says running.
.venv/bin/python tools/recover_recording.py "$audit"/takes/record_* --mark-interrupted
```

To run fault tests separately, free local port 8000 and the specified CARLA server ports. Each case launches a fresh server and recorder process. Tests signal only their own child processes.

```sh
.venv/bin/python -m unittest tests.test_index_checkpoint tests.test_recording_reader tests.test_capture_barrier
.venv/bin/python tests/smoke_capture_recovery.py "$audit/faults" --port 3470
```

## Measurements on 2026-12-15

We used an RTX 4090 and the [test configuration](../config/examples/long_capture.yaml) with front RGB at 320 × 240 and a 16-channel LiDAR rated at 100,000 points per second and 20 Hz rotation. Recordings and logs remain local under `raw_data/audits/s1_20261215/`. The repository holds only code, configurations and documentation.

### Preliminary run and negative controls

A 601-step run with the same workload wrote 1,202 observations for absolute frames 8480–9080 in segments of 200, 200, 200 and 1 groups. In separate copies, removing either RGB or LiDAR for frame 8680 caused the reader to identify the affected file and sensor. Frames 8679 and 8681 remained readable. The verifier also detected a 50 ms offset in that frame's LiDAR pose timestamp, swapped image index entries and a truncated master index. [Fault injection results](#evidence-1)

### Sustained capture and resource use

The recorder committed 360 segments covering absolute frames 8695–80694. The first and last timestamps differed by 3,599.950054 seconds. At most 200 groups per segment stayed in memory. Both sensor queues peaked at one entry. [Recording manifest](#evidence-2) · [Raw metrics](#evidence-3) · [Resource trends](#evidence-4)

We decoded 72,000 RGB images and 72,000 PLY files containing 155,824,235 LiDAR points. We found no missing, duplicate, out-of-order or misaligned frames. Maximum world step error was within 7.46 × 10⁻¹⁰ s. The world position of ego vehicle ID 193 agreed with vehicle state on every frame. The vehicle traveled about 16.22 km. Maximum sensor mount position error was 0.043 mm. A time-window read of frames 9295–9894 returned all 600 groups. Heading spanned 92.09° and maximum absolute steering input reached 0.80. [Frame verification summary](#evidence-5)

| Metric | Result |
| --- | --- |
| Wall time including server startup and shutdown | 1,575.44 s, about 26 min 15 s |
| Mean complete frame groups | 45.70 per wall-clock second |
| Allocated disk space including raw files, indices and server logs | 11.49 GiB per simulated hour |
| P95 save time | 25.765 ms including callback waits and segment commits |
| Peak client RSS | 297.81 MiB |
| Peak GPU memory | 10,982 MiB sampled every 5 s across the entire card, including other processes |

Throughput over six successive 12,000-frame windows was 64.82, 65.99, 43.24, 39.59, 39.19 and 39.46 groups per second. Use sustained throughput from the second half for capacity planning. Six fisheyes and HSS have different rendering costs and file sizes and require a separate stress test.

**Memory limits.** A separate simulation of the same number of index rows raised peak RSS by 520 KiB over the process baseline with 200-frame segments and by 108,068 KiB when buffering the whole recording. In the live run, total client RSS still grew by about 0.19 KiB per frame after frame 10,000. Isolated segmented indexing did not reproduce that growth. Stable client memory usage remains unconfirmed. Further measurements should separate costs for the native client, sensor callbacks and writers. [Isolated process comparison](#evidence-6)

### Failure handling

The first outage test exposed a cleanup ordering issue. After the simulator stopped, the client waited for the 120 s rendering timeout and then waited again for each actor destruction. The test terminated the process after 300 s. The recovery tool retrieved the first 20-frame segment. [First outage recovery](#evidence-7)

After the fix, the recorder publishes locally completed frames and the failure reason before checking the remote server. When the simulator is unreachable, the recorder skips remote destruction while still closing local writer threads, track files and the dedicated server. The rerun exited after 122.13 s with 26 completed groups and all 52 observations. The status was `partial`. [Outage rerun](#evidence-8)

Fault tests committed every 20 frames. SIGTERM preserved 26 groups, including the six frames in the short final segment. SIGKILL left the manifest at `running`. Recovery retained 20 frames and excluded the five uncommitted images on disk. Both tests decoded every recoverable frame and confirmed that the reader denied access to the next frame. [SIGTERM results](#evidence-9) · [SIGKILL results](#evidence-10)

The outage cleanup order changed after the one-hour test. A separate 601-frame run tested normal shutdown after the change. All four index segments and 1,202 observations passed. [Rerun manifest](#evidence-11)

A test injected ENOSPC to simulate a full disk after the vehicle index append but before completion of the world index write. The manifest still pointed to the previous segment and cleanup avoided duplicate appends. When manifest replacement failed, preview, labeling and streaming reads all respected the manifest boundary even with extra complete rows and a damaged UTF-8 tail on disk. [Index regression](../tests/test_index_checkpoint.py)

### Final regression

All 221 unit tests passed. Live reruns covered a six-frame road reference, 13 bundled profiles, 15 writer types, mixed sampling rates and two three-frame captures. The offline reader scanned both new and historical CARLA 1.0 batches. Each contained four recordings, 15 sensor types and 97 observations. Counts matched individual decoding results. [Live regression log](#evidence-12) · [Unit test log](#evidence-13)

## Local evidence

Paths are relative to the repository root on the capture machine. Git excludes recordings and generated reports.

- <a name="evidence-1"></a>Fault injection results — `raw_data/audits/s1_20261215/negative_controls.json`
- <a name="evidence-2"></a>Recording manifest — `raw_data/audits/s1_20261215/hour/record_2026_1215_0256/dataset_info.json`
- <a name="evidence-3"></a>Raw metrics — `raw_data/audits/s1_20261215/hour.json`
- <a name="evidence-4"></a>Resource trends — `raw_data/audits/s1_20261215/hour_resources.json`
- <a name="evidence-5"></a>Frame verification summary — `raw_data/audits/s1_20261215/hour_validation.json`
- <a name="evidence-6"></a>Isolated process comparison — `raw_data/audits/s1_20261215/index_memory/results.json`
- <a name="evidence-7"></a>First outage recovery — `raw_data/audits/s1_20261215/faults/disconnect/recovered.json`
- <a name="evidence-8"></a>Outage rerun — `raw_data/audits/s1_20261215/faults_final/disconnect/result.json`
- <a name="evidence-9"></a>SIGTERM results — `raw_data/audits/s1_20261215/faults_final/sigterm/result.json`
- <a name="evidence-10"></a>SIGKILL results — `raw_data/audits/s1_20261215/faults_final/sigkill/result.json`
- <a name="evidence-11"></a>Rerun manifest — `raw_data/audits/s1_20261215/check_final/record_2026_1215_0327/dataset_info.json`
- <a name="evidence-12"></a>Live regression log — `raw_data/audits/s1_20261215/regression/`
- <a name="evidence-13"></a>Unit test log — `raw_data/audits/s1_20261215/unit_final.log`
