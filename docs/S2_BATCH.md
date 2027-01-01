# S2 · Batch capture on one server

[Chinese version](S2_BATCH_CN.md)

Run ordered jobs on one dedicated CARLA 1.0 world and publish one verified take per job. Use a trusted local Linux filesystem. [Multiple servers](S2_PARALLEL.md) · [Python API](ARCHITECTURE.md#submit-and-resume-batches-directly)

## Run and resume

Start in the repository root. Use an empty batch directory. Reserve four consecutive ports to launch a server per attempt. This example submits two self-contained requests.

```sh
mkdir -p raw_data
work=$(mktemp -d "$PWD/raw_data/queue-XXXXXXXX")
.venv/bin/python tools/config_capture.py "$work/day.yaml" --from-config config/examples/long_capture.yaml --duration 0.5 --map Town01_Opt --weather ClearNoon
.venv/bin/python tools/config_capture.py "$work/night.yaml" --from-config config/examples/long_capture.yaml --duration 0.5 --map Town02_Opt --weather HardRainNight
batch="$work/batch"
.venv/bin/python tools/capture_batch.py "$batch" "$work/day.yaml" "$work/night.yaml" --port 3650 --launch-server --max-attempts 2
```

To reuse one [dedicated Epic server](../AGENTS.md), replace `--port 3650 --launch-server` with `--host 127.0.0.1 --port 2000`. Each request reloads the map, weather and actors, then restores the world. Per-user locks cover the batch, RPC and Traffic Manager ports (external 8000, managed RPC + 3). Isolate other users, remote clients and direct recorders yourself.

Check progress from another shell, resume after the lock clears (wait up to 180 s here), then verify offline. Require exit 0, a published manifest and independent `passed=true`.

```sh
.venv/bin/python tools/capture_batch.py "$batch" --status
.venv/bin/python tools/capture_batch.py "$batch" --wait-lock 180
.venv/bin/python tools/verify_recording.py "$batch" --batch --workers 2
```

### Before a job starts

- Validate all requests offline. Freeze `route.from_file` dependencies first. Order defines job IDs, so identical YAML may appear twice. Until the initialization journal exists, resubmit inputs after interruption. Thereafter the directory suffices. Resubmitted bytes and order must match.

```sh
.venv/bin/python tools/config_capture.py frozen.yaml --from-config original.yaml
```

- The journal persists until the first state write. Resume inherits server address, launch mode and space limits unless overridden. `--max-attempts` includes the first run and stays fixed (default 2). `--retry-delay` defaults to 2 s.
- Require free GiB ≥ `--min-free-gib` + `--gib-per-sim-hour` × simulated hours. Defaults are 1 and 0. Start with 5 and 12 for the [S1 load](S1_CAPTURE.md). Remeasure other rigs. The check reserves no space.
- Low space or a failed external RPC port probe pauses without spending an attempt. A closed port returns 1. TCP success cannot rule out RPC timeouts. Fix and resume. Completed batches need no server.

### Recovery decisions

| Event | Action |
| --- | --- |
| SIGINT, SIGTERM | Finish the active attempt and stop taking jobs. |
| Scheduler killed | The recorder retains locks and its own log. Wait for release, compare state and hashes, then decode finished attempts before reuse. Uncollected exit codes remain `null`. |
| Both processes lost | Only a `complete` take can qualify. A `running` checkpoint proves only its committed prefix, even if the last sampled frame exists. |
| Timeout, interruption, transient RPC or I/O error | Retry from scratch in a new directory within budget. Preserve partial takes separately. |
| Bad configuration, missing map, failed verification, unknown error or exhausted retries | Fail that job and continue others. Submit corrections as a new batch. Never overwrite corrupt published data. |

Pauses, failures, lock conflicts and archive mismatches return nonzero.

## Trace a job

Use job IDs or full relative paths. Minute-resolution directory names and absolute world frames may repeat.

| File | Contents |
| --- | --- |
| `batch_plan.json` | Ordered paths, YAML SHA-256, map, weather, groups, duration, attempt limit and plan hash. |
| `jobs/job-000001/capture.yaml` | Frozen request, independent of source. |
| `batch_state.json` | Atomic state and settings. Record each attempt before launch, then heartbeat about once a second with committed progress, command, PID, exit, error and path. |
| `jobs/job-000001/attempt-001/recorder.log` | Standard output and errors alongside `record_*/dataset_info.json`. |
| `batch_acceptance.json` | Atomic publication only after all pass. One attempt per job with frame bounds, count, hash, seed and decoded counts by blueprint. Discovery hides unpublished attempts. |

Jobs move from `pending` to `running`, optionally through `retrying`, then `complete` or `failed`. Diagnose failed takes with single-recording verification.

## Live acceptance · 2026-12-16

Use a fresh path and free ports 3650–3653 and 8000. The test starts and stops a dedicated server with visibility corrections. Only the test injects failures. Add `--per-cell 2` for eight jobs.

```sh
.venv/bin/python tests/smoke_capture_batch.py raw_data/audits/s2_replay --port 3650
.venv/bin/python tools/verify_recording.py raw_data/audits/s2_replay/batch --batch
.venv/bin/python tests/test_sensor_data_format.py --data-dir raw_data/audits/s2_replay/batch
```

RTX 4090, Linux, matching CARLA 1.0 wheel. Each [job](../config/examples/long_capture.yaml) captured one vehicle, 320 × 240 RGB and 16-channel LiDAR for 10 ticks at 20 Hz, committing every two groups. Each cell repeated one request (96 distinct hashes).

| Map | Weather | First pass | Final | Groups |
| --- | --- | ---: | ---: | ---: |
| Town01_Opt | ClearNoon | 24 | 25 | 250 |
| Town01_Opt | HardRainNight | 25 | 25 | 250 |
| Town02_Opt | ClearNoon | 25 | 25 | 250 |
| Town02_Opt | HardRainNight | 25 | 25 | 250 |

- [101 attempts](#evidence-1) never overlapped. [Publication](#evidence-2) reached 100/100 from 99 first passes. [Decoding](#evidence-3) verified clocks, poses, vehicles, world labels and 1,000 observations per sensor. Preview and [labels](#evidence-4) saw only published takes. Replay added or replaced nothing.
- [Job 3](#evidence-5) lost front RGB from group 4, timed out at frame 29205 and exited 1. Three groups remained verifiable. Only attempt 2 published all ten.
- [Job 6](#evidence-6) survived scheduler SIGKILL and removal of source YAML. Restart on port 3650 reused [the same inode](#evidence-7) and first attempt with `recovered=true`. After settings persistence, [eight jobs](#evidence-8) resumed using [only the directory and lock wait](#evidence-9). Jobs 7–8 inherited 3650. Nine attempts produced 80 groups and 160 observations.
- [Plan](../tests/test_batch_plan.py), [scheduler](../tests/test_capture_batch.py) and [publication](../tests/test_batch_publication.py) tests cover interrupted writes, repeated recovery, lock conflicts, exhausted retries, low space and mismatched state. [Town10HD](#evidence-10) reverified three takes, 7,200 frames, 43,200 images per modality (fisheye and instance) and 7,200 HSS clouds.

**Short-job capacity.** Submission to publication took 1,053.97 s for 50 simulated seconds, including reloads, recovery and checks but excluding startup and external rechecks. Throughput was 341.56 jobs or 3,415.65 groups per wall hour. The batch used 196,476,928 bytes (187.375 MiB) including failures and logs, excluding the external server. Its 14.15 GB/simulated hour reflects frequent reloads.

## Local evidence

Relative to `raw_data/audits/s2_20261216/` on the capture host. Git excludes these files.

- <a name="evidence-1"></a>Summary — `full/result_recheck.json`
- <a name="evidence-2"></a>Publication — `full/batch/batch_acceptance.json`
- <a name="evidence-3"></a>Decode — `full/verify.log`
- <a name="evidence-4"></a>Labels — `full/label-check.txt`
- <a name="evidence-5"></a>Partial — `full/partial.json`
- <a name="evidence-6"></a>Interruption — `full/interrupted_manifest.json`
- <a name="evidence-7"></a>Directories — `full/before_resume.json`
- <a name="evidence-8"></a>Retest — `resume_only/result.json`
- <a name="evidence-9"></a>Resume — `resume_only/resume.command.json`
- <a name="evidence-10"></a>Town10HD — `town10hd_regression.json`
