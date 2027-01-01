# S2 single-server batch capture

[Chinese version](S2_BATCH_CN.md)

This page covers a single instance. For parallel capture, see [multi-instance operation and acceptance](S2_PARALLEL.md).

## Acceptance criteria defined before implementation

On 2026-12-16, the test targeted independent jobs running serially on a dedicated CARLA 1.0 world. Failed jobs restart from the beginning in new directories. Partial observations remain available as evidence. Each planned job must yield exactly one publishable result. Absolute world frame IDs may overlap across jobs.

1. **Reproducible plan.** Submit an ordered list of self-contained YAML files. Validate them offline and freeze each file's original bytes, SHA-256, order, job ID, frame group count and attempt limit. Identical YAML at different positions represents intentional repetition. Reject invalid input, external route dependencies and any replacement or reordering of configurations on resume before recording. The batch directory alone must suffice to restart.
2. **Traceable state.** Persist each attempt number, path and running status before capture. Update the heartbeat and committed group count during recording. Give each attempt its own log and directory. Record its exit status, failure reason and result path. Distinguish successful capture, partial capture, configuration errors, retries, exhausted attempts and insufficient space. Replace state and publication manifests atomically. Only one scheduler may drive a given batch or dedicated server at a time.
3. **Predictable interruption handling.** A graceful stop prevents new jobs from starting. If the scheduler is forcibly terminated, an active recorder retains the lock. On resume, reconcile state, archive hashes, recordings on disk and per-frame checks before doing more work. Never recapture completed jobs or finished attempts awaiting publication. Report corruption in published data and preserve the original files. Rerunning a completed batch must create zero attempts and zero recording directories.
4. **Bounded retries.** Allow retries for individual stream timeouts, interruptions and temporary server failures. Permanent configuration errors end the job. Attempt limits survive restarts. Keep failed attempts out of the published batch and continue with the remaining independent jobs. Return a nonzero exit code if verification fails.
5. **Live workload.** Run 100 short jobs, 25 for each combination of Town01_Opt or Town02_Opt and ClearNoon or HardRainNight. Use 20 Hz, one vehicle, front RGB, rotating LiDAR and 10 frames per job. Include distinct jobs with identical input. Inject a missing camera callback at the fourth frame of one job. Forcibly stop the scheduler during another recording and restart in the same directory. Match each attempt record to its recording directory and manifest.
6. **Data acceptance.** Require 100 successful jobs, 1,000 published groups and 2,000 decoded observations. Verify clocks, poses, vehicles and world labels on every frame. Require zero omissions, duplicate publications and incorrect reuse. Expect one retry and three partial groups outside the published data. Report first-attempt and final success rates, throughput per wall-clock hour and disk usage. Distinguish live captures from simulated faults.

## Run and resume

Run commands from the repository root with CARLA 1.0 on a local Linux filesystem. For a small batch each attempt can start and stop its own server. Choose four consecutive free ports and generate two self-contained requests.

```sh
mkdir -p raw_data
work=$(mktemp -d "$PWD/raw_data/queue-XXXXXXXX")
.venv/bin/python tools/config_capture.py "$work/day.yaml" --from-config config/examples/long_capture.yaml --duration 0.5 --map Town01_Opt --weather ClearNoon
.venv/bin/python tools/config_capture.py "$work/night.yaml" --from-config config/examples/long_capture.yaml --duration 0.5 --map Town02_Opt --weather HardRainNight
batch="$work/batch"
.venv/bin/python tools/capture_batch.py "$batch" "$work/day.yaml" "$work/night.yaml" --port 3650 --launch-server --max-attempts 2
```

To reuse a single server process throughout the batch, start a dedicated Epic server following [AGENTS.md](../AGENTS.md). Submit with `--host 127.0.0.1 --port 2000` and omit `--launch-server`. The live acceptance script uses this method on port 3650. Each request independently loads its map, sets weather, initializes actors and restores the world. Keep other clients from driving that world. The scheduler locks the batch directory and the RPC and Traffic Manager (TM) ports per local user. External servers use TM port 8000. Recorder-managed servers use the RPC port plus three. The locks coordinate local batch schedulers only. Isolate clients on other machines and processes that invoke the recorder directly.

During capture, read persisted progress from another terminal. To resume, supply the original batch directory. The `--wait-lock` option below lets the scheduler wait for an active recorder child process to exit. The final command runs offline.

```sh
.venv/bin/python tools/capture_batch.py "$batch" --status
.venv/bin/python tools/capture_batch.py "$batch" --wait-lock 180
.venv/bin/python tools/verify_recording.py "$batch" --batch --workers 2
```

- In serial mode with an external server, the scheduler probes the RPC port before claiming a job. If TCP connection fails, the batch pauses and returns 1. Unclaimed jobs retain their attempts. Once the server is available, resume from the original batch directory using the command above. Even an accessible port can experience RPC timeouts. Completed batches support offline review. With `--launch-server` the recorder starts the server.
- Job numbers follow argument order. The same YAML may appear more than once. A new batch requires an empty directory. For requests with `route.from_file`, first run `.venv/bin/python tools/config_capture.py frozen.yaml --from-config original.yaml`. All configurations pass offline validation before capture. If interrupted before the first initialization journal write, resubmit the YAML files. After that write, the scheduler can recover from directory snapshots. Resubmitted YAML must match the original bytes and order.
- `--max-attempts` includes the first attempt, defaults to 2 and is fixed at creation. The retry delay defaults to 2 seconds and is configurable with `--retry-delay`. Serial jobs persist the server address, launch mode and space thresholds from the first initialization journal write. The journal remains until the first state write completes. Unspecified options on resume retain their previous values. For Python usage see the [batch interface](ARCHITECTURE.md#submit-and-resume-batches-directly).
- The scheduler checks free space before claiming each job. It adds `--min-free-gib` to `--gib-per-sim-hour` multiplied by that job's duration in simulated hours. The defaults are 1 and 0 respectively. For the [S1 long workload](S1_CAPTURE.md), start with `--min-free-gib 5 --gib-per-sim-hour 12`. Measure other camera layouts and short-job overhead separately. Insufficient space pauses the batch without charging an attempt to an unclaimed job. Free space or adjust the thresholds, then resume. This check cannot reserve physical storage.
- On SIGINT or SIGTERM, the scheduler waits for the active attempt to finish and takes no new jobs. If SIGKILL terminates only the scheduler, its child inherits file locks and continues writing to its own log and directory. Recovery acquires the locks first and then verifies completed recordings frame by frame. An unavailable exit code remains `null`. If both scheduler and recorder stop, the recorder's terminal `complete` state determines success. A `running` checkpoint preserves only committed data. Even the last sampled frame cannot prove that the remaining world steps and cleanup completed.
- Sensor timeouts, transient RPC or I/O errors and process interruptions may retry within the remaining budget. Unknown errors, configuration errors, unavailable maps and verification failures end the affected job. Other jobs continue. Keep partial results separate and original observations intact. After permanent failure or exhaustion of the attempt budget, submit corrected requests in a new batch. A paused or failed queue, lock contention or mismatched archives or published results all yield nonzero exit codes.
- Verify only trusted local capture directories. Delivery requires a successful scheduler exit, a passing batch manifest and independent verification with `passed=true`. For reuse checks and frame access, identify a recording by its full relative path or job ID. Recording directory names have only minute precision.

## Files for tracing a job

| File | Contents |
| --- | --- |
| `batch_plan.json` | Ordered jobs, original paths, SHA-256 of each original file, map, weather, frame groups, duration, attempt limit and overall hash |
| `jobs/job-000001/capture.yaml` | Frozen job request. Recovery uses this snapshot without accessing the original path. |
| `batch_state.json` | Batch state, server settings, heartbeat and each attempt's progress, command, PID, exit code, error and result path |
| `jobs/job-000001/attempt-001/recorder.log` | Standard output and error for one attempt. The adjacent `record_*` directory contains data and `dataset_info.json`. |
| `batch_acceptance.json` | Published once all jobs pass verification. One selected attempt per job, with absolute first and last frames, group count, configuration hash, seed and decoded counts by blueprint. |

Jobs move from `pending` to `running`, through `retrying` when eligible, and finally to `complete` or `failed`. The scheduler writes state by atomic replacement roughly once a second while the child recorder runs. Progress reflects the most recently committed index. After an abnormal scheduler exit, the on-disk state may still say `running`. Recovery relies on file locks and the recording manifest. Directory discovery exposes no attempts before batch publication. The single-recording verification command can still diagnose a failed recording directly.

## Repeat the live run

Choose a new directory without existing data. The test starts a dedicated server with corrected visibility settings and shuts it down afterward. Free the RPC port range and external TM port 8000 first. Fault injection applies only inside the test script. Add `--per-cell 2` for an initial eight-job run.

```sh
.venv/bin/python tests/smoke_capture_batch.py raw_data/audits/s2_replay --port 3650
.venv/bin/python tools/verify_recording.py raw_data/audits/s2_replay/batch --batch
.venv/bin/python tests/test_sensor_data_format.py --data-dir raw_data/audits/s2_replay/batch
```

The script moves its generated source YAML files away before resuming. For each job, it compares the submitted file, frozen request, state, directory, inode, recording manifest and offline decoding results. It compares all attempt directories, recording directories and manifest hashes before and after a repeat run. The original attempt's log and partial recording retain evidence of the injected fault.

## Live results

The main batch passed. Using the [S1 sensor layout](../config/examples/long_capture.yaml), each job ran for 10 world steps at 20 Hz with a vehicle-mounted 320 × 240 RGB camera and 16-channel rotating LiDAR. Indices committed every two groups. Each of the four combinations included a pair of identical YAML requests, giving 96 distinct hashes across 100 jobs. No two of the 101 attempts overlapped in time.

| Map | Weather | First-attempt passes | Final passes | Published groups | RGB / LiDAR |
| --- | --- | ---: | ---: | ---: | ---: |
| Town01_Opt | ClearNoon | 24 | 25 | 250 | 250 / 250 |
| Town01_Opt | HardRainNight | 25 | 25 | 250 | 250 / 250 |
| Town02_Opt | ClearNoon | 25 | 25 | 250 | 250 / 250 |
| Town02_Opt | HardRainNight | 25 | 25 | 250 | 250 / 250 |
| Total | | 99 | 100 | 1,000 | 1,000 / 1,000 |

First-attempt success was 99% and final success was 100%. There were no missed jobs, duplicate publications or replacements of successful directories after restart. A full rerun added zero attempts and zero recording directories. Independent sensor verification, preview listing and label input checks with world snapshots each found only the 100 accepted results. Job 3 contributed only its second attempt.

From submission after server readiness to scheduler publication, the batch took 1,053.97 seconds. This included independent map loads, failure, recovery and per-job verification. It excluded cold startup, replay of the completed batch and external checks. The 50 seconds of accepted simulation yielded 341.56 jobs or 3,415.65 complete groups per wall-clock hour. The batch directory occupied 196,476,928 allocated bytes (187.375 MiB), including snapshots, logs, indices and failed attempts, excluding the external server directory. That corresponds to 14.15 GB per simulated hour. Frequent reloads and fixed overhead dominate these short jobs, so the figures apply only to this workload.

Raw data and logs remain local under `raw_data/audits/s2_20261216/`, outside Git. [Summary and overlap checks](#evidence-1) · [Publication manifest](#evidence-2) · [Per-job decoding report](#evidence-3) · [Label input checks](#evidence-4)

## Fault and regression evidence

On 2026-12-16, the tests used an RTX 4090 with the CARLA 1.0 Linux release and its matching Python wheel. The test script used live worlds, actors and sensors. It controlled when to discard callbacks and when to terminate its own scheduler. The production entry point has no fault injection flags.

- Job 3's first attempt discarded `ego_vehicle/rgb_front` callbacks from group 4 onward. The recorder timed out at world frame 29205 and exited with code 1. The first three groups remained independently verifiable, with three images and three point clouds. The second attempt captured all 10 groups from the beginning. [Partial recording verification](#evidence-5)
- During job 6, after the recorder connected and while the manifest still said `running`, the test sent SIGKILL only to the scheduler. It moved the original YAML directory away and restarted using the same batch path and RPC port. The new scheduler waited for the recorder to release the lock, verified each frame and recovered the original directory with the same inode. The attempt number remained 1, `recovered=true` and the unavailable exit code was `null`. [Recording manifest at interruption](#evidence-6) · [Directory comparison baseline](#evidence-7)
- The main batch restart explicitly passed port 3650. After adding persistent server settings, we used the final script for a separate eight-job run covering the same four combinations. Restart used only the directory and `--wait-lock 180`, without source YAML, host or port arguments. Job 6 reused the original attempt. Jobs 7 and 8 automatically connected to port 3650. Nine attempts yielded 80 accepted groups and 160 observations. There were no overlaps, missed jobs, duplicate publications or additions on replay. [Supplementary run](#evidence-8) · [Resume command](#evidence-9)
- Code regression tests covered interrupted snapshot writes, repeated configurations, a second interruption during recovery, recorder termination, exhausted retries, mismatched state and manifests, insufficient space, lock conflicts and isolation of unpublished data. [Plan tests](../tests/test_batch_plan.py) · [Scheduler tests](../tests/test_capture_batch.py) · [Publication tests](../tests/test_batch_publication.py)
- The dedicated Town10HD batch entry point and existing manifest reader remain available. We rechecked three recordings made with corrected settings. All 7,200 frames, 43,200 fisheye images, 43,200 instance reference images and 7,200 HSS files passed. [Town10HD report](#evidence-10)

## Local evidence

Paths are relative to the repository root on the capture machine. Git excludes recordings and generated reports.

- <a name="evidence-1"></a>Summary and overlap checks — `raw_data/audits/s2_20261216/full/result_recheck.json`
- <a name="evidence-2"></a>Publication manifest — `raw_data/audits/s2_20261216/full/batch/batch_acceptance.json`
- <a name="evidence-3"></a>Per-job decoding report — `raw_data/audits/s2_20261216/full/verify.log`
- <a name="evidence-4"></a>Label input checks — `raw_data/audits/s2_20261216/full/label-check.txt`
- <a name="evidence-5"></a>Partial recording verification — `raw_data/audits/s2_20261216/full/partial.json`
- <a name="evidence-6"></a>Recording manifest at interruption — `raw_data/audits/s2_20261216/full/interrupted_manifest.json`
- <a name="evidence-7"></a>Directory comparison baseline — `raw_data/audits/s2_20261216/full/before_resume.json`
- <a name="evidence-8"></a>Supplementary run — `raw_data/audits/s2_20261216/resume_only/result.json`
- <a name="evidence-9"></a>Resume command — `raw_data/audits/s2_20261216/resume_only/resume.command.json`
- <a name="evidence-10"></a>Town10HD report — `raw_data/audits/s2_20261216/town10hd_regression.json`
