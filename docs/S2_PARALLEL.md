# S2 parallel capture on multiple instances on one host

[Chinese version](S2_PARALLEL_CN.md)

## Acceptance criteria defined before implementation

The 2026-12-18 comparison used the CARLA 1.0 release and the same GPU on one host. The single-instance run finished before the two-server run started, so the experiments never used the GPU at the same time. Both used the previous S2 batch of 100 original requests. We checked each SHA-256 in submission order. Each combination of Town01_Opt or Town02_Opt and ClearNoon or HardRainNight had 25 jobs. Each job used 20 Hz, 10 world steps, a single vehicle, front RGB and 16-channel rotating LiDAR. The 100 jobs had 96 distinct hashes.

1. **Isolation and concurrency.** Run two independent server processes in separate user directories with distinct RPC, streaming, auxiliary and Traffic Manager ports. One recorder per instance drives the clock. Require concurrent recording on different instances and zero overlapping attempts on the same instance. Bind each attempt to a unique combination of job, attempt number, instance and output directory. Reject conflicting ports and a second scheduler.
2. **Live failure and recovery.** During parallel capture, terminate one CARLA server owned by the test to cause an actual failure in an active job. Keep the healthy instance running. Restore the failed server, then forcibly stop and restart the scheduler before the batch finishes. Preserve incomplete records, errors and exit information. Only failed jobs may retry, within budget. Recover finished and active attempts. The batch directory alone must suffice to recover assignments and server settings.
3. **Frame verification.** For each job, compare the original YAML, frozen plan, state, actual directory, instance ports, map, weather, seed and publication manifest. Use independent server world and sensor provenance evidence to detect cross-instance mix-ups. Verify frame IDs, timestamps, vehicle and world poses, images and point clouds for every accepted frame. Different worlds may share frame IDs. Swapping samples between instances must fail verification.
4. **Completeness and deduplication.** Each run must yield exactly 100 accepted jobs, 1,000 published groups and 2,000 decodable observations. Require zero mixed frames, missed captures, duplicate publications or recaptures of completed jobs after restart. Expect only one additional failed attempt with two instances. Exclude its directory from publication. Repeating a completed batch must add zero attempts and zero recording directories.
5. **Comparable capacity measurements.** Use identical rendering and sampling settings in both runs. Measure wall time from server readiness to publication, including scheduling overhead, failure and recovery. Report throughput during fault-free operation separately. Sample total memory for the servers, scheduler and recorders and GPU memory across the whole card at equal intervals. Report peaks, sampling methodology and observed speedup without assuming linear scaling. If the hardware cannot sustain parallel capture, record the bottleneck and revised settings.

## Usage

Batches follow the [S2 per-job snapshot and publication rules](S2_BATCH.md). Start two dedicated CARLA 1.0 servers on the Linux host with separate user directories and Epic offscreen rendering as described in [AGENTS.md](../AGENTS.md). Add `-carla-rpc-port=3670` to one launch command and `-carla-rpc-port=3680` to the other. Ensure no other client advances either world. In parallel mode each Traffic Manager (TM) uses the instance's RPC port plus three. Single-instance mode with an external server still defaults to TM port 8000.

```sh
.venv/bin/python tools/capture_batch.py raw_data/pool01 first.yaml second.yaml third.yaml \
    --ports 3670 3680 --start-interval 4 --max-attempts 2
.venv/bin/python tools/capture_batch.py raw_data/pool01 --status
.venv/bin/python tools/capture_batch.py raw_data/pool01 --wait-lock 180
.venv/bin/python tools/verify_recording.py raw_data/pool01 --batch
```

- `--ports` requires at least two separate RPC ports on one host. Reserve four consecutive ports per instance, here 3670–3673 and 3680–3683. The scheduler rejects overlapping ranges, instances in use by another scheduler and changes in instance identity or order on resume. Locks coordinate batch processes running under the same user on the same host.
- With `--launch-server`, each attempt starts and stops a dedicated server. This suits short queues or cases requiring complete isolation per attempt. Omit it to reuse running servers. The capacity test below reuses two persistent processes. A separate test script injects failures and restarts servers. The production scheduler never stops or restarts external servers.
- One scheduler claims jobs, updates state and verifies results. Each instance drives one world. Job IDs and publication order follow the original YAML list even when jobs finish out of order. By default an idle instance receives the next job immediately. Use `--start-interval` to set a minimum dispatch interval and stagger GPU memory peaks during map loads. Free-space checks include estimated storage for all active jobs plus the new one.
- The scheduler temporarily skips unreachable external instances. If none are available and no recording is active, the batch pauses without consuming pending jobs' attempts. After a retryable error such as an RPC timeout, the scheduler briefly stops dispatching to that instance and prefers another available one. After an external server failure, wait for the old recorder to exit before restoring the server on its original port. Resume the queue if it has paused.
- Use the third command once the original scheduler has exited. Active child processes inherit the locks. Wait for their completion before verification and dispatch. Both the frozen plan and initialization journal contain the parallel instance settings. Recovery stops if a completed job fails revalidation. Failed attempt directories remain available for diagnosis. Only after all jobs pass does the scheduler publish `batch_acceptance.json` in original order.

## Detect mixed frames

At dispatch, the scheduler combines the batch plan hash, job ID and attempt number into an attempt token. It explicitly passes the host, RPC port, TM port and token to the recorder. Before capture, the recorder reads the world ID, map, actual weather parameters and TM port. At each tick it checks the snapshot's world ID and frame ID. Different instances can share a frame ID, so this alone cannot establish duplication.

After sensor writes finish, parallel capture creates `frame_sources.csv`. For each frame it records the instance details above, timestamp and SHA-256 hashes of individual sensor files and the world snapshot. The provenance table and indices share a checkpoint. Verification recomputes hashes from actual files, then checks calibration, clocks, poses and decoded observations. The table can detect content changes only after the data was saved. Aggregated GNSS and IMU streams still undergo row-by-row validation. Legacy single-instance recordings need no additional provenance table.

## Repeat and compare the live captures

Run the following commands from the repository root. Use an existing 100-job single-server batch as the frozen input. Choose a new output directory for each run and wait for one run to exit before starting the next. The dedicated test script takes control of the specified ports. In `parallel` mode it terminates only the server process groups and scheduler that it started.

```sh
source_batch=raw_data/audits/s2_20261216/full/batch
out=raw_data/audits/s2_pair_replay
for mode in single probe parallel; do
    .venv/bin/python tests/smoke_parallel_batch.py "$mode" "$source_batch" "$out/$mode" --port 3670 || break
    .venv/bin/python tests/validate_parallel_batch.py "$out/$mode" || break
done
.venv/bin/python tests/compare_parallel_batch.py "$out/single" "$out/parallel"
```

> Commit `5a1e505` predates the history squash. Exact reproduction requires a repository that still contains this commit. For a new comparison using current code, skip the archive step and omit `--code-root`.

Single-instance mode defaults to the current workspace code. To reproduce this comparison, first run `mkdir -p "$out/baseline"` and `git archive 5a1e505 | tar -xf - -C "$out/baseline"`. Append `--code-root "$out/baseline"` only to the `single` capture command. For each full experiment, measure from server readiness until successful scheduler verification and publication. Exclude replay of the completed batch and additional offline acceptance checks. Also measure the fault-free window from the first dispatch until the 40th job passes.

Sample once per second. RSS sums resident memory across the servers, scheduler and recorder processes at each sample. PSS apportions shared pages proportionally. The monitor keeps tracking active recorders after scheduler exit. Process totals exclude the acceptance script itself. GPU memory comes from `nvidia-smi` for the entire card, including desktop workloads. The sampling interval affects the observed peaks.

## Live failure timeline on 2026-12-18

The RTX 4090 had 24,564 MiB of GPU memory. The single-server control used a working copy of the preceding commit `5a1e505`. The original requests came from `raw_data/audits/s2_20261216/full/batch`. Both experiments used the same visibility corrections and Epic offscreen rendering. This single-server control had no injected failure. Parallel mode used a minimum launch interval of 4 seconds to stagger map loads and reloads. Outputs for both runs remain local under `raw_data/audits/s2_parallel_20261218/`.

1. **Preliminary run.** We selected the first two identical requests in each combination. Each server completed four jobs. All 80 groups and 160 observations passed. In separate temporary copies, we substituted different image and point cloud bytes from the other instance while retaining the original filenames and indices. The verifier identified frame 49,125 in both cases. [Preliminary report](#evidence-1)
2. **Server failure.** After the first 40 jobs passed and job 41 loaded Town01_Opt, we terminated the managed server process group on port 3670. The recorder was obtaining the Traffic Manager. It timed out after 120 seconds and exited with code 1 without committing any frames. The original attempt remained separate. The script waited for the old recorder to exit before restarting the server on the original port. The replacement was ready 131.91 seconds after failure injection. The healthy server on port 3680 completed jobs 42–53 during the outage, then handled and passed the second attempt at job 41. [Failure record](#evidence-2)
3. **Scheduler interruption.** At 60 completed jobs, jobs 61 and 62 were both recording. We sent SIGKILL to the scheduler. Both servers and active recorders continued running. Restart used only the batch directory and `--wait-lock 180`. The original recorders had PIDs 2563507 and 2563634. Each saved 10 frames and passed frame-by-frame verification. Both attempts received `recovered=true`. Exit codes that the previous scheduler could not collect remained `null`. [State at interruption](#evidence-3) · [Resume command](#evidence-4)

## Full batch results

Both instances together passed all 100 jobs. Port 3670 contributed 44 published jobs and port 3680 contributed 56. Of 101 attempts, only job 41 needed a retry. Successful jobs across the two ports overlapped by a total of 463.12 seconds. There were zero overlaps on the same port. Scheduler restart preserved the inodes of all 63 existing recording directories. Manifest hashes remained unchanged for the 61 finished attempts. Replaying the completed batch added zero attempts and zero recording directories.

Each of the four map and weather combinations accounted for 25 jobs. Checks covered 1,000 timestamped ticks, 1,000 world snapshots, 1,000 RGB images, 1,000 point clouds and corresponding per-frame provenance hashes. No mixed frames, missed jobs or duplicate publications were found. In separate copies of frame 50,008 from port 3670, we substituted an actual image and an actual point cloud from another job on port 3680. Both checks reported a file hash mismatch at that frame. Preview, label input and sensor format checks each found only the 100 accepted results.

| Measurements on the same RTX 4090 | One instance | Two instances |
| --- | ---: | ---: |
| First-attempt passes / final passes | 100 / 100 | 99 / 100 |
| Submission to publication | 1,051.76 s | 625.61 s |
| Full batch jobs per wall-clock hour | 342.28 | 575.44 |
| Full batch groups per wall-clock hour | 3,422.83 | 5,754.38 |
| Fault-free time for first 40 jobs | 424.41 s | 218.96 s |
| Jobs per wall-clock hour for first 40 jobs | 339.29 | 657.65 |
| Total process RSS, mean / peak | 5.17 / 7.36 GiB | 8.53 / 13.52 GiB |
| Total process PSS, mean / peak | 4.94 / 7.21 GiB | 8.02 / 13.23 GiB |
| Whole-card GPU memory, mean / peak | 10.51 / 13.22 GiB | 17.99 / 22.22 GiB |
| Valid samples | 1,052 | 626 |

Fault-free throughput reached 1.94 times the single-instance rate. Across the full batch, including a server outage and scheduler recovery, two instances saved 426.15 seconds and reached 1.68 times the single-instance throughput. One server was offline during the outage, lowering the overall average. Peak card usage reached 22,755 MiB (92.6%), leaving only 1,809 MiB free. For this workload on this machine, limit persistent instances to two and retain the 4-second launch interval. These measurements cover only the short jobs described above. Measure six-fisheye setups, HSS or larger maps separately.

Traffic Manager initialization used the 120-second rendering timeout. After a server failure, this wait delays reuse of the same port. Evaluate a separate TM connection timeout while retaining the existing rendering wait for complex scenes.

[Single-instance acceptance](#evidence-5) · [Dual-instance acceptance and negative controls](#evidence-6) · [Capacity comparison](#evidence-7) · [Publication manifest](#evidence-8) · [Full segment verification](#evidence-9)

## Local evidence

Paths are relative to the repository root on the capture machine. Git excludes recordings and generated reports.

- <a name="evidence-1"></a>Preliminary report — `raw_data/audits/s2_parallel_20261218/probe/result.json`
- <a name="evidence-2"></a>Failure record — `raw_data/audits/s2_parallel_20261218/parallel/server_fault.json`
- <a name="evidence-3"></a>State at interruption — `raw_data/audits/s2_parallel_20261218/parallel/interrupted_state.json`
- <a name="evidence-4"></a>Resume command — `raw_data/audits/s2_parallel_20261218/parallel/resume.command.json`
- <a name="evidence-5"></a>Single-instance acceptance — `raw_data/audits/s2_parallel_20261218/single/result.json`
- <a name="evidence-6"></a>Dual-instance acceptance and negative controls — `raw_data/audits/s2_parallel_20261218/parallel/result.json`
- <a name="evidence-7"></a>Capacity comparison — `raw_data/audits/s2_parallel_20261218/parallel/comparison.json`
- <a name="evidence-8"></a>Publication manifest — `raw_data/audits/s2_parallel_20261218/parallel/batch/batch_acceptance.json`
- <a name="evidence-9"></a>Full segment verification — `raw_data/audits/s2_parallel_20261218/parallel/verify.log`
