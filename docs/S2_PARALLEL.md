# S2 · Parallel capture on one host

[Chinese version](S2_PARALLEL_CN.md)

## Usage

From the repository root on Linux, reserve ports 3670–3673 and 3680–3683. Allow enough GPU memory for two servers. This [example](examples/batch_demo.sh) runs the [two short S2 jobs](S2_BATCH.md#run-and-resume) on separate managed servers and checks the published results offline.

```sh
bash docs/examples/batch_demo.sh parallel
```

Each invocation creates a new directory under `raw_data/`. Copy the printed commands to check progress (`--status`), resume this batch (`--wait-lock 180`) or recheck `batch/batch_acceptance.json` (`--batch`).

Append `--external` to use [persistent Epic offscreen servers](../AGENTS.md) instead. Use separate user directories with `-carla-rpc-port=3670` and `-carla-rpc-port=3680` respectively. Only one client may tick each world.

- `--ports` requires at least two RPC endpoints. Reserve four ports each for RPC, streaming, secondary traffic and Traffic Manager (RPC + 3, versus 8000 for external serial runs). Here use 3670–3673 and 3680–3683. Same-user batch locks reject conflicts on this host. Resume requires the original pool and order.
- `--launch-server` starts and stops a dedicated server per attempt. Otherwise you manage external servers. The scheduler dispatches to idle instances, one attempt each. `--start-interval` staggers map loads in seconds. Disk checks include all active jobs plus the next.
- Skip unreachable servers. After transient errors, favor healthy instances during cooldown. With no reachable servers or active attempts, pause without spending pending retries. Wait for old recorders to exit before restarting on the same port.
- Resume only after scheduler exit. Surviving recorders hold locks. Resume restores settings from the plan or initialization journal, waits for locks and rechecks finished takes. Stop on invalid completed data. Preserve failed attempts separately. Only full success publishes `batch_acceptance.json` in input order.

## Detect mixed frames

1. Bind plan hash, job ID and attempt number to the output directory, host and RPC/TM ports. Check actual map, weather, world ID and TM port before capture. Check snapshot world and frame each tick. Independent worlds may share frame numbers.
2. After writes, `frame_sources.csv` records instance, time and SHA-256 for each sensor file and world snapshot. Checkpoint it with the indexes. Recompute hashes and verify calibration, poses, timestamps and decoded payloads. Digests detect only changes after writing. Check aggregate GNSS and IMU row by row. Older serial archives need no source table.

## Repeat the comparison

On a single GPU with `nvidia-smi`, also free port 8000. This is a long fault test. The parallel stage kills only its own first server group and scheduler.

```sh
bash docs/examples/parallel_checks.sh compare
```

The [script](examples/parallel_checks.sh) freezes 100 S2 requests locally, then runs and validates a serial control, eight-job probe and parallel replay in sequence. Find `parallel/comparison.json` in the new output directory. To reuse the [100-job acceptance plan](S2_BATCH.md#live-acceptance--2026-12-16), append `raw_data/s2-check/batch`.

Both runs use current code by default. For the historical serial baseline, supply a trusted local checkout of pre-squash commit `5a1e505` after the batch path if available. Only the serial control uses this checkout via `--code-root`.

## Live comparison · 2026-12-18

CARLA 1.0 with identical Epic visibility fixes. Cross Town01_Opt and Town02_Opt with ClearNoon and HardRainNight, 25 jobs each (96 unique hashes). Verify ordered YAML hashes, plan, state, actual directories, ports, seeds, scene and publication. One ego, front RGB and rotating 16-channel LiDAR, 10 ticks at 20 Hz per job.

| Parallel fault test | Observed recovery |
| --- | --- |
| [Probe](#evidence-1) | Four jobs per server, 80 groups and 160 observations passed. Swapping another instance's image or cloud in a copy failed at 49,125 with filenames and indexes intact. |
| [Server loss](#evidence-2) | After 40 passes, killed 3670 as job 41 connected to TM in Town01_Opt. Timeout at 120 s, exit 1, zero commits. Ready again after 131.91 s. Port 3680 completed jobs 42–53 and retried 41 successfully. |
| [Scheduler SIGKILL](#evidence-3) | After 60 passes, [resumed](#evidence-4) with only the directory and `--wait-lock 180`. Jobs 61–62 kept PIDs 2563507 and 2563634, 10 verified frames each, `recovered=true` and `null` exit codes. |

[Serial](#evidence-5) and [parallel](#evidence-6) each passed 100 jobs. Parallel made 101 attempts, retrying only job 41. Ports 3670 and 3680 [published](#evidence-8) 44 and 56 jobs. Successful attempts overlapped for 463.12 s across ports and never on the same port. Restart retained 63 directory inodes and 61 finished manifest hashes. Replay created no extra attempts or recordings.

[Verification](#evidence-9) matched 1,000 timestamped groups to world snapshots, RGB and clouds (2,000 observations) with no mixing, omissions or duplicates. Replacing the image or cloud at frame 50,008 from 3670 with data from 3680 failed both digest checks. Preview, labels and sensor checks saw only accepted jobs.

### Capacity on one RTX 4090

[Measure](#evidence-7) from submission with servers ready to publication, including faults and recovery. Exclude final replay and extra offline checks. Sample every second across servers, scheduler and surviving recorders, excluding test scripts. RSS sums resident memory, PSS apportions shared pages. Whole-card `nvidia-smi` readings include desktop use.

| Metric | One server | Two servers |
| --- | ---: | ---: |
| First / final passes | 100 / 100 | 99 / 100 |
| Full batch (s) | 1,051.76 | 625.61 |
| Jobs/h | 342.28 | 575.44 |
| Groups/h | 3,422.83 | 5,754.38 |
| First 40 jobs (s) | 424.41 | 218.96 |
| First 40 jobs/h | 339.29 | 657.65 |
| RSS mean / peak (GiB) | 5.17 / 7.36 | 8.53 / 13.52 |
| PSS mean / peak (GiB) | 4.94 / 7.21 | 8.02 / 13.23 |
| GPU mean / peak (GiB) | 10.51 / 13.22 | 17.99 / 22.22 |
| Samples | 1,052 | 626 |

**Limit this workload to two servers, with 4 s between starts.** Peak use was 22,755 of 24,564 MiB (92.6%), leaving 1,809 MiB. Throughput rose 1.94× over the fault-free first 40 jobs and 1.68× overall, saving 426.15 s. Remeasure six fisheyes, HSS or larger maps. TM inherits the 120 s render timeout, delaying port reuse. Evaluate its connection timeout separately.

## Local evidence

Relative to `raw_data/audits/s2_parallel_20261218/` on the capture host. Git excludes these files.

- <a name="evidence-1"></a>Probe — `probe/result.json`
- <a name="evidence-2"></a>Server loss — `parallel/server_fault.json`
- <a name="evidence-3"></a>Interruption — `parallel/interrupted_state.json`
- <a name="evidence-4"></a>Resume — `parallel/resume.command.json`
- <a name="evidence-5"></a>Serial — `single/result.json`
- <a name="evidence-6"></a>Parallel — `parallel/result.json`
- <a name="evidence-7"></a>Capacity — `parallel/comparison.json`
- <a name="evidence-8"></a>Publication — `parallel/batch/batch_acceptance.json`
- <a name="evidence-9"></a>Verification — `parallel/verify.log`
