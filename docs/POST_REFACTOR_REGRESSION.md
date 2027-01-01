# CARLA 1.0 regression after refactoring

[Chinese version](POST_REFACTOR_REGRESSION_CN.md)

**2026-12-21. Both tests passed.** Two servers recovered 100 short jobs after a server outage and scheduler restart. Three separate Town10HD recordings aligned 7,200 groups with zero skew. Commit `ba680ac`, matching Python API and RTX 4090. [Frozen criteria](#evidence-1) · [Digest](#evidence-2) · [Report](#evidence-3)

## Test plan

Use fresh directories. Retain requests, render settings, logs, reports and failures. Release the GPU after the dual-server run before starting long captures. Never shorten runs, downsample or drop anomalies. Require exit 0 for final capture and verification, `complete` manifests and independent offline acceptance.

- [Original S2 plan](S2_PARALLEL.md). Match SHA-256 by position across 100 snapshots. Keep duplicate YAML as separate jobs. Pair Town01_Opt and Town02_Opt with ClearNoon and HardRainNight, 25 jobs per combination. Isolate processes, user directories and four ports per server. Require cross-server overlap only.
- [Corrected rendering](TOWN10HD_CORRECTED_BATCH.md). Reuse all three YAMLs byte for byte. Start a separate Town10HD_Opt server per route with ClearNoon, Epic offscreen and blocking readback at 64 spp. Each route must deliver 120 s at 20 Hz, 2,400 consecutive frames spanning 119.95 s ±10 µs.

## Town10HD alignment

The 360 simulated seconds took 2 h 23 min 9 s to capture. Require ≥50 m ego travel, checkpoint approach ≤10 m, one background car traveling ≥5 m and four completed crossings per route. All passed. Compare world IDs and timestamps within each segment. Frame numbers can overlap between runs.

| Seed and route | Frames | Ego (m) | Checkpoint (m) | Background cars (m) |
| --- | --- | ---: | ---: | ---: |
| [17 west](#evidence-4) | 8990–11389 | 216.26 | 0.36 | 356.49 / 287.30 |
| [73 east](#evidence-5) | 8148–10547 | 235.22 | 0.18 | 338.34 / 278.45 |
| [131 south](#evidence-6) | 8909–11308 | 196.32 | 0.18 | 411.85 / 278.89 |

- **Timing.** Each span measured 119.95000179 s. Align master and 13 sensor indices, poses, files and snapshots to ≤1 µs. All 93,600 observations decoded in order, with no gaps, extras or duplicates. Across six views, RGB and instance cameras each produced 43,200 images. HSS added 7,200 files. Every fisheye frame was checked. The mean share of projected class boundaries within 3 px of RGB edges ranged from 93.24% to 97.06% by camera and route.
- **Tracks.** Each segment kept 154 unique, class-stable objects (150 vehicles including map labels and four pedestrians). All 1,108,800 positions were finite. Largest step ≈0.2964 m. Five named vehicles and four walkers matched snapshots exactly (vehicle limit 1 cm). Bind two additional vehicles by spawn indices 11 and 85.

### First visible frame

Check six views and eight named targets every frame. Each route must show at least one pedestrian and one vehicle reappearing after ≥3 fully hidden frames. Match the original code on the first geometry-confirmed frame, even if edge pixels appear earlier. No late substitutions. All six pedestrian and three car events passed over 345,600 visibility records. Cells show world frame / code / HSS hits in the box.

| Route | Front pedestrian | Front-left pedestrian | Front-left car |
| --- | --- | --- | --- |
| [17 west](#evidence-7) | 9183 / 2276 / 0 | 9207 / 2276 / 93 | 9213 / 1931 / 398 |
| [73 east](#evidence-8) | 8341 / 2246 / 0 | 8365 / 2246 / 78 | 8371 / 1931 / 412 |
| [131 south](#evidence-9) | 9102 / 2258 / 0 | 9126 / 2258 / 90 | 9132 / 1931 / 446 |

At each front reappearance, `return_02` had zero hits above 18 cm from the box floor. The complete clouds contained 80,907 / 80,935 / 80,890 points, including hits on all three other walkers. After 23 ticks (1.15 s) the target had 10 / 9 / 9 hits. All clouds matched declared sizes (57,310–83,736 points). A zero-hit target can coexist with a complete synchronized scan.

[West](#evidence-10), [east](#evidence-11) and [south](#evidence-12) copies caught all 12 faults. Remove a front fisheye frame, duplicate a rear one, shift HSS by 50 ms or substitute the next world snapshot. [Swapped codes](#evidence-13) failed at car frame 9213 and pedestrian frame 9183. Independent HSS timing also rejected the shift. Original hashes stayed intact. A live [200-group prefix](#evidence-14) was readable yet incomplete.

[Three routes](#evidence-15) · [Batch](#evidence-16) · [410 tests](#evidence-17)

## Dual-server recovery

[Eight preliminary jobs](#evidence-18), two per combination and four per port, passed 80 groups and 160 observations. Exclude them from the full run.

| Fault or check | Expected recovery and observation |
| --- | --- |
| [Server loss](#evidence-19) | After 40 passes, stop the first server group once job 41 loads Town01_Opt on 3670. The recorder waited 120 s for Traffic Manager and exited 1. Zero commits. Keep the failure unpublished. Restart after the recorder exits. |
| Service restart | While 3670 recovered in 132.63 s, 3680 completed jobs 42–53. Only job 41 retried, capturing 10 frames. |
| [Scheduler loss](#evidence-20) | Kill after 60 completions with two jobs active. Resume from the batch directory with `--wait-lock 180`. Jobs 61 and 62 kept process, attempt and directory. Both committed 10 frames. Exit codes were `null`. Accept only after manifest and frame checks. |
| Replay | 100 jobs published from 101 attempts. No new attempts or directories. All 63 original directory inodes and 61 finished manifest hashes remained intact. |

[Frame audit](#evidence-21). All 96 distinct YAMLs matched original, snapshot and recorded hashes by position. Ports 3670/3680 completed 44/56 jobs with 451.03 s overlap and no same-port concurrency. Matched attempts, endpoint, world, map, weather, snapshots and timestamps for 1,000 ticks at 20 Hz. Decoded and rehashed 1,000 files per stream (RGB and rotating 16-channel LiDAR). No mixed frames, omissions or duplicate publication.

[Substitution controls](#evidence-22) replaced 3670 frame 48,581 RGB and LiDAR separately with real 3680 files, keeping names and indices. Both failed the digest check at that frame. This tests post-capture substitution. Runtime provenance relies on instance, world and clocks.

[Resources](#evidence-23). Ready to publication took 615.66 s including recovery. One-second samples peaked at 24,012 of 24,564 MiB across the GPU. Only small RGB/LiDAR jobs ran concurrently. Dual-server six-fisheye capacity remains untested.

## Repeat

At repository root set `CARLA_ROOT` per [AGENTS.md](../AGENTS.md), enable GPU rendering and reserve 3670–3673, 3680–3683 and 3690–3693. Use fresh directories and the original 100-job snapshot. The fault test kills its own first server and scheduler.

```sh
set -e
py=.venv/bin/python
out=$(mktemp -d "$PWD/raw_data/audits/post-refactor-XXXXXXXX")
src=raw_data/audits/s2_20261216/full/batch
for mode in probe parallel; do
    "$py" tests/smoke_parallel_batch.py "$mode" "$src" "$out/$mode" --port 3670
    "$py" tests/validate_parallel_batch.py "$out/$mode"
done
"$py" tools/town10hd_batch.py "$out/town" --port 3690 --reappearance --stage capture
"$py" tools/town10hd_batch.py "$out/town" --port 3690 --reappearance --stage audit
"$py" tools/verify_recording.py "$out/town" --batch --workers 3
"$py" tests/check_reappearance_faults.py "$out"/town/west_avenue/record_*
```

Separate local checks and outputs stay outside Git. [World tracks](#evidence-24) · [Faults](#evidence-25) · [Active jobs](#evidence-26) · [Summary](#evidence-27)

## Local evidence

Paths start at `raw_data/audits/post_refactor_20261221/` on the capture host. Git excludes data and reports.

- <a name="evidence-1"></a>`acceptance.md`
- <a name="evidence-2"></a>`criteria.sha256`
- <a name="evidence-3"></a>`report.json`
- <a name="evidence-4"></a>`world_17.json`
- <a name="evidence-5"></a>`world_73.json`
- <a name="evidence-6"></a>`world_131.json`
- <a name="evidence-7"></a>`town/west_avenue/record_2026_1221_1912/reappearance.json`
- <a name="evidence-8"></a>`town/east_avenue/record_2026_1221_1957/reappearance.json`
- <a name="evidence-9"></a>`town/south_corridor/record_2026_1221_2050/reappearance.json`
- <a name="evidence-10"></a>`negative_17.json`
- <a name="evidence-11"></a>`negative_73.json`
- <a name="evidence-12"></a>`negative_131.json`
- <a name="evidence-13"></a>`west_identity_controls.json`
- <a name="evidence-14"></a>`committed_prefix_17.json`
- <a name="evidence-15"></a>`town/batch_acceptance.json`
- <a name="evidence-16"></a>`town.batch.verify.json`
- <a name="evidence-17"></a>`unit.log`
- <a name="evidence-18"></a>`probe/result.json`
- <a name="evidence-19"></a>`parallel/server_fault.json`
- <a name="evidence-20"></a>`recovery.json`
- <a name="evidence-21"></a>`parallel/verify.log`
- <a name="evidence-22"></a>`parallel/result.json`
- <a name="evidence-23"></a>`parallel/resources.json`
- <a name="evidence-24"></a>`check_world.py`
- <a name="evidence-25"></a>`check_misalignment.py`
- <a name="evidence-26"></a>`check_recovery.py`
- <a name="evidence-27"></a>`summarize.py`
