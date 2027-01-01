# Live CARLA 1.0 regression after refactoring

[Chinese version](POST_REFACTOR_REGRESSION_CN.md)

**Both tests passed on 2026-12-21.** Three 120-second Town10HD recordings covered 7,200 frame groups with zero maximum time offset across six fisheyes, HSS and world tracks. Two instances completed all 100 jobs despite a server outage and scheduler restart. There were no mixed frames, missed captures or duplicate publications. The dual-server run used the S2 short-job workload. Long captures ran separately.

[Criteria saved before capture](#evidence-1) · [Criteria digest](#evidence-2) · [Summary and evidence by check](#evidence-3)

## Acceptance criteria set before capture

Use local commit `ba680ac`, the matching Python API and an RTX 4090. Capture new samples in fresh directories. Finish dual-server testing and release the GPU before starting the long runs. Keep the original requests, render settings, fault logs and acceptance reports locally.

### Dual-server interruption and recovery

- Reuse the 100 snapshots from the [original S2 plan](S2_PARALLEL.md) and check SHA-256 by position. Test 25 jobs per combination of Town01_Opt or Town02_Opt and ClearNoon or HardRainNight. First run two jobs per combination as a preliminary check and exclude these from the final results. Give each CARLA server a separate process, user directory and range of four consecutive ports. Require overlapping captures on different instances and zero concurrent captures on the same instance.
- Once at least 40 jobs finish, wait until the first dedicated instance loads a map and terminate its server process group. The affected job must leave a retryable failure record while the other instance continues working. Restore the original server after its recorder exits. Once at least 60 jobs finish and two jobs are active, forcibly stop the scheduler. Resume from the batch directory alone. Preserve both active jobs' original attempts, processes and directories.
- Publish 100 jobs, 1,000 groups at 20 Hz, 1,000 RGB images and 1,000 point clouds from the 16-channel rotating LiDAR. Only the affected job should retry once, yielding 101 attempts. Match jobs, attempts, ports, world IDs, maps, weather, frame IDs and timestamps. Recompute all provenance hashes and decode each frame. In separate temporary copies, substitute an image and a point cloud from the other instance. Detect both at the affected frame. Require zero mixed frames, same-port overlaps, omissions, selected failed attempts or duplicate publications. Replaying a completed batch must create zero attempts or recording directories. Identical YAML at different positions represents distinct jobs.

### Long Town10HD captures

- Use all three original YAML files from the [corrected rendering baseline](TOWN10HD_CORRECTED_BATCH.md). Run Town10HD_Opt in ClearNoon with Epic offscreen rendering, 64 spp and blocking readback. Use seed 17 westbound, 73 eastbound and 131 southbound. Start a dedicated server for each 120-second segment. At 20 Hz, each segment must contain 2,400 consecutive world frames spanning 119.95 seconds from the first to last timestamp. Allow a cumulative tolerance of 10 µs for single-precision step size. Require 7,200 groups across all segments.
- Each of the six fisheye RGB cameras, six paired instance cameras and HSS must produce 2,400 observations per segment. Decode all 93,600 observations frame by frame. Require agreement among master and sensor indices, poses, file frame IDs and world snapshots. Reject missing, duplicate, out-of-order and extra frames. Limit absolute clock offsets to 1 µs. Check fisheye reprojection on all six views in each frame. Count empty HSS target boxes separately from missing frames.
- Require unique world object IDs within each frame, stable IDs and classes within each segment and finite positions. Check tracks for the ego vehicle, background vehicles and four pedestrians. Named vehicle positions must agree with world snapshots within 1 cm. The ego vehicle must travel at least 50 m and come within 10 m of the checkpoint. At least one background vehicle must travel 5 m. All four pedestrians must reach the other side. Compare world IDs only within a segment.
- Retain the dedicated ray checks, with evidence for six camera positions and eight named targets on every frame in each segment. Each segment must have at least one vehicle and one pedestrian reappear after total occlusion. In every qualifying event, the original instance code must match on the first frame where geometry confirms visibility. Reject missed first frames, incorrect codes and delayed matches.
- Require all capture and verification commands to exit with code 0. Published segments must be `complete` and pass offline verification. Report capture, alignment, trajectories and event checks separately. Preserve evidence of any failures. Keep the full duration, sampling rate and all frames, including anomalies, when assessing the result.

## Town10HD recordings and frame alignment

The three YAML files matched the corrected baseline byte for byte. Each segment used a fresh server. Observations were joined by absolute world frame ID and simulation time within each segment. Frame IDs could overlap between segments. Recording 360 simulated seconds took 2 hours, 23 minutes and 9 seconds. All three segments reached `complete` and passed individual verification and batch replay.

| Seed and route | World frame range | Groups | Ego travel | Closest checkpoint distance | Travel of two background vehicles | Largest track-to-sensor time offset |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [17 westbound](#evidence-4) | 8990–11389 | 2,400 | 216.26 m | 0.36 m | 356.49 / 287.30 m | 0 s |
| [73 eastbound](#evidence-5) | 8148–10547 | 2,400 | 235.22 m | 0.18 m | 338.34 / 278.45 m | 0 s |
| [131 southbound](#evidence-6) | 8909–11308 | 2,400 | 196.32 m | 0.18 m | 411.85 / 278.89 m | 0 s |

- **Frame synchronization.** First and last timestamps differed by 119.95000179 seconds per segment. We compared the master index, indices and poses for 13 streams, actual files and world snapshots. All 43,200 fisheye RGB images, 43,200 paired instance images and 7,200 HSS point clouds decoded without missing, duplicate, extra or out-of-order frames. Every camera position passed fisheye reprojection checks over 2,400 frames. Across segment and camera combinations, the mean fraction of projected class boundaries within 3 pixels of RGB edges ranged from 93.24% to 97.06%.
- **World tracks.** In each segment, 154 objects kept stable IDs and classes, including 150 vehicle labels (including map vehicles) and four pedestrians. Frame checks covered 1,108,800 world labels. Maximum displacement between successive frames was about 0.2964 m. Positions for five named vehicles and four crossing pedestrians matched world snapshots with zero error in meters. Spawn points 11 and 85 from the manifest identified two additional background vehicles. All four pedestrians crossed continuously and reached the opposite side in each segment.
- **First visible frames.** Checks covered 345,600 visibility records across six cameras and eight targets. We observed six pedestrian and three vehicle reappearances after at least three consecutive frames of complete occlusion. Every event matched its original instance code on the first frame where geometry confirmed visibility. The table lists world frame ID / instance code / HSS point count inside the box. More than one camera may see the same target. The check uses the geometric frame even when a few pixels appear earlier.

| Route | Front pedestrian | Front-left pedestrian | Front-left vehicle |
| --- | --- | --- | --- |
| [17 westbound](#evidence-7) | 9183 / 2276 / 0 | 9207 / 2276 / 93 | 9213 / 1931 / 398 |
| [73 eastbound](#evidence-8) | 8341 / 2246 / 0 | 8365 / 2246 / 78 | 8371 / 1931 / 412 |
| [131 southbound](#evidence-9) | 9102 / 2258 / 0 | 9126 / 2258 / 90 | 9132 / 1931 / 446 |

**In-box returns and whole-frame integrity.** At all three front-view pedestrian reappearances, the `return_02` box contained zero valid points. The dedicated check counts points inside the world bounding box for that frame and more than 18 cm above its base. The full clouds contained 80,907, 80,935 and 80,890 points westbound, eastbound and southbound respectively. All three other pedestrian boxes contained returns. In-box returns for the target resumed 23 ticks later (about 1.15 seconds), with 10, 9 and 9 points respectively. Across 7,200 HSS files, point counts ranged from 57,310 to 83,736. All file lengths agreed with their declared counts. The cameras and HSS share a sampling clock but can see different parts of the scene.

**Negative controls.** For copies of each [westbound](#evidence-10), [eastbound](#evidence-11) and [southbound](#evidence-12) run, we removed a front fisheye frame, duplicated a rear fisheye frame, shifted HSS time by 50 ms and replaced a world file with the next frame under the same name. The verifier detected all 12 faults. In a [westbound copy](#evidence-13), we also swapped same-class vehicle and pedestrian instance codes in frames 9213 and 9183 respectively. Both errors were caught on the first frame of the corresponding reappearance. An independent HSS clock check also rejected the 50 ms offset. Original file hashes matched before and after the tests. During the westbound capture, the [first 200 groups](#evidence-14) were readable but the verifier correctly treated the running recording as incomplete.

[Checks for all three segments](#evidence-15) · [Batch verification](#evidence-16) · [410 unit tests](#evidence-17)

## Dual-server capture and recovery

The [eight-job preliminary test](#evidence-18) completed four jobs on each port. All 80 frame groups and 160 observations passed. The results below count only the subsequent 100-job run in an empty directory.

| Milestone | Evidence |
| --- | --- |
| Live server outage | Once 40 jobs passed, job 41 loaded Town01_Opt on port 3670. After server termination, the recorder waited 120 seconds for Traffic Manager, exited with code 1 and committed zero frames. The failed attempt remained in its original directory and outside the publication manifest. |
| Server recovery | The replacement server became ready 132.63 seconds after fault injection. Port 3680 completed jobs 42–53 during the outage. After port 3670 recovered, the second attempt at job 41 captured all 10 frames. |
| Scheduler recovery | We forcibly stopped the scheduler after 60 jobs completed. Resume used only the batch directory and `--wait-lock 180`. Jobs 61 and 62 retained their original processes and directories and committed 10 frames each. The original scheduler could not collect their exit codes, which remained `null`. The new scheduler accepted both jobs after checking complete manifests and verifying every frame. |
| Replay after completion | All 63 recording directories present before interruption kept their inodes. The 61 finished attempts retained their manifest hashes. The scheduler published 100 jobs from 101 attempts, with only job 41 retried. Replaying the completed batch added no attempts or recording directories. |

The original plan contained 96 distinct YAML files. We compared hashes for each original request, snapshot and actual recording by job number, preserving repeated configurations as distinct jobs. Port 3670 completed 44 jobs and port 3680 completed 56. Successful jobs across ports overlapped by 451.03 seconds. No attempts overlapped on the same port. Across the 100 jobs, checks covered 1,000 tick log entries, world snapshots, provenance tables and 2,000 sensor files. No mixed frames, missed captures or duplicate publications were found.

**Negative controls.** In temporary copies of frame 48,581 from port 3670, we separately replaced the RGB and point cloud files with real files from port 3680. We retained the target filenames and indices. Both tests failed at that frame because the provenance hashes differed. This check detects replacement after archiving. During capture, the instance, world ID, snapshot, frame ID and sensor clock constrain provenance.

**Operating limits.** From server readiness to publication, the run took 615.66 seconds including failure and recovery. At one sample per second, peak GPU memory across the card reached 24,012 MiB out of 24,564 MiB. The two instances handled only small RGB and rotating LiDAR requests. The long runs with six fisheyes and HSS ran separately. This experiment did not measure dual-server capacity for six fisheyes.

[Failure record](#evidence-19) · [Recovery reconciliation](#evidence-20) · [Frame verification](#evidence-21) · [Published results and negative controls](#evidence-22) · [Resource samples](#evidence-23)

## Repeat the tests

From the repository root, set `CARLA_ROOT` according to [AGENTS.md](../AGENTS.md) and leave GPU rendering enabled. Ensure ports 3670–3673, 3680–3683 and 3690–3693 are free. The dual-instance test forcibly stops its own first server and scheduler. Use a fresh directory for each run. The original 100-job snapshot directory must already exist.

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

These commands cover standard capture, fault injection, recovery reconciliation, segment-level occlusion checks and full batch decoding. Additional checks ran separately in the local acceptance directory. Scripts and outputs remain available for [all world object tracks](#evidence-24), [mismatch injection](#evidence-25), [active job reconciliation](#evidence-26) and the [overall regression summary](#evidence-27). Recordings and local audit files stay outside Git.

## Local evidence

Paths are relative to the repository root on the capture machine. Git excludes recordings and generated reports.

- <a name="evidence-1"></a>Criteria saved before capture — `raw_data/audits/post_refactor_20261221/acceptance.md`
- <a name="evidence-2"></a>Criteria digest — `raw_data/audits/post_refactor_20261221/criteria.sha256`
- <a name="evidence-3"></a>Summary and evidence by check — `raw_data/audits/post_refactor_20261221/report.json`
- <a name="evidence-4"></a>17 westbound — `raw_data/audits/post_refactor_20261221/world_17.json`
- <a name="evidence-5"></a>73 eastbound — `raw_data/audits/post_refactor_20261221/world_73.json`
- <a name="evidence-6"></a>131 southbound — `raw_data/audits/post_refactor_20261221/world_131.json`
- <a name="evidence-7"></a>17 westbound — `raw_data/audits/post_refactor_20261221/town/west_avenue/record_2026_1221_1912/reappearance.json`
- <a name="evidence-8"></a>73 eastbound — `raw_data/audits/post_refactor_20261221/town/east_avenue/record_2026_1221_1957/reappearance.json`
- <a name="evidence-9"></a>131 southbound — `raw_data/audits/post_refactor_20261221/town/south_corridor/record_2026_1221_2050/reappearance.json`
- <a name="evidence-10"></a>westbound — `raw_data/audits/post_refactor_20261221/negative_17.json`
- <a name="evidence-11"></a>eastbound — `raw_data/audits/post_refactor_20261221/negative_73.json`
- <a name="evidence-12"></a>southbound — `raw_data/audits/post_refactor_20261221/negative_131.json`
- <a name="evidence-13"></a>westbound copy — `raw_data/audits/post_refactor_20261221/west_identity_controls.json`
- <a name="evidence-14"></a>first 200 groups — `raw_data/audits/post_refactor_20261221/committed_prefix_17.json`
- <a name="evidence-15"></a>Checks for all three segments — `raw_data/audits/post_refactor_20261221/town/batch_acceptance.json`
- <a name="evidence-16"></a>Batch verification — `raw_data/audits/post_refactor_20261221/town.batch.verify.json`
- <a name="evidence-17"></a>410 unit tests — `raw_data/audits/post_refactor_20261221/unit.log`
- <a name="evidence-18"></a>eight-job preliminary test — `raw_data/audits/post_refactor_20261221/probe/result.json`
- <a name="evidence-19"></a>Failure record — `raw_data/audits/post_refactor_20261221/parallel/server_fault.json`
- <a name="evidence-20"></a>Recovery reconciliation — `raw_data/audits/post_refactor_20261221/recovery.json`
- <a name="evidence-21"></a>Frame verification — `raw_data/audits/post_refactor_20261221/parallel/verify.log`
- <a name="evidence-22"></a>Published results and negative controls — `raw_data/audits/post_refactor_20261221/parallel/result.json`
- <a name="evidence-23"></a>Resource samples — `raw_data/audits/post_refactor_20261221/parallel/resources.json`
- <a name="evidence-24"></a>all world object tracks — `raw_data/audits/post_refactor_20261221/check_world.py`
- <a name="evidence-25"></a>mismatch injection — `raw_data/audits/post_refactor_20261221/check_misalignment.py`
- <a name="evidence-26"></a>active job reconciliation — `raw_data/audits/post_refactor_20261221/check_recovery.py`
- <a name="evidence-27"></a>overall regression summary — `raw_data/audits/post_refactor_20261221/summarize.py`
