# CARLA 1.0 first-release review

[Chinese version](P0_FUNCTIONAL_REVIEW_CN.md)

**2026-12-26. Capture, decoding, scheduling and tools passed. An extra V2X assertion failed.** Against `f4b0262`, prioritize reproducible blockers, data loss, silent mismatches, false passes and missed or duplicate jobs. Keep failure cases and tests. Track enhancements in [TODO](../TODO.md).

Live build `82aad74`. Only offline tools, labels and tests changed in `fb59410`. [Frozen criteria and hashes](#evidence-1) · [Additional inputs](#evidence-2) · [471 passing unit tests](#evidence-3)

## Changes

- Validate background counts for every request. Abort on shortfall or failed custom V2X send. Sensorless roadside units acknowledge frames. Reject reserved world names and derived `*_raw_file` collisions. Recheck duplicate index columns.
- Town02_Opt has 101 spawn points. `kitti` and `bev` now request 10 background vehicles instead of 200. For `v2x_test`, roadside Y is −180 m in right-handed YAML and +180 m in CARLA.
- Verify fixed sites and radar, IMU, GNSS, CAM and custom V2X mounts. A [stale radar pose](#evidence-4) once passed. Now [six controls](#evidence-5) fail.
- [Serial recovery](S2_BATCH.md#run-and-resume) probes external RPC before spending an attempt. Offline servers pause dispatch.
- JSON conversion preserves inline actors, sensors and timing. Reject missing references, invalid inputs and overwrites. Use fresh split files.

Check conversion and split generation offline with temporary inputs.

```sh
uv run -m unittest tests.test_config_convert tests.test_tool_inputs
```

For your own capture JSONs in `requests/`, use `uv run tools/config_convert.py requests/ --batch -o raw_data/converted/`. To write frame numbers 15, 18, 21 and 24 to a new KITTI split, run the following once.

```sh
mkdir -p raw_data
uv run tools/data_generate_imageset.py raw_data/split.txt 15 25 --step 3
```

KITTI and YOLO warn and skip unpaired views in automatic mode. Explicit invalid views fail. Fixes cover radar and empty previews, headless DVS, image I/O exits and profile listing errors. Viewer exit preserves the world. Maps change only on request.

## Live gates and results

Validate original YAML on dedicated servers. Require complete manifests, independent frame decoding, agreement with configuration, indices, world poses and clocks, and server cleanup. Never fill gaps from adjacent frames.

| Run | Result |
| --- | --- |
| [Town01_Opt](#evidence-6) | Two 3-frame captures restored asynchronous ticking. Viewer interruption preserved world ID. |
| [Town02_Opt](#evidence-7) | Frames 10049–10068, 17 types, 20 streams, 400 observations, zero skew. [Replay matched](#evidence-8). |
| [Town10HD_Opt](#evidence-9) | Seed 17, frames 8958–9017. Six RGB/distance/instance triplets plus HSS, 19 streams, 1,140 observations, zero skew. [360 images](#evidence-10) matched all 110,592,000 float32 values by digest, saving 56.08% over NPY. |
| [Corrupted copies](#evidence-11) | Removing fisheye, HSS or world data, replacing a radar pose without changing time or substituting adjacent distance data all exited 1 at 10057. Last pass 10056. |
| [Profiles](#evidence-12) | Three frames each. Both revised profiles spawned 10/10. [Default manifest](#evidence-13) identified 6 actors, 7 streams and 21 observations. Empty station passed. Spawning 0/1 and sending 145 bytes each exited 1 with zero commits. |
| [Serial](#evidence-14) | Town01_Opt and Town02_Opt × ClearNoon and HardRainNight, 2 jobs per cell. Four YAMLs, 8 jobs, 9 attempts, 7/8 then 8/8. [Verified](#evidence-15) 80 groups and 160 observations, no gaps, duplicates or overlap. |

[Offline start](#evidence-16) spent no attempts. Job 3 timed out on RGB frame four, retaining three unpublished groups. After killing the scheduler during job 6 and moving inputs, snapshots recovered the completed child. Replay added no attempts or captures. Automation covered parallel restart and isolation.

[Geometry](RT_LENS.md) passed per-frame sample and median limits. Zero sky mismatches, worst median edge distance 1 px. Forward HSS had ≥27,228 samples per frame and worst median absolute error 6.76 cm. Pooled median 4.56 cm, P95 10.08 m. Investigate visibility and surfaces before assuming pointwise agreement.

## Extra V2X assertion failed

[Standard `v2x_test`](#evidence-17) passed, 15 observations over 3 frames including 9 receiver records. All six directed links delivered messages, but we received 14 messages. Exactly one per link per frame would yield 18. The original `profiles/report.json` retains `passed=false`.

Check [events](SENSOR_LIDAR_NAV_V2X.md) by time, station, actor, count and index. Each 20-frame control logged 60 receiver records. [Counts](#evidence-18) across 120 link frames were 116 urban (12 empty, 8 extra) and 120 without fading (4 empty, 4 extra). Without sequence numbers, loss, delay and duplication remain ambiguous. Keep all events without filling or deduplication.

## Tools and archives

- [23 commands](#evidence-19) passed `--help`. [13 profiles](#evidence-20). [JSON round trip](#evidence-21) retained 3 actors, 20 streams and 20 steps at stride 1. Radar XYZ matched for 1,857 points over 20 frames. [DVS](#evidence-22) counted 1,639,161 events. [Preview](#evidence-23) decoded all 72 frames. No manual desktop test.
- [KITTI](#evidence-24) decoded six labeled images from two cars. Selecting a roadside unit without LiDAR exited 1. No new YOLO positives. Archived [day](#evidence-25) and [night](#evidence-26) lights yielded 432 correctly classified boxes.
- Replayed [NPY](#evidence-27), 1,140 observations, [three 120 s routes](#evidence-28), 7,200 groups and 93,600 observations, and [100 dual-server jobs](#evidence-29), 1,000 groups and 2,000 files. [Release candidates](../TODO.md) still need fresh long and stress runs.

## Repeat

[Set up](../AGENTS.md) a ray-tracing GPU and free ports 3760–3763, 3770–3773, 3780–3783 and 8000. Run from the repository root.

```sh
bash docs/examples/p0.sh
```

The [script](examples/p0.sh) runs unit tests, then records and independently verifies all sensors, Town10HD RT storage and eight queued jobs in sequence. The new directory printed under `raw_data/` contains `all/`, `town10/` and `queue/`. Faults affect only test-owned jobs and processes.

## Local evidence

Paths start at `raw_data/audits/p0_functional_20261226-VCiIpDnM/` on the capture host. Git excludes data and reports.

- <a name="evidence-1"></a>`frozen.sha256`
- <a name="evidence-2"></a>`profiles/inputs.sha256`
- <a name="evidence-3"></a>`unit-final.log`
- <a name="evidence-4"></a>`parse/before.json`
- <a name="evidence-5"></a>`parse/controls.json`
- <a name="evidence-6"></a>`profiles/basic.log`
- <a name="evidence-7"></a>`all/report.json`
- <a name="evidence-8"></a>`all/replay.json`
- <a name="evidence-9"></a>`town10/report.json`
- <a name="evidence-10"></a>`town10/checks.json`
- <a name="evidence-11"></a>`offline.json`
- <a name="evidence-12"></a>`profiles/report.json`
- <a name="evidence-13"></a>`profiles/manifest.log`
- <a name="evidence-14"></a>`queue/result.json`
- <a name="evidence-15"></a>`queue/again.json`
- <a name="evidence-16"></a>`queue/offline_state.json`
- <a name="evidence-17"></a>`profiles/v2x_test-verify.log`
- <a name="evidence-18"></a>`radio/messages.json`
- <a name="evidence-19"></a>`help-final.tsv`
- <a name="evidence-20"></a>`config_list.log`
- <a name="evidence-21"></a>`final-tools/roundtrip.yaml`
- <a name="evidence-22"></a>`dvs.log`
- <a name="evidence-23"></a>`preview.json`
- <a name="evidence-24"></a>`final-tools/kitti.log`
- <a name="evidence-25"></a>`final-tools/day/acceptance.json`
- <a name="evidence-26"></a>`final-tools/night/acceptance.json`
- <a name="evidence-27"></a>`npy.json`
- <a name="evidence-28"></a>`town-history.json`
- <a name="evidence-29"></a>`parallel-history.json`
