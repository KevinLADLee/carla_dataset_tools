# CARLA 1.0 first release functional review

[Chinese version](P0_FUNCTIONAL_REVIEW_CN.md)

## Acceptance criteria agreed before the fixes

The review used `f4b0262` as its baseline and covered the CARLA 1.0 features the project promised to support. We prioritized reproducible issues that blocked normal operation, corrupted or dropped data, silently mismatched observations, passed invalid data, or caused missed captures or duplicate publications after failure. We tracked new formats, performance, usability and architectural proposals in [TODO](../TODO.md). Each fix retains a failure reproduction and regression case.

| Area | Pass criteria |
| --- | --- |
| Capture | Validate the original YAML and record on a dedicated 1.0 server. The Town02_Opt smoke test must cover 17 types, 20 streams and 400 observations in 20 frames. Town10HD must cover six fisheye RGB, distance and instance triplets plus HSS, producing 19 streams and 1,140 observations in 60 frames. Require complete manifests and frame-by-frame agreement with world tracks, timestamps, indices and configuration. Run the existing acceptance scripts and release the servers on exit. |
| Decoding | Independently verify the all-sensor and 19-stream runs offline. Check stream counts and frame IDs. Compare each of 360 decoded distance images against its original float32 digest. Retain the geometric tolerances and support for legacy NPY distance images. Inject missing and misaligned frames in separate copies. Detect each fault without substituting an adjacent frame. |
| Scheduling | Cover two maps and two weather presets with at least two YAML requests per combination. Inject a sensor timeout, interrupt the scheduler, move the original configurations away, resume and replay. Check each planned job for exactly one publication, complete groups, provenance and decoded counts. Exclude unfinished attempts and ensure replay makes no new recordings. Exercise parallel isolation and restart paths in automated tests. |
| Tools | Inventory public commands in `tools` and check dependencies, arguments and input formats. Run configuration generation and validation, single-run and batch verification, and preview generation. Decode every video frame. Check valid inputs and failure exits for affected commands. Test graphical tools with offscreen data and identify interactions without manual coverage. |

Require the full offline test suite to pass. Retain the code revision, configuration digests, exit codes and reports for live runs. Keep this P0 review separate from the long recordings and 100-job stress regression required before release. Run locally.

## Findings on 2026-12-26

All four acceptance areas passed. An additional V2X check requiring exactly one message per link per frame failed, as detailed below. Capture, decoding, batch scheduling and tools were reviewed in parallel. Live tests used the clean commit `82aad74`. Subsequent commit `fb59410` changed only offline tools, labeling and their tests. Local evidence includes the [original criteria and input hashes](#evidence-1), [additional configuration hashes](#evidence-2) and [final log of 471 unit tests](#evidence-3).

### Fixes affecting users

- Capture now checks background spawn counts consistently for YAML, profiles and in-memory requests. Too few vehicles or a failed custom V2X send stops recording. Roadside units without sensors still acknowledge world frames. Preflight rejects reserved world names and collisions in derived `*_raw_file` columns. Index construction checks for duplicate columns again.
- Town02_Opt has only 101 spawn points. The bundled `kitti` and `bev` profiles now request 10 background vehicles as their original comments intended, down from the infeasible 200. The corrected `v2x_test` roadside Y coordinate is −180 m in right-handed YAML and +180 m in CARLA world coordinates.
- Verification now checks the actual mount poses of radar, IMU, GNSS, CAM and custom V2X sensors and the coordinates of fixed roadside units. Previously, [a radar pose copied from the preceding frame escaped detection](#evidence-4). The fix rejects [all six negative controls](#evidence-5).
- The serial scheduler probes the RPC port before connecting to an external server. It pauses while the server is offline, preserving the attempt budget. See [recovery instructions](S2_BATCH.md#run-and-resume).
- JSON-to-YAML conversion retains inline actors, sensors, world step count and frame step. It rejects missing references and invalid inputs and preserves existing files. Use `python tools/config_convert.py requests/ --batch -o converted/` for batch conversion. Generate split lists in a new file with a command such as `python tools/data_generate_imageset.py NEW.txt 15 25 --step 3`.
- KITTI and YOLO warn and skip views without paired sensors during automatic discovery. Explicitly requesting an unsuitable view fails. Fixes cover radar preview, empty frames, headless DVS statistics, image I/O exit codes and configuration listing errors. Exiting the debug viewer leaves the world loaded. Map tools switch maps only on explicit request.

### New CARLA 1.0 captures and negative controls

| Workload | Verification result |
| --- | --- |
| [Town01_Opt basic run](#evidence-6) | Two 3-frame runs used the same server. Asynchronous ticking resumed after each exit. Interrupting the debug viewer left the world ID unchanged. |
| [Town02_Opt all sensors](#evidence-7) | Frames 10049–10068 covered 17 supported types, 20 streams and 400 observations with a maximum time offset of 0. The [independent replay](#evidence-8) agreed. |
| [Town10HD_Opt, 19 streams](#evidence-9) | Seed 17, frames 8958–9017. Six views of RGB, distance and instance data plus HSS yielded 1,140 observations aligned with world tracks. Maximum time offset was 0. The original and decoded digests matched for 110,592,000 float32 values across [360 distance images](#evidence-10). Storage fell by 56.08% relative to NPY. |
| [Corrupted copies](#evidence-11) | Separate tests removed a fisheye image, an HSS file or a world snapshot, substituted a radar pose while preserving its clock, or replaced a distance image with an adjacent frame under the original filename. All five exited with code 1 at frame 10057. The last verified frame was 10056. |
| [Short profile runs](#evidence-12) | Each run saved 3 frames. Both `kitti` and `bev` spawned 10/10 background vehicles. The `default` run identified 6 actors, 7 streams and 21 observations from the [manifest alone](#evidence-13). A roadside unit without sensors passed. A forced 0/1 background spawn and an oversized 145-byte V2X message both returned 1 with 0 committed groups. See the extra V2X assertion below. |
| [Serial recovery](#evidence-14) | Town01_Opt and Town02_Opt each used ClearNoon and HardRainNight with 2 jobs per combination. The batch used 4 distinct YAML files, 8 jobs and 9 attempts. Completion rose from 7/8 to 8/8. [Independent batch verification](#evidence-15) checked 80 groups and 160 observations. No missed captures, duplicate publications or overlapping attempts occurred. |

[Starting offline](#evidence-16) consumed no attempts. In job 3, RGB timed out on the fourth frame. The failed attempt retained 3 groups without publishing them. The scheduler was forcibly stopped during job 6. After the source YAML files were moved, recovery used the snapshots and accepted the finished child process's result. Replaying again produced 0 new attempts or recordings.

[Ray-traced geometry checks](RT_LENS.md) use sample counts and medians per frame. Sky mismatches totaled 0 and the worst median edge distance was 1 pixel. Forward HSS had at least 27,228 samples per frame and a worst frame median absolute error of 6.76 cm. The pooled median was 4.56 cm and P95 reached 10.08 m. High-percentile errors need analysis by visibility and surface type. These results cannot guarantee agreement at every projected point.

### Additional V2X check that failed

The `v2x_test` profile [passed standard verification](#evidence-17) with 15 observations in 3 frames, including 9 receiver-frame records. All six directed links received messages. The extra assertion expected exactly one message per link per frame, or 18 messages, but only 14 arrived. The original `profiles/report.json` therefore retains `passed=false`.

Two further 20-frame controls used [event reception semantics](SENSOR_LIDAR_NAV_V2X.md). We checked reception time, station ID, actor, message count and index for every frame. Both configurations saved 60 receiver-frame records each. [Per-link statistics](#evidence-18) show 116 messages on the urban channel, with 12 empty slots among 120 link-frame pairs and 8 extra messages from the same sender in the same frame. With fading disabled, 120 messages arrived, with 4 empty slots and 4 extra messages. Without sender sequence numbers, late, duplicate and missing messages cannot be distinguished. Keep every raw event without filling gaps or removing duplicates.

### Tools and previous recordings

- All [23 commands](#evidence-19) returned successfully with `--help`. The [profile list](#evidence-20) covered 13 bundled profiles. The all-sensor [JSON round trip](#evidence-21) retained 3 actors, 20 streams, 20 steps and a frame step of 1. Radar XYZ coordinates matched for 1,857 points in 20 frames. [DVS](#evidence-22) counted 1,639,161 events. [All 72 preview frames decoded](#evidence-23). Desktop interaction was not tested manually.
- The new [KITTI run](#evidence-24) exported and read back 6 labeled images for two vehicles. Selecting a roadside unit without LiDAR returned 1. This run had no positive YOLO samples. Re-exporting previous two-light [daytime](#evidence-25) and [nighttime](#evidence-26) recordings produced 432 boxes with 0 classification errors.
- Offline checks covered 1,140 observations from a legacy [NPY distance run](#evidence-27), 7,200 frame groups and 93,600 observations from [three 120-second routes](#evidence-28), and 1,000 groups and 2,000 source files from [100 jobs on two instances](#evidence-29). The release candidate still requires fresh long runs and stress tests. See [TODO](../TODO.md).

### Repeat the core checks

Follow the [development workflow](../AGENTS.md) to set up the environment. Run the commands in order from the repository root. Reserve four consecutive ports starting at each specified server port and keep port 8000 free for Traffic Manager. Restrict fault injection to servers and new directories created by the test scripts.

```sh
set -e
out="raw_data/p0-$(date +%Y%m%d-%H%M%S)"
python -m unittest discover -s tests
python tests/smoke_all_sensors.py --output "$out/all" --port 3760
python tests/smoke_all_sensors.py --verify-only "$out"/all/record_*
python tests/smoke_rt_storage.py "$out/town10" --port 3770
python tools/verify_recording.py "$out"/town10/takes/record_*
python tests/smoke_capture_batch.py "$out/queue" --per-cell 2 --port 3780
python tools/verify_recording.py "$out/queue/batch" --batch --workers 2
```

## Local evidence

Paths are relative to the repository root on the capture machine. Git excludes recordings and generated reports.

- <a name="evidence-1"></a>original criteria and input hashes — `raw_data/audits/p0_functional_20261226-VCiIpDnM/frozen.sha256`
- <a name="evidence-2"></a>additional configuration hashes — `raw_data/audits/p0_functional_20261226-VCiIpDnM/profiles/inputs.sha256`
- <a name="evidence-3"></a>final log of 471 unit tests — `raw_data/audits/p0_functional_20261226-VCiIpDnM/unit-final.log`
- <a name="evidence-4"></a>a radar pose copied from the preceding frame escaped detection — `raw_data/audits/p0_functional_20261226-VCiIpDnM/parse/before.json`
- <a name="evidence-5"></a>all six negative controls — `raw_data/audits/p0_functional_20261226-VCiIpDnM/parse/controls.json`
- <a name="evidence-6"></a>Town01_Opt basic run — `raw_data/audits/p0_functional_20261226-VCiIpDnM/profiles/basic.log`
- <a name="evidence-7"></a>Town02_Opt all sensors — `raw_data/audits/p0_functional_20261226-VCiIpDnM/all/report.json`
- <a name="evidence-8"></a>independent replay — `raw_data/audits/p0_functional_20261226-VCiIpDnM/all/replay.json`
- <a name="evidence-9"></a>Town10HD_Opt, 19 streams — `raw_data/audits/p0_functional_20261226-VCiIpDnM/town10/report.json`
- <a name="evidence-10"></a>360 distance images — `raw_data/audits/p0_functional_20261226-VCiIpDnM/town10/checks.json`
- <a name="evidence-11"></a>Corrupted copies — `raw_data/audits/p0_functional_20261226-VCiIpDnM/offline.json`
- <a name="evidence-12"></a>Short profile runs — `raw_data/audits/p0_functional_20261226-VCiIpDnM/profiles/report.json`
- <a name="evidence-13"></a>manifest alone — `raw_data/audits/p0_functional_20261226-VCiIpDnM/profiles/manifest.log`
- <a name="evidence-14"></a>Serial recovery — `raw_data/audits/p0_functional_20261226-VCiIpDnM/queue/result.json`
- <a name="evidence-15"></a>Independent batch verification — `raw_data/audits/p0_functional_20261226-VCiIpDnM/queue/again.json`
- <a name="evidence-16"></a>Starting offline — `raw_data/audits/p0_functional_20261226-VCiIpDnM/queue/offline_state.json`
- <a name="evidence-17"></a>passed standard verification — `raw_data/audits/p0_functional_20261226-VCiIpDnM/profiles/v2x_test-verify.log`
- <a name="evidence-18"></a>Per-link statistics — `raw_data/audits/p0_functional_20261226-VCiIpDnM/radio/messages.json`
- <a name="evidence-19"></a>23 commands — `raw_data/audits/p0_functional_20261226-VCiIpDnM/help-final.tsv`
- <a name="evidence-20"></a>profile list — `raw_data/audits/p0_functional_20261226-VCiIpDnM/config_list.log`
- <a name="evidence-21"></a>JSON round trip — `raw_data/audits/p0_functional_20261226-VCiIpDnM/final-tools/roundtrip.yaml`
- <a name="evidence-22"></a>DVS — `raw_data/audits/p0_functional_20261226-VCiIpDnM/dvs.log`
- <a name="evidence-23"></a>All 72 preview frames decoded — `raw_data/audits/p0_functional_20261226-VCiIpDnM/preview.json`
- <a name="evidence-24"></a>KITTI run — `raw_data/audits/p0_functional_20261226-VCiIpDnM/final-tools/kitti.log`
- <a name="evidence-25"></a>daytime — `raw_data/audits/p0_functional_20261226-VCiIpDnM/final-tools/day/acceptance.json`
- <a name="evidence-26"></a>nighttime — `raw_data/audits/p0_functional_20261226-VCiIpDnM/final-tools/night/acceptance.json`
- <a name="evidence-27"></a>NPY distance run — `raw_data/audits/p0_functional_20261226-VCiIpDnM/npy.json`
- <a name="evidence-28"></a>three 120-second routes — `raw_data/audits/p0_functional_20261226-VCiIpDnM/town-history.json`
- <a name="evidence-29"></a>100 jobs on two instances — `raw_data/audits/p0_functional_20261226-VCiIpDnM/parallel-history.json`
