# Capture architecture regression

[Chinese version](ARCHITECTURE_REGRESSION_CN.md)

The three [architecture](ARCHITECTURE.md) checks below cover short runs and archive replay. A [later live regression](POST_REFACTOR_REGRESSION.md) aligned 7,200 Town10HD groups across three segments and recovered all 100 dual-server jobs after server loss and scheduler restart.

## Main capture path · `301b070`

Preserve CLI, YAML, hooks, timing and archive formats. Require the following behaviors.

- Freeze source, original bytes, map override and effective config on load. Reloads, file replacement and environment changes cannot affect the shared request. Keep simulator and recorder imports out of scheduling.
- First checkpoint failure means `failed`. Later failures preserve the committed prefix as `partial`. Success requires every planned group and cleanup.
- Align publication, discovery and verification. Exclude superseded and unpublished attempts, avoid recapture after restart and verify using only `config/` and `core/`. Keep QA independent of preview layouts.

Repeat the [original YAML](TRAFFIC_POPULATION.md) on CARLA 1.0 Town10HD_Opt, ClearNoon. Within a run, align by world frame and simulation time. Across runs, match named vehicles and pedestrians by name, background vehicles by spawn point and XYZ by relative step. All rows below had zero clock and position differences. Counts cover six RGB fisheyes, HSS and optional instance images.

| Capture | Frames | Actors | RGB | HSS | Instance |
| --- | --- | ---: | ---: | ---: | ---: |
| Single, random | 6164–6175 | 21 | 72 | 12 | 0 |
| S2 job 1, random | 8430–8441 | 21 | 72 | 12 | 0 |
| S2 job 2, mixed | 9842–9849 | 18 | 48 | 8 | 48 |

[All three](#evidence-1) exited 0 and passed 32 groups and 272 observations. [Batch replay](#evidence-2) kept both jobs, one attempt each and the same publication. Five traffic archives and two 100-job batches reproduced all seven reports byte for byte, including the expected capacity failure. [Occlusion QA](#evidence-3) reproduced three outputs exactly over 480 frames and caught all three first reappearances without preview, FFmpeg, recorder or CARLA. [410 unit tests](#evidence-4) passed including dependency, isolation, checkpoint, out-of-order completion and provenance checks.

## Traffic · `0b3f61a`

[Preserve](ARCHITECTURE.md#traffic-module-responsibilities) CLI, YAML, spawn order, sensors, format, single clock and disabled occlusion probes. Share CARLA-free, immutable rules for counts, radius, seed and fixed actors across summaries, capture and offline verification. Expose the origin explicitly. Isolate fallback points between plans from the same factory. Separate walker sampling from controller cleanup and arrival.

Run the [same two profiles](TRAFFIC_POPULATION.md) on separately started servers. [Both matched](#evidence-5) sampling, speeds, first destinations and every position, with zero clock difference. Random traffic (8721–8732) yielded 21 actors and 84 decodes. Mixed traffic (7497–7504) yielded 18 and 104 including six instance streams. All 401 tests passed. Replay of random, repeated seed, changed seed, mixed and insufficient-capacity archives matched exit codes and JSON bytes.

## Shared capture · `3b03949`

Linux CARLA 1.0 and CPython 3.12. Keep CLI, exits, formats, physics, rendering and retries stable. Runtime modules must import without tests or CLI, and verification must work without CARLA. Check writer, reader and verifier coverage for all 15 blueprints. Precheck checkpoint hashes and stream each committed index once. Keep batch spawning, fixed-step render waits, cleanup and failure records. Both schedulers must share retry, pause, recovery and publication rules, enforcing locks, attempt limits and rejection of corrupt or misattributed data.

| Check | Result |
| --- | --- |
| [Units](#evidence-6) | All 328 including 305 existing tests passed. |
| [Six runs](#evidence-7) | Two RGB/LiDAR runs restored asynchronous stepping. Fisheye/HSS, all-sensor, roadside with two cars and ego CAM completed coverage. Total 35 groups and 109 observations. |
| [Calibration](#evidence-8) | 13 profiles, four maps, 88 setups. Of 30 fisheye matches, 20 fell below 3 px. Median 1.56 px. |
| [Flow](#evidence-9) and [lights](#evidence-10) | 23 and 80 frames, zero offset. Two lights swapped at frame 41. All 160 boxes classified correctly. |
| [Serial](#evidence-11) | Eight jobs, two maps, two weather presets. Job 3 retained three groups on timeout and retried once. Job 6 resumed in place after scheduler termination. Nine attempts published 80 groups and 160 observations. |
| [Parallel](#evidence-12) | First two jobs per combination, four per port. All 80 ticks and 160 sources matched. No port overlap. Cross-server RGB/PLY swaps detected. Neither queue missed jobs, published duplicates or recaptured on replay. |
| [Old serial](#evidence-13) and [parallel](#evidence-14) | 100 jobs each, 2,000 groups and 4,000 observations. Byte-identical JSON. |

The first parallel log audit failed despite valid frames. Results above follow a fresh run with `TM port` restored. Serial recovery accepts the first initialization journal write and preserves positive failure codes. Retain `from data_recorder import DataRecorder`. Replace CLI patching with `command_factory`. Retired `ActorTree.init_legacy` and single-spawn factory methods. [S2 capacity](S2_PARALLEL.md)

## Repeat

Run the offline tests from the repository root.

```sh
uv run -m unittest discover -s tests
```

Run [basic tests](../TODO.md) (`tests/smoke_recording.py`, `tests/smoke_sensor_profiles.py`), [flow](CONTROLLED_MOTION.md) and [light changes](YOLO_TRAFFIC_LIGHTS.md) on dedicated servers. Stop them before the next step. Free ports 3670–3673, 3680–3683 and 8000.

```sh
bash docs/examples/parallel_checks.sh architecture
```

The [script](examples/parallel_checks.sh) runs eight serial jobs with timeout and scheduler recovery, then an eight-job parallel probe. It creates a new directory under `raw_data/` and freezes the [S2 requests](S2_PARALLEL.md#repeat-the-comparison) locally. To reuse an existing trusted 100-job plan, append its batch directory. Check `serial/result.json` and `probe/result.json`.

## Local evidence

Paths start at `raw_data/audits/` on the capture host. Git excludes data and reports.

`project_architecture_20261220/`

- <a name="evidence-1"></a>`report.json`
- <a name="evidence-2"></a>`batch.verify.json`
- <a name="evidence-3"></a>`quality/comparison.json`
- <a name="evidence-4"></a>`unit.log`

`traffic_architecture_20261220/`

- <a name="evidence-5"></a>`report.json`

`architecture_20261218/`

- <a name="evidence-6"></a>`unit-final.log`
- <a name="evidence-7"></a>`recordings.json`
- <a name="evidence-8"></a>`real.log`
- <a name="evidence-9"></a>`hooks/flow/record_2026_1220_1554/motion_flow_acceptance.json`
- <a name="evidence-10"></a>`hooks/evaluation/acceptance.json`
- <a name="evidence-11"></a>`serial_final/result.json`
- <a name="evidence-12"></a>`parallel_final/result.json`
- <a name="evidence-13"></a>`single.after.json`
- <a name="evidence-14"></a>`parallel.after.json`
