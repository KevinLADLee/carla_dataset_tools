# Capture architecture regression results

[Chinese version](ARCHITECTURE_REGRESSION_CN.md)

See [capture architecture](ARCHITECTURE.md) for module responsibilities, data flow and extension examples. This page records acceptance criteria and local results for each regression run. Git ignores the raw data and reports under `raw_data/`.

After refactoring the main capture path, we also tested [long Town10HD recordings and dual-server recovery](POST_REFACTOR_REGRESSION.md). All 7,200 frame groups across three recordings aligned. All 100 dual-server jobs passed after a server outage and scheduler restart.

## Acceptance criteria for the main capture path

Use `301b070` as the behavioral baseline. Preserve the CLI, YAML, scene hooks, clock, archive and batch formats.

1. Resolve the original YAML, effective configuration, source and map override together at load time. Subsequent loads, source file replacement and environment changes must leave earlier requests intact. Batch and standalone captures share the same request definition. The scheduler process can run without importing the simulator or recorder.
2. Count only committed index groups when determining the final failure state. Failure to commit the first segment yields `failed`. Failure on the last segment preserves the previous checkpoint and yields `partial`. Success still requires every planned frame group and complete resource cleanup.
3. Batch publication, directory discovery and offline verification use the same publication rules. A restart must avoid duplicate captures, and downstream tools must exclude unpublished or superseded attempts. Deploying `config/` and `core/` alone supports verification. Specialized traffic checks are independent of preview layouts.
4. Pass all unit and dependency tests. Repeat offline verification on five existing traffic recordings and the original 100-job serial and parallel batches. Compare the results with the original reports. Make short CARLA 1.0 Town10HD recordings with the same YAML. Compare standalone and batch capture paths, six fisheyes, HSS, world tracks and timestamps.

### Main capture results

We used both original YAML files from the [traffic baseline](TRAFFIC_POPULATION.md) on CARLA 1.0, Town10HD_Opt, ClearNoon. We matched participants by vehicle name, background vehicle spawn point and pedestrian name, then compared world positions at corresponding relative steps. Within each recording, absolute frame IDs and simulation time aligned observations.

| Run | World frames | Participants | Six fisheye RGB streams | HSS | Instance images | Maximum time offset | Maximum position difference from prior run |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standalone, random traffic | 6164–6175 | 21 | 72 | 12 | 0 | 0 s | 0 m |
| S2 job 1, same random traffic | 8430–8441 | 21 | 72 | 12 | 0 | 0 s | 0 m |
| S2 job 2, mixed fixed and random traffic | 9842–9849 | 18 | 48 | 8 | 48 | 0 s | 0 m |

- All three captures exited with code 0. All 32 groups and 272 observations passed verification. Resuming the batch left both job records and the publication manifest unchanged. Each job had one attempt and no additional recording. See the [segment comparison](#evidence-1) and [batch verification](#evidence-2).
- Repeating offline verification on five traffic archives and the original 100-job serial and parallel batches reproduced all seven reports byte for byte. The archive with insufficient capacity still failed as expected. With preview, FFmpeg, the recorder and CARLA disabled, we repeated [occlusion checks](#evidence-3) on 480 existing frames. All three outputs matched byte for byte, and all three physical reappearances rendered on their first visible frame.
- All 410 [unit tests](#evidence-4) passed. They covered dependency direction, isolation of requests from the environment, index write failures, out-of-order completion and rejection of mismatched attempts. This run covered short captures only. It excluded long recordings, parallel server outages and performance benchmarks.

## Acceptance criteria for the traffic refactor

Use `0b3f61a` as the behavioral baseline. Preserve YAML, commands, spawn order, sensors and archive format. Keep occlusion probes disabled by default.

1. A single configuration module independent of CARLA resolves counts, radii, effective seeds and fixed participant counts. Capture, configuration summaries and verification share these rules. Preserve the input dictionary and allow standalone deployment of offline verification.
2. The recording session obtains the spawn origin through an explicit interface. Fallback vehicle positions belong to one spawn plan. Preparing two plans in sequence with the same factory must keep their fallback positions separate. Separate pedestrian candidate selection from controller lifecycle management. Preserve cleanup on failure, handling of arrivals and a single world clock during sampling.
3. Retain existing tests and add cases for plan isolation and configuration consistency. Recheck five previous runs covering random traffic, the same seed, a different seed, mixed traffic and insufficient capacity. Compare each with its original report. Record short Town10HD runs on CARLA 1.0 with the same YAML and check sampling, initial positions, per-frame tracks and synchronization of six fisheyes with HSS. World IDs can differ across runs.

See [traffic module responsibilities](ARCHITECTURE.md#traffic-module-responsibilities).

### Live comparisons after refactoring

We started the server twice independently on CARLA 1.0, Town10HD_Opt, ClearNoon. Both short runs used unmodified YAML files from the [previous traffic regression](TRAFFIC_POPULATION.md). We matched named vehicles by name, background vehicles by map spawn point and pedestrians by name. We compared world XYZ coordinates frame by frame without relying on temporary world IDs.

| Configuration | World frames | Participants | Decoded observations | Maximum clock offset | Maximum position difference from original |
| --- | --- | ---: | ---: | ---: | ---: |
| Random vehicles and pedestrians | 8721–8732 | 21 | 84 across six fisheyes and HSS | 0 s | 0 m |
| Fixed and random actors | 7497–7504 | 18 | 104 across six fisheyes, six instance streams and HSS | 0 s | 0 m |

Both runs reproduced the original vehicle and pedestrian samples, walking speeds, initial destinations and per-frame tracks. Rechecking the previous four complete archives and the failed archive with insufficient capacity yielded the same exit codes and five byte-identical JSON reports. All 401 unit tests passed. See the local [comparison report](#evidence-5). This regression covered short runs only.

## Initial acceptance criteria for the shared capture architecture

Use local commit `3b03949` as the behavioral baseline. Preserve CLI arguments, exit codes, YAML, data files, checkpoints and batch publication formats. Historical CARLA 1.0 recordings must remain usable without conversion. Leave simulation, rendering and retry settings unchanged.

| Area | Pass criteria |
| --- | --- |
| Dependencies | Capture, scheduling and verification are importable from Python. Production modules do not import tests or CLI entry points. Runtime code alone verifies recordings without the test directory, a CARLA server or loaded CARLA bindings. |
| Sensors and indices | All 15 configured blueprints have matching writers, reading rules and verifiers. Automated checks catch added or missing types. Multi-actor verification streams each master and sensor index once, retaining the independent checkpoint hash precheck and committed prefix semantics. |
| Capture | Vehicles, roadside units and sensors share the standard batch spawn process. Preserve non-real-time synchronization, rendering waits, cleanup and failure manifests. Run two live RGB and LiDAR captures on CARLA 1.0. Also cover fisheyes, HSS and multi-actor V2X. Check frame IDs, timestamps and decoded counts on every frame. |
| Scheduling | Serial and parallel modes share plans, state transitions, retries, checkpoint recovery and publication. Test server outages, lock contention, attempt limits, pauses, deduplication after restart and rejection of incorrect provenance or damaged data. Run a short queue on two live instances. Repeating the run must create no new attempts. |
| Historical data and regression | Pass the existing 305 unit tests and new cases. Run full offline verification on both original 100-job batches, serial and parallel. Compare JSON reports field by field with the baseline. Record coverage and outstanding work. |

### Initial results for the shared architecture

We used the CARLA 1.0 Linux release and matching CPython 3.12 wheel. The recordings, logs and reports below remain local. Links are relative to the repository. The data stays outside version control.

| Check | Result |
| --- | --- |
| [Unit tests](#evidence-6) | All 328 passed, covering old and new entry points, standalone deployment, frame group streaming, extension timing, configuration-to-writer mappings and interruption boundaries. |
| [Basic and all-sensor recordings](#evidence-7) | Two basic runs, fisheyes with HSS, an all-sensor vehicle, two vehicles with a roadside unit and CAM between ego vehicles yielded six recordings, 35 groups and 109 observations across 15 blueprints. The world resumed asynchronous operation after each basic run. |
| [Maps and calibration](#evidence-8) | Checks covered 88 sensor configurations in 13 bundled profiles across four maps. Of 30 fisheye reprojection matches, 20 had errors below 3 px. The median was 1.56 px. |
| [Moving optical flow](#evidence-9) and [two-light phase changes](#evidence-10) | Scene hooks recorded 23 optical flow frames and 80 frames with two lights. Both had zero maximum time offset. The lights swapped states at frame 41. All 160 exported boxes had the correct class. |
| [Single instance](#evidence-11) | Eight jobs covered two maps and two weather presets. Job 3 timed out after preserving three groups in a partial recording and retried once. After forced scheduler termination during job 6, recovery reused the original directory. Nine attempts published 80 groups and 160 observations. There were no missed captures, duplicate publications or new recordings on replay. |
| [Two instances](#evidence-12) | We selected the first two jobs of each combination from the original queue. Each port completed four jobs. All 80 ticks matched the index, and all 160 files had correct provenance. There were no same-port overlaps, mixed frames, missed captures, duplicate publications or new recordings on replay. In a copy, the verifier detected RGB and PLY substitutions from the other instance on the affected frames. |
| [Historical serial](#evidence-13) and [historical parallel](#evidence-14) | Two batches of 100 jobs each covered 2,000 complete frame groups and 4,000 observations. Each full JSON report matched the output from `3b03949` on the same data byte for byte. |

The first dual-server capture and frame checks passed, but a change to the Traffic Manager port log text caused the independent log audit to fail. We restored the `TM port` field and ran a new batch. The table includes only the final batch that passed the independent audit. Serial settings are recoverable from the first write to the initialization journal. A recorded positive exit code retains its original failure classification after restart. Offline fault injection covered both interruption points.

Existing CLI options and `from data_recorder import DataRecorder` remain available. We retired the unused `ActorTree.init_legacy` and old factory methods that spawned actors individually. Queue scripts that patched CLI internals can use `command_factory`. This regression did not repeat the two 100-job captures, long Town10HD recordings or a live dual-server outage. See [S2 parallel results](S2_PARALLEL.md) for historical capacity measurements.

### Repeat the tests

On a dedicated server, run `tests/smoke_recording.py` and `tests/smoke_sensor_profiles.py` following the [basic regression instructions](../TODO.md). For scene hook capture and verification commands, see [moving optical flow](CONTROLLED_MOTION.md) and [two-light phase changes](YOLO_TRAFFIC_LIGHTS.md). Shut down the manually managed server first. The two short batches below manage their own servers and require free ports 3670–3673, 3680–3683 and 8000. Set `original` to an existing local 100-job plan directory.

```sh
.venv/bin/python -m unittest discover -s tests
out=$(mktemp -d "$PWD/raw_data/architecture-XXXXXXXX")
original=raw_data/audits/s2_parallel_20261218/single/batch
.venv/bin/python tests/smoke_capture_batch.py "$out/serial" --per-cell 2 --port 3670
.venv/bin/python tests/smoke_parallel_batch.py probe "$original" "$out/parallel" --port 3670
.venv/bin/python tests/validate_parallel_batch.py "$out/parallel"
```

## Local evidence

Paths are relative to the repository root on the capture machine. Git excludes recordings and generated reports.

- <a name="evidence-1"></a>segment comparison — `raw_data/audits/project_architecture_20261220/report.json`
- <a name="evidence-2"></a>batch verification — `raw_data/audits/project_architecture_20261220/batch.verify.json`
- <a name="evidence-3"></a>occlusion checks — `raw_data/audits/project_architecture_20261220/quality/comparison.json`
- <a name="evidence-4"></a>unit tests — `raw_data/audits/project_architecture_20261220/unit.log`
- <a name="evidence-5"></a>comparison report — `raw_data/audits/traffic_architecture_20261220/report.json`
- <a name="evidence-6"></a>Unit tests — `raw_data/audits/architecture_20261218/unit-final.log`
- <a name="evidence-7"></a>Basic and all-sensor recordings — `raw_data/audits/architecture_20261218/recordings.json`
- <a name="evidence-8"></a>Maps and calibration — `raw_data/audits/architecture_20261218/real.log`
- <a name="evidence-9"></a>Moving optical flow — `raw_data/audits/architecture_20261218/hooks/flow/record_2026_1220_1554/motion_flow_acceptance.json`
- <a name="evidence-10"></a>two-light phase changes — `raw_data/audits/architecture_20261218/hooks/evaluation/acceptance.json`
- <a name="evidence-11"></a>Single instance — `raw_data/audits/architecture_20261218/serial_final/result.json`
- <a name="evidence-12"></a>Two instances — `raw_data/audits/architecture_20261218/parallel_final/result.json`
- <a name="evidence-13"></a>Historical serial — `raw_data/audits/architecture_20261218/single.after.json`
- <a name="evidence-14"></a>historical parallel — `raw_data/audits/architecture_20261218/parallel.after.json`
