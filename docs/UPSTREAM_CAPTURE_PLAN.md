# CARLA 1.0 capture plan

[Chinese version](UPSTREAM_CAPTURE_PLAN_CN.md)

The 2026-11-30 single-agent brief started at `dev@633fa9a`. One portable YAML should drive verifiable Python API captures, then long runs and batches. [Migration baseline](../TODO.md)

**Next priorities.** Fix capture blockers, silent loss, unverifiable results and rerun failures first. Before scaling six fisheyes and HSS, measure sustained throughput, disk, RSS and GPU memory. Investigate client memory growth and Traffic Manager connection delays separately.

## First milestone and handoff

Run from the repository root against a dedicated server. Verify the resulting directory with the [A1–A6 commands](CAPTURE_HANDOFF.md). Automated handoff passed. An independent agent ran A3 from a terminal. Human replication is still pending.

```sh
.venv/bin/python tools/config_validate.py config/examples/capture.yaml
.venv/bin/python data_recorder.py --config config/examples/capture.yaml --port 2000
```

**Town12.** `HardRainNight`, one ego and five background vehicles. Front `rgb_front` at 800 × 600, 90°. Roof `lidar_roof` at 32 channels, 50 m, nominal 320,000 points/s. Use PLY and index counts for actual returns. With `frame_step=1` and 0.05 s ticks, 10 simulated seconds yield 200 groups spanning 9.95 s. Count warmup separately. The first load hit the 10 s RPC timeout. Keeping that failure record and raising map load and reload timeouts to 120 s yielded a complete rerun.

The original `capture.yaml` had SHA-256 `4fdc4d64bb3a22a7bcfaa7a429ea13ece7eb58a9ed2486aa95707d27f5f94c6a`. The [current example](../config/examples/capture.yaml) keeps the same settings but translated comments change its digest. Verify historical runs against their archived YAML.

| Owner and dependency | Deliverable |
| --- | --- |
| T1 [Configuration](../config/config_manager.py) | Separate explicit values, duration conversions and `simple` defaults. Report YAML paths for bad structure, unknown keys, duplicate names on one actor or incompatible sample periods. Check versions, map, weather and blueprint attributes online. Validate spawns after loading the map, before creating actors. |
| T2 [Recorder](../recorder/session.py) after T1 | Read `--config` once to hash, parse and archive identical bytes. Create separate run records early for preflight diagnostics. Preserve outputs on failure. Exit 0 only when the request is complete. |
| T3 [Assistant integration](../.agents/skills/carla-dataset-capture/SKILL.md) alongside T2 | After T1, support offline generation, edits, execution and reruns. Integrate with T2 after official setup checks. Save each YAML, command, result and location. |
| T4 Independent tester after T2 and T3 | Run A1–A6 in a fresh session. Save revision, hashes, commands, exits, indexes and directories. The 4–6 working days estimate covers only T1–T4 with a dedicated server and working RGB and LiDAR. |

The [result contract](ARCHITECTURE.md) records run ID, revision, client/server versions, digest, status, requested and spawned vehicles, counts per stream, complete groups, last complete frame and failure reason in `dataset_info.json`.

| Check | Pass condition |
| --- | --- |
| A1 | Valid standalone YAML, summary and rerun command. No server or recording. |
| A2 | Confirm spawns, bound retries after collisions and report shortfalls. Decode 400 observations over 200 shared consecutive frames with matching times, poses and indexes. |
| A3 | Colleague reruns the CLI independently. Compare hashes, map, weather, sensors and group counts. Absolute frame IDs and pixels may differ. |
| A4 | Change only `recording.frame_total` from 200 to 100 for 5 s. Verify 100 groups and preserve the original. |
| A5 | Reject typos and duplicate names offline, missing maps online. Identify the error before spawning sensors. |
| A6 | Persistent timeout returns nonzero with sensor, last good frame and partial path. Restore service, retry in a new directory with the same hash and keep the old take readable. |

## Sensor acceptance and ownership

One client advances a fixed-step world after writes finish. Validate [measurements](SENSOR_ACCEPTANCE.md), calibration and frame timing in simulation time. Preserve native event times, color, exposure, lens distortion and angular resolution. Use high-quality models validated on the target hardware. Measure capacity in wall time.

- Initial scope covered 7 camera and 8 other types, with separate criteria for 13 remaining blueprints. New writers need a decoder, controlled scene and negative tests. Use the [current matrix](SENSOR_ACCEPTANCE.md) for coverage.
- [Motion](CONTROLLED_MOTION.md) covered flow, DVS transitions and known radar motion. [Targets](CONTROLLED_TARGETS.md) covered an independent palette, 5 m and 15 m planes, two vehicles reappearing under dedicated rendering and V2X threshold changes at fixed positions.

[CARLA 1.0](https://carla.org/2026/11/17/release-1.0/) supplies [MCP skills](https://carla-ue5.readthedocs.io/en/latest/agent_skills/). Codex used stdio with `Util/AgenticTools/bin/carla-agentic-tools.js` (0.6.0). `list_skills` and `read_skill` retrieved `run-carla-ue58-server`. The server exposed `check_prerequisites`. Register locally outside YAML. Reuse or launch a dedicated server. The recorder owns scene, sensors and [ticks](https://carla-ue5.readthedocs.io/en/latest/core_synchrony/). Run single-sensor diagnostics separately.

[Bundled agents](https://carla-ue5.readthedocs.io/en/latest/core_agents/) imported successfully. Compare a known route through `recorder/agents` and `run_step()` before changing [ego control](../recorder/vehicle.py). Record one source and applied control per tick. Traffic Manager drives background vehicles. Define clock, spawn and sensor ownership before integrating ScenarioRunner, Leaderboard, Alpamayo or Autoware.

## S1 and S2 capacity

- [S1](S1_CAPTURE.md) uses bounded queues, backpressure and segmented indexes. Commit only after scheduled observations, poses and indexes are durable. After termination, disk exhaustion or disconnect, expose only committed data. The [reader](RECORDING_READER.md) aligns actors, controls, objects and sensors by absolute frame or time. Test a 30 s turn and locate a missing file by frame and sensor.
- [One hour at 20 Hz](S1_CAPTURE.md) requires 72,000 groups without duplicates or gaps. Track wall time, disk, queue peaks, RAM, GPU memory and write P95. [Serial](S2_BATCH.md) and [parallel](S2_PARALLEL.md) schedulers distinguish jobs from retries and retain heartbeats and paths. Pause on insufficient space. Reconcile active and published attempts before retrying transient errors.
- Isolate processes, directories and ports. [Managed or parallel](../data_recorder.py) instances use RPC + 3 for [Traffic Manager](https://carla-ue5.readthedocs.io/en/latest/core_traffic_manager/), external serial uses 8000. `recording.seed` defaults to 42 for traffic and background sampling. Log `traffic_seed` and keep pedestrians independent.
- [2026-12-16](S2_BATCH.md) · 25 jobs per Town01_Opt/Town02_Opt and ClearNoon/HardRainNight pair. First pass 99%, final 100%. Verified 1,000 groups and 2,000 observations at 3,415.65 groups/h and 14.15 GB/simulated hour. Restart reused prior work.
- [2026-12-18](S2_PARALLEL.md) · Two servers raised throughput from 342.28 to 575.44 jobs/h despite a server failure and scheduler restart. GPU peak rose from 13.22 to 22.22 GiB. No mixed, missing or duplicate frames. Swapped images and clouds failed at the affected frames.
