# CARLA 1.0 capture architecture

[Chinese version](ARCHITECTURE_CN.md)

Each raw recording is a self-contained unit that can be verified independently. Single captures and batch jobs use the same recorder. To find the right entry point, identify which part of the system needs to change. The main areas are **capture requests, the simulation clock, job scheduling and data access**.

```mermaid
flowchart LR
    Y["YAML / profile"] --> C["config · parse request"]
    C --> R["recorder · capture one world"]
    C --> B["batch · freeze plan and dispatch"]
    B -->|one process per attempt| R
    R --> D["record_* · data and checkpoints"]
    D --> V["core.verification · offline checks"]
    V -->|all jobs pass| P["batch_acceptance.json"]
    D -->|standalone recording| I["core · read by frame"]
    P -->|select accepted segments| I
    I --> T["Specialized checks / preview / labeling"]
```

## Components and responsibilities

| Concern | Start here | State and responsibilities |
| --- | --- | --- |
| What to record | [ConfigManager.load_request](../config/config_manager.py) and [CaptureRequest](../config/capture.py) | A single load returns the original YAML, effective configuration, source and map override. Only named profiles honor `CARLA_MAP`. This layer expands routes and assigns names to unnamed actors. |
| Where to run | [RecorderOptions](../config/capture.py) and [batch runtime options](../batch/runtime.py) | Host, ports, render mode, attempt ID and output directory are separate from the scene YAML. The batch scheduler locks resources and launches an isolated recorder with `options.command(path)`. |
| Who advances the world | [DataRecorder.record](../recorder/session.py) | Each session manages its server, world and cleanup. [ActorTree](../recorder/actor_tree.py) owns actors and sensors. [TrafficFlow](../recorder/traffic_flow.py) coordinates traffic behavior. Both use the session snapshot. |
| Which frames are readable | [IndexManager](../recorder/index_manager.py) and [checkpoints](../core/index_checkpoint.py) | The recorder collects a frame group only after all sensor and auxiliary writes succeed. It flushes indices in segments, then atomically replaces `dataset_info.json` to publish the readable prefix. |
| Which jobs can retry | [Scheduler](../batch/scheduler.py) | The scheduler dispatches jobs, retries failures, reconciles attempts after a restart and commits the final results. The plan defines each job's identity. The state file tracks every attempt. Publication follows plan order. |
| Which recordings to deliver | [Publication manifest](../core/publication.py), [offline verification](../core/verification/) and [RecordingReader](../core/recording_reader.py) | `discover_recordings` selects segments, `verify_recording` or `verify_batch` decodes and verifies them, and `frame_groups` aligns multiple actors. Directory discovery checks metadata such as manifests and indices. Frame-by-frame verification is still necessary. |

## Three design constraints

**One capture clock per world.** Offline capture uses a fixed simulation step. Each sampling step waits for all required callbacks and writes, so slower rendering only increases wall time. Match observations using both world frame ID and simulation timestamp. A missing frame fails the capture. [Traffic flow](TRAFFIC_FLOW.md) controls crossings, background vehicles and signals. Occlusion occurs naturally. Only [dedicated quality checks](OCCLUSION_QA.md) explicitly enable independent ray measurements.

**Capture completion, verification and batch publication each have their own evidence.** Use the following files to trace a failure.

| File | What it tells you |
| --- | --- |
| `capture.yaml` and optional `capture.resolved.yaml` | The request as read and the expanded contents of external routes. The recording manifest stores the effective map override. |
| `dataset_info.json` | Which frame groups are committed. An exception leaves the recording `partial` if any groups were committed and `failed` otherwise. The recorder writes `complete` only after cleanup and after reaching the planned frame count. Check `passed` in the separate offline verification report. |
| `batch_plan.json` and `batch_state.json` | The S2 plan fixes job order, input hashes and the attempt limit. The state file tracks progress. Recovery checks manifests and data from previous attempts. Submitting the same YAML twice can create two separate jobs. |
| `batch_acceptance.json` | S2 selects one verified attempt per job. Downstream tools use this manifest to find the accepted segments. Other attempts remain available for diagnosis. Specialized Town10HD batches retain their original format. |

Batch discovery and verification require `batch_acceptance.json` to be a regular local file. Both reject symbolic links and publication manifests containing `NaN` or `Infinity`.

**Dependencies point from entry points toward shared code.** `config` parses requests independently. `core` depends only on configuration and offline libraries. Both `batch` and `recorder` depend on these two layers and communicate through process arguments and files. Labeling and offline quality checks read archives directly without loading video preview tools or the simulator. The CLI handles arguments, logging and exit codes. [Dependency tests](../tests/test_architecture.py) check import direction, standalone deployment and consistency between sensor writers and readers.

## Extending the system

### Single captures and scene control

Run the example from the repository root. Choose a free set of local ports reserved for this run. The recorder starts and stops the server. Omit `launch_server` when using an existing dedicated server.

```python
from pathlib import Path
from config.config_manager import ConfigManager
from config.capture import RecorderOptions
from recorder.session import DataRecorder
from core.verification import verify_recording

source = Path("config/profiles/fisheye_hss.yaml")
request = ConfigManager().load_request(source)
options = RecorderOptions(port=3670, launch_server="capture", output_root=Path("raw_data/demo"))
directory = DataRecorder(options).record(request)
report = verify_recording(directory, source)
if not report["passed"]:
    raise RuntimeError(report["error"])
```

To use a bundled profile, call `ConfigManager().load_request(profile="simple")`. Treat the request's configuration dictionary as read-only. Existing `start_record(config, ...)` calls still work. Pass the request directly in new code to keep the configuration and original bytes together.

For a custom scene, subclass `DataRecorder`. Call the parent implementation first in `setting_world_and_actors(config)`. Each world step runs in this order.

1. Apply actor controls, then call `before_tick(step)`. Steps start at 0. Use this hook to move targets or change signal states.
2. Advance the world once in the session and obtain its matching snapshot. Neither per-frame hook should tick the world again.
3. On steps selected by `frame_step`, wait for every stream to finish writing, then call `on_sample(snapshot)`. Use the absolute frame ID and simulation time to store independent ground truth. The recorder then logs pedestrians and signal states and collects index entries. The specialized [QualityRecorder](../tools/quality/capture.py) samples independent visibility evidence in this hook. An exception in a hook or component prevents the current group from committing. The recorder still checks pedestrian arrivals on skipped world frames.

See the [moving optical flow](../tests/smoke_motion_flow.py) and [traffic light phase](../tests/record_yolo_traffic_lights.py) examples. The main thread temporarily handles SIGINT and SIGTERM during capture and restores the previous handlers afterward. Background threads leave process signal handlers unchanged.

### Submit and resume batches directly

This example requires two dedicated instances that are already running. For serial capture, replace `ports=(3670, 3680)` with `port=3670`. The first submission requires an empty directory and self-contained YAML files.

```python
from batch import BatchOptions, batch_status, run_batch
from core.verification import verify_batch

root = "raw_data/demo_batch"
options = BatchOptions(ports=(3670, 3680), start_interval=4)
code = run_batch(root, ["day.yaml", "night.yaml"], options=options)
print(code, batch_status(root)["counts"])
if code == 0:
    print(verify_batch(root)["passed"])
```

Resume with `run_batch(root, options=BatchOptions(wait_lock=180))`. Callers can use `command_factory(config, options)` to construct the argument list for each attempt, for example by wrapping `options.command(config)` with a performance monitor. The child process must still record the same request under the specified `output_root` and preserve ports, attempt identity and the result manifest. By default the library leaves host signal handlers in place. The CLI sets `handle_signals=True` to pause after active jobs finish. Initialization errors, lock conflicts and damaged plans raise exceptions. Completion returns 0 and incomplete runs return a nonzero code. See [serial capture](S2_BATCH.md) and [parallel capture](S2_PARALLEL.md).

### Traffic module responsibilities

| Change | Module | Constraints |
| --- | --- | --- |
| Add or validate traffic parameters | [config/traffic.py](../config/traffic.py) and [basic validation](../config/validation.py) | `vehicle_population` and `pedestrian_population` return separate read-only settings. Configuration summaries, spawning and verification all use `requested` for the sum of fixed and random actors. The configuration layer does not load CARLA. |
| Change vehicle spawn selection or collision retries | [ActorFactory](../recorder/actor_factory.py) and [ActorTree](../recorder/actor_tree.py) | Each call that prepares spawn commands returns a `SpawnPlan` with the origin, parent actor commands, vehicle settings and ordered fallback points. Collision retries update only the commands used in the current execution and preserve the original plan. |
| Change pedestrian distribution or spawn selection | [WalkerSampler](../recorder/walker_sampling.py) | Each run has its own candidates and random generator state. Use the same horizontal radius rule and continue to sample destinations before choosing blueprints. |
| Change arrival behavior, controllers or tracks | [Crossings](../recorder/pedestrians.py) and [TrafficFlow](../recorder/traffic_flow.py) | Spawning, control, destruction and track writing share the existing pedestrian lifecycle. Pedestrians following specified routes and randomly sampled walkers use the same snapshot. |
| Integrate recording or offline checks | [Session](../recorder/session.py) and [roster validation](../core/verification/population.py) | The session gets a copy of the origin from `tree.spawn_origin`. The tree owns its vehicles. If sensor attachment fails, the failure manifest retains registered vehicle and background vehicle IDs. Diagnostic failures preserve the original exception. |

Code calling the internal `ActorFactory.prepare_spawn_commands(config)` can access the original command sequence through the result's `.commands` attribute. The standard recording entry point, batches and YAML require no changes. Offline verification computes distances between archived spawn points and the origin independently so that a shared algorithm cannot mask errors in spawn filtering.

### Add a sensor

1. Read the attributes from a live CARLA 1.0 blueprint and update the [allowed attributes](../config/sensor_attributes_1_0.json). The default layout stores one file per frame. Declare exceptions for shared CSVs, additional raw files or event callbacks in [sensor_catalog](../config/sensor_catalog.py).
2. Implement `Sensor.save_to_disk_impl` under `recorder/` and register the writer in `SENSOR_WRITERS`. For append-only CSV data, subclass [TableSensor](../recorder/table_sensor.py) and define the ordered fields, coordinate conventions and `measurement`. See [GNSS](../recorder/gnss.py).
3. Add checks for actual bytes, metadata and counts in the [camera](../core/verification/cameras.py) or [nonvisual](../core/verification/nonvisual.py) verifier. Writers and decoders declare their supported types independently so cross-checks catch omissions on either side.
4. Define [acceptance criteria](SENSOR_ACCEPTANCE.md) for a controlled scene, then run `.venv/bin/python -m unittest tests.test_architecture` and live integration checks. Include negative controls with invalid data for the new type.

### Deploy only offline reading and general verification

Preserve the relative locations of `core/` and `config/`. Install NumPy, transforms3d, PyYAML, OpenCV and plyfile. Include `tools/verify_recording.py` for the CLI. For Python, import `core.verification.verify_recording` or `verify_batch`. The report's `passed` field gives the verification result. See the [reader interface](RECORDING_READER.md) for reading unfinished recordings, selecting sensors and scanning multiple actors. Process only trusted local recordings.


### Coordinate conversion and migration

Import offline types from `core.geometry`. Use `bbox.to_open3d(color=[0., 0., 0.])` for Open3D boxes. For CARLA objects, import the original conversion functions from [recorder.carla_transform](../recorder/carla_transform.py). The `core.transform` module has been removed. Historical geometry objects retain their original serialization paths.

[Acceptance criteria, live comparisons and rerun instructions](ARCHITECTURE_REGRESSION.md) are maintained separately.
