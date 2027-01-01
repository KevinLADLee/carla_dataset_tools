# CARLA 1.0 capture architecture

[Chinese version](ARCHITECTURE_CN.md)

Single and batch runs share a recorder. Verify each archive independently.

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

## Data flow

| Stage | Contract |
| --- | --- |
| [Request](../config/config_manager.py) | [CaptureRequest](../config/capture.py) binds source, YAML bytes, effective config and map override. Expand routes and name actors here. Only named profiles honor `CARLA_MAP`. |
| [RecorderOptions](../config/capture.py) | Keep host, ports, rendering, attempt ID and output outside scene YAML. [Batch runtime](../batch/runtime.py) locks resources and launches `options.command(path)`. |
| [DataRecorder.record](../recorder/session.py) | Manage the server, world clock and cleanup. [ActorTree](../recorder/actor_tree.py) manages actors and sensors. [TrafficFlow](../recorder/traffic_flow.py) coordinates traffic on the same snapshot. |
| [IndexManager](../recorder/index_manager.py) | Collect a group after all writes succeed. Flush index segments before each atomic [checkpoint](../core/index_checkpoint.py) publishes the readable prefix. |
| [Scheduler](../batch/scheduler.py) | Dispatch, retry, reconcile attempts on restart and publish in plan order. |
| [Publication](../core/publication.py) | `discover_recordings` checks manifests and indices. [Verify](../core/verification/) by decoding every frame. [RecordingReader](../core/recording_reader.py) aligns actors via `frame_groups`. |

**One clock per world.** Fixed steps wait for required callbacks and writes on sampled frames. Match frame ID and simulation time. Slow rendering increases elapsed time. Missing frames fail the run. [Traffic](TRAFFIC_FLOW.md) drives crossings, cars and signals. Only [occlusion QA](OCCLUSION_QA.md) requests independent rays.

## Diagnose a run

| File | Meaning |
| --- | --- |
| `capture.yaml`, optional `capture.resolved.yaml` | Original request and expanded routes. The recording manifest holds map overrides. |
| `dataset_info.json` | Committed groups. On error, any committed data means `partial`, otherwise `failed`. Only full count and cleanup allow `complete`. Check `passed` separately in the offline report. |
| `batch_plan.json`, `batch_state.json` | S2 freezes order, hashes and retry limits, tracking each attempt. Identical YAML may define distinct jobs. Recovery rechecks manifests and data. |
| `batch_acceptance.json` | One verified attempt per S2 job. Keep others for diagnosis. Discovery and verification require a local regular file. Reject symlinks, `NaN` and `Infinity`. Town10HD retains its own format. |

[Dependency tests](../tests/test_architecture.py) enforce independent config parsing. Core needs only config and offline libraries. Batch and recorder use both layers, exchanging files and arguments. CLI owns arguments, logging and exit status. Labels and QA need neither simulator nor preview.

## Single captures and scene control

From the repository root, run the [three-frame example](examples/scene.sh) with a ray-tracing GPU and ports 3470–3473 free.

```sh
bash docs/examples/scene.sh config/profiles/fisheye_hss.yaml
```

The Python equivalent uses ports 3670–3673. Omit `launch_server` for an existing dedicated server.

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
print(directory, report["verified_frame_groups"])
```

Keep requests read-only. For a named request, pass `profile="simple"` at load and omit `source` at verification. Legacy `start_record` still works.

Subclass `DataRecorder` and call the parent first in `setting_world_and_actors(config)`. Hooks must never tick. Exceptions block the current group.

1. Apply controls then `before_tick(step)`, starting at 0.
2. The session ticks once and gets its snapshot. Check pedestrian arrivals even on skipped steps.
3. On `frame_step` samples, finish sensor writes before `on_sample(snapshot)`. Record independent truth by absolute frame and time as in [QualityRecorder](../tools/quality/capture.py). Then log pedestrians, signals and index entries.

Only the main thread temporarily handles SIGINT/SIGTERM and restores handlers. [Motion](../tests/smoke_motion_flow.py) · [Signals](../tests/record_yolo_traffic_lights.py)

## Submit and resume batches directly

The [parallel demo](S2_PARALLEL.md#usage) prepares two short requests automatically. The Python example uses two bundled files and needs a ray-tracing GPU. Start with an empty output directory. Reserve ports 3670–3673 and 3680–3683 for two managed servers. To run serially, replace `ports` with `port=3670` and omit `start_interval`.

```python
from batch import BatchOptions, batch_status, run_batch
from core.verification import verify_batch

root = "raw_data/demo_batch"
inputs = ["config/examples/capture.yaml", "config/profiles/fisheye_hss.yaml"]
options = BatchOptions(ports=(3670, 3680), launch_server="capture", start_interval=4)
code = run_batch(root, inputs, options=options)
print(code, batch_status(root)["counts"])
if code == 0:
    print(verify_batch(root)["passed"])
```

To resume, reuse the original pool, omit inputs and allow 180 s for locks.

```python
from batch import BatchOptions, run_batch

code = run_batch("raw_data/demo_batch", options=BatchOptions(wait_lock=180))
print(code)
```

`command_factory(config, options)` may wrap `options.command(config)`. Preserve request, output, ports, attempt ID and manifest. Only CLI defaults to `handle_signals=True` and drains running jobs before pausing.

Initialization, lock or plan errors raise exceptions. Return 0 only on completion. [Serial](S2_BATCH.md) · [Parallel](S2_PARALLEL.md)

## Traffic module responsibilities

| Entry point | Invariant |
| --- | --- |
| [Traffic](../config/traffic.py) and [validation](../config/validation.py) | Read-only vehicle and pedestrian settings. `requested` sums fixed and random counts. |
| [ActorFactory](../recorder/actor_factory.py), [ActorTree](../recorder/actor_tree.py) | `prepare_spawn_commands(config)` returns a `SpawnPlan` with origin, parent `.commands`, vehicle settings and ordered fallbacks. Collision retries leave it intact. |
| [WalkerSampler](../recorder/walker_sampling.py) | Keep candidates and random state per run. Filter by horizontal radius. Sample destinations before blueprints. |
| [Crossings](../recorder/pedestrians.py), [TrafficFlow](../recorder/traffic_flow.py) | Scripted and random pedestrians share snapshots, spawning, control, tracking and cleanup. |
| [Session](../recorder/session.py), [roster](../core/verification/population.py) | Copy `tree.spawn_origin`. Keep registered vehicle IDs on attachment failure and preserve the first exception. Recompute distances independently offline. |

## Add a sensor

1. Read live blueprint [attributes](../config/sensor_attributes_1_0.json). Declare shared CSV, extra raw files or event exceptions to one file per frame in [catalog](../config/sensor_catalog.py).
2. Implement `Sensor.save_to_disk_impl` and register in `SENSOR_WRITERS`. For CSV define field order, axes and `measurement` in a [TableSensor](../recorder/table_sensor.py) subclass like [GNSS](../recorder/gnss.py).
3. Declare decoder support independently. Check bytes, metadata and counts for [cameras](../core/verification/cameras.py) or [other streams](../core/verification/nonvisual.py).
4. Set [criteria](SENSOR_ACCEPTANCE.md), run the architecture tests and capture live with negative controls.

```sh
uv run -m unittest tests.test_architecture
```

## Offline deployment

Keep `config/` beside `core/`. Include `tools/verify_recording.py` for CLI. [Read](RECORDING_READER.md) only trusted local archives.

```sh
uv pip install 'numpy>=1.24.4,<2' transforms3d 'pyyaml>=6' opencv-python plyfile 'zstandard>=0.22,<1'
```

Use `core.geometry`, `bbox.to_open3d()` and [CARLA conversions](../recorder/carla_transform.py). These replace `core.transform`. Legacy serialization paths remain valid. [Regression](ARCHITECTURE_REGRESSION.md)
