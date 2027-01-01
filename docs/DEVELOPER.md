# CARLA 1.0 developer guide

[Chinese version](DEVELOPER_CN.md)

After [setup](USER_GUIDE.md#installation), run shell commands from the repository root. Use `uv run python` for the Python examples.

[Code map](#code-map) · [Configuration](#configure-a-scene) · [Python API](#record-and-verify) · [Routes and V2X](#control-actors) · [Extensions and tests](#extend-and-test)

## Code map

| Task | Entry points |
| --- | --- |
| Inputs | [ConfigManager](../config/config_manager.py) preserves YAML bytes. [RecorderOptions](../config/capture.py) separates process settings from the scene. |
| Recording | [DataRecorder](../recorder/session.py) controls the clock and cleanup. `ActorTree` manages sensors. `IndexManager` commits complete frame groups. |
| Batches | [run_batch and batch_status](ARCHITECTURE.md#submit-and-resume-batches-directly) submit, resume and inspect jobs. `discover_recordings` selects published attempts. |
| Offline | [RecordingReader](RECORDING_READER.md) aligns trusted archives by frame. `verify_recording` and `verify_batch` run without CARLA bindings. |

## Configure a scene

To try a bundled scene, run `uv run tools/config_validate.py --profile simple`. For one second of RGB at 20 Hz, save the following as `demo.yaml` in the repository root. Reuse `&rgb` with distinct names and mounts.

```yaml
# Save ceil(frame_total / frame_step) groups, starting at tick 0.
recording: {map: Town02_Opt, weather: ClearNoon, frame_total: 20, frame_step: 1}
world_settings:
  synchronous_mode: true
  fixed_delta_seconds: 0.05
  # With substepping, fixed_delta_seconds <= max_substep_delta_time * max_substeps.
  substepping: true
  max_substep_delta_time: 0.01
  max_substeps: 10
sensor_templates:
  rgb: &rgb
    type: sensor.camera.rgb
    image_size_x: 800
    image_size_y: 600
    fov: 90
actors:
  - type: vehicle.tesla.model3
    name: ego
    spawn_point: 1
    sensors:
      - <<: *rgb
        name: front
        spawn_point: {x: 2.0, y: 0.0, z: 1.5}
```

Check all profiles offline and list their maps, weather presets and sensor IDs. Loading by path ignores `CARLA_MAP`. Only named profiles honor it.

```python
from config.config_manager import ConfigManager

cm = ConfigManager()
maps = {
    cm.load_config(cm.profiles_dir / f"{name}.yaml")["recording"]["map"]
    for name in cm.list_profiles()
}
print(sorted(maps))
print(sorted(cm.VALID_WEATHER_PRESETS))
print(sorted(cm.VALID_SENSOR_TYPES))
```

- Limit YAML to 10 MiB. Catch `ConfigValidationError` for invalid syntax, fields, duplicate names or unsupported attributes. Check maps with `client.get_available_maps()` on the server.
- Use synchronous ticks of at most 0.1 s. For slower periodic sensors, `sensor_tick / fixed_delta_seconds` must be an integer divisor of `frame_step`.
- [default.yaml](../config/profiles/default.yaml) shows spectator poses and signal timings. Omit `traffic_lights` to keep map timings. Set `record_states: true` there to log signals.
- [Traffic generation](TRAFFIC_POPULATION.md#routine-configuration) adds `other_vehicles.count` random vehicles to fixed spawn points.

## Record and verify

Run the bundled three-frame fisheye and HSS example on a ray-tracing GPU with ports 3470–3473 free.

```sh
bash docs/examples/scene.sh config/profiles/fisheye_hss.yaml
```

The Python version uses ports 3670–3673. To try your RGB scene, set `source = Path("demo.yaml")`.

```python
from pathlib import Path
from config.capture import RecorderOptions
from config.config_manager import ConfigManager
from core.verification import verify_recording
from recorder.session import DataRecorder

source = Path("config/profiles/fisheye_hss.yaml")
request = ConfigManager().load_request(source)
options = RecorderOptions(port=3670, launch_server="capture")
directory = DataRecorder(options).record(request)
report = verify_recording(directory, source)
if not report["passed"]:
    raise RuntimeError(report["error"])
print(directory, report["verified_frame_groups"])
```

Keep the request immutable. When given a source file, verification checks its exact bytes, including comments. `capture.resolved.yaml` freezes external routes.

In a [session subclass](ARCHITECTURE.md#single-captures-and-scene-control), call parent setup first. `before_tick(step)` follows controls. `on_sample(snapshot)` runs between sensor writes and index commit. Never tick inside either hook.

## Control actors

Actor names are optional but must be unique. Choose a spawn index or a right-handed pose in meters and degrees. For custom weather and pose changes on a dedicated world, use the [coordinate conversions](../recorder/carla_transform.py).

```python
import carla
from core.geometry import Transform
from recorder.carla_transform import transform_to_carla_transform

def configure_scene(world, actor, pose: Transform):
    world.set_weather(carla.WeatherParameters(cloudiness=80.0))
    actor.set_transform(transform_to_carla_transform(pose))
    return world.get_map().get_spawn_points()
```

**Routes.** Use the [editor](USER_GUIDE.md#route-editor) or supply at least two native CARLA `x, y, z` points. Choose one source per vehicle.

- [Route file](../routes/Town02_example_route.yaml) under `routes/`, up to 1 MiB. In strict mode the map must match.

```yaml
route: {from_file: Town02_example_route.yaml, mode: strict, speed_kmh: 20}
```

- [Inline waypoints](../config/profiles/route_example.yaml) in `route.waypoints`, optionally with `loop: true`. In `strict` mode, `GlobalRoutePlanner` expands the path for `BasicAgent` to follow.

With `parked: true`, omit `route`. Otherwise, omitting the route or setting `mode: disabled` enables [Traffic Manager](../recorder/simulation.py) autopilot. It controls synchronization, distance, speed and seed. Its port defaults to RPC + 3 for managed servers or 8000 for external serial capture.

**V2X.** Automatic CAM messages require vehicle dynamics. Vehicles and virtual roadside units can exchange custom broadcasts in range. [Radio settings](../config/profiles/v2x_test.yaml) · [UTF-8 transmission](../recorder/v2x_sensor.py)

```text
sensor.other.v2x          CAM, vehicles only
sensor.other.v2x_custom   CustomV2XSensor.send_text, vehicles and infrastructure
```

Automatic custom packets use `VEHICLE` or `RSU`, the actor name and CARLA world coordinates in meters.

```json
{"type":"RSU","name":"infrastructure_rsu","location":{"x":90,"y":180,"z":5}}
```

**Bird's-eye maps.** Start a [dedicated server](examples/server.py) on ports 2000–2003. Wait for `Ready`, then use a second terminal. Stop the server with Ctrl+C after capture.

```bash
uv run docs/examples/server.py
```

In the second terminal, load Town02 and save RGB, depth, normalized depth, semantic PNGs and `metadata.json` in a new directory. Defaults are 120 m height, 60° FOV, 15% overlap and 2,000 px tiles.

```bash
uv run tools/capture_map_bev.py --map Town02_Opt --output raw_data/bev
```

## Extend and test

1. [Add a sensor](ARCHITECTURE.md#add-a-sensor). Update the [attributes](../config/sensor_attributes_1_0.json) and [layout](../config/sensor_catalog.py). Implement `Sensor.save_to_disk_impl` or use `TableSensor` for CSV. Register in [SENSOR_WRITERS](../recorder/actor_factory.py) and add an [offline decoder](../core/verification/).
2. For new exports, reuse [frame alignment](../label_tools/recordings.py) as in [KITTI](../label_tools/kitti_objects_label.py) or [YOLO](../label_tools/yolo_label.py). Test outputs and update both user guides.

Follow PEP 8. Test your feature branch before opening a pull request. Exclude recordings.

```bash
uv run -m unittest tests.test_architecture
uv run -m unittest discover -s tests
git diff --check
```

Check spawns with `uv run tools/debug_info.py`. Run `data_recorder.py` with `--verbose` to compare tick and write times. Match callback frames and timestamps against indexes. Repeat relevant [sensor](SENSOR_ACCEPTANCE.md) and [capture](ARCHITECTURE_REGRESSION.md) regressions.

[README](../README.md) · [User guide](USER_GUIDE.md) · [Development workflow](../AGENTS.md)
