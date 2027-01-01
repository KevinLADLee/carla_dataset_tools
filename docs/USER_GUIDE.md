# CARLA Dataset Tools user guide

[Chinese version](USER_GUIDE_CN.md)

[Install](#installation) · [Record](#record-a-scene) · [Verify](#inspect-a-recording) · [Routes](#route-editor) · [Test all sensors](#test-all-sensors) · [Labels](#export-labels) · [Viewers](#visualization) · [Files](#data-format) · [Troubleshooting](#troubleshooting)

## Installation

Use Linux x86_64 with a Vulkan GPU, Python 3.12 and `uv`. [Download CARLA 1.0 and AdditionalMaps 1.0](https://github.com/carla-simulator/carla/releases). Extract CARLA and leave the map pack compressed.

**1. Clone the toolkit** next to the downloads.

```bash
git clone --branch migration/carla-1.0 https://github.com/KevinLADLee/carla_dataset_tools.git
cd carla_dataset_tools
```

**2. Install the Python packages.** Set `CARLA_ROOT` to the folder containing `CarlaUnreal.sh`. If you use another location, set it again in each new terminal.

```bash
export CARLA_ROOT="$PWD/../CARLA_1.0/Carla-1.0-Linux-Shipping"
uv venv --python 3.12
uv pip install -r requirements.txt "$CARLA_ROOT/PythonAPI/carla/dist/carla-1.0-cp312-cp312-linux_x86_64.whl"
```

**3. Install the maps** once per CARLA installation. Adjust the archive path if needed.

```bash
python3 "$CARLA_ROOT/Tools/carla_pack.py" install ../AdditionalMaps_1.0.tar.gz --server "$CARLA_ROOT"
```

**4. [Run the demo](../README.md#record-verify-and-preview)** from the repository root with ports 3470–3473 free. `uv run` uses `.venv` automatically.

```bash
uv run demo.py
```

## Record a scene

**Use a preset.** Choose [simple](../config/profiles/simple.yaml) for one vehicle, `default` for several, `fisheye_hss` for three ray-traced frames, `kitti` for 3D labels or [cosmos](../config/profiles/cosmos.yaml) for segmentation. `argoverse` supports ring and stereo capture only.

```bash
uv run data_recorder.py --profile simple --launch-server
```

**Use your own YAML.** Copy a [profile](../config/profiles/) to `scene.yaml` or [generate one](CAPTURE_HANDOFF.md#routine-use). Edit it and check it offline before recording.

```bash
uv run tools/config_validate.py scene.yaml
```

If validation passes, start a new recording.

```bash
uv run data_recorder.py --config scene.yaml --launch-server
```

`--launch-server` starts and stops CARLA on ports 2000–2003. To reuse a [dedicated server](../AGENTS.md#local-environment), replace it with `--host HOST --port PORT`. Recording reloads the world. Ctrl+C can leave a [partial run](RECORDING_READER.md#read-an-interrupted-recording).

This example saves one frame per tick.

```yaml
recording:
  map: Town02_Opt
  weather: ClearNoon
  frame_total: 200
  frame_step: 1
```

- `frame_total` counts ticks and `frame_step` sets the save interval. With `world_settings.fixed_delta_seconds` set to 0.05, intervals of 1 and 2 give 20 and 10 Hz. Weather is optional.
- Give vehicles in `actors` unique names and spawn points. Reuse `sensors` templates via YAML anchors and aliases.

## Inspect a recording

Replace `RUN` with the directory containing `dataset_info.json`. The demo prints it after `Recording saved to`. To list completed runs, use `uv run tools/preview_recording.py --list`.

| Task | Command |
| --- | --- |
| Check every frame | `uv run tools/verify_recording.py RUN` |
| Check camera, LiDAR and world alignment | `uv run data_label.py RUN --with-world` |
| Render the full drive at simulation speed | `uv run tools/preview_recording.py RUN --full` |

For the default demo, the verifier reports `"passed": true` and 60 verified groups. If you recorded with your own `scene.yaml`, add `--config scene.yaml` to check the original file. For surround recordings, add `--export-ipm NEW_DIRECTORY` to the preview command for bird's-eye views.

## Route editor

Use a desktop, the release's `PythonAPI/carla/agents` and an idle [dedicated server](../AGENTS.md#local-environment). `uv run tools/viz_map.py` shows the current map. In either tool, `--map` can switch worlds.

```bash
uv pip install matplotlib
uv run tools/editor_route.py --map Town02_Opt --name my_route
```

1. Left-click at least two points. Red circles snap to roads. Green traces the planned path and blue dashes connect points directly. Right-click a circle to delete it or press Ctrl+Z to undo.
2. For a loop, use at least three points and finish within 5 m of the start. Press Enter to save YAML and PKL under `routes/` or Esc to cancel.
3. For a vehicle on that map, set `route: {from_file: my_route.yaml}` or enter inline `waypoints` as in [route_example](../config/profiles/route_example.yaml). In `strict` mode BasicAgent follows roads. Use `loop: true` to repeat. Omitting `route` or setting `mode: disabled` enables autopilot.

## Test all sensors

Use a ray-tracing GPU and free ports 3760–3763. The test records one simulated second. Expect exit 0 and `"passed": true` for [17 types, 20 streams and 400 observations](SENSOR_ACCEPTANCE.md).

```bash
uv run tests/smoke_all_sensors.py --port 3760
```

To repeat the checks offline, replace `RUN` with the trusted `recording` path in the report. Expect the same result.

```bash
uv run tests/smoke_all_sensors.py --verify-only RUN
```

## Export labels

Find results in `dataset/`. For other verified recordings, adapt `-r` (directory), `-v` (vehicle) and sensor names.

### KITTI Object

Replace `RUN` with the demo's [recording directory](#inspect-a-recording). The exporter detects the camera and LiDAR automatically.

```bash
uv run label_tools/kitti_objects_label.py -r RUN
```

For the [all-sensor test](#test-all-sensors), choose the vehicle and sensor pair explicitly.

```bash
uv run label_tools/kitti_objects_label.py -r RUN -v ego -c rgb -l lidar
```

Pair pinhole RGB with intensity LiDAR and world labels. For one rig, set the subdirectory with `-o NAME`. `kitti_object/training/` contains `calib`, `image_2`, `label_2` and `velodyne` (.bin clouds). Split the identical `ImageSets` lists before training.

### YOLOv5 format

Use the [all-sensor test](#test-all-sensors) directory for `RUN`. The demo lacks a semantic camera.

```bash
uv run label_tools/yolo_label.py -r RUN -v ego -c rgb -s semantic
```

Use pixel-aligned RGB and semantic cameras. Without detections, `yolo/` contains only `yolov5_carla.yaml`. For each frame with detections, the exporter saves the image and normalized boxes in TXT format (`class x_center y_center width height`). [Traffic lights](YOLO_TRAFFIC_LIGHTS.md) use 9 for generic, 81 for green and 82 for red.

## Visualization

Export MP4 or count DVS events from `RUN` without a display.

```bash
uv run tools/preview_recording.py RUN
uv run tools/viz_dvs_camera.py RUN/ego/dvs --stats
```

Desktop viewers also accept single PLY or radar CSV files.

```bash
uv run tools/viz_lidar.py --type lidar --source RUN/ego/lidar
uv run tools/viz_lidar.py --type lidar --source RUN/ego/hss
uv run tools/viz_lidar.py --type semantic_lidar --source RUN/ego/lidar_semantic
uv run tools/viz_lidar.py --type radar --source RUN/ego/radar
```

Install system Graphviz to diagram actors, sensors and mounts offline. Pass a profile or YAML path. PNG is the default. Options include `--format svg`, `--format pdf`, `--output NAME` and `--view`.

```bash
uv pip install graphviz
uv run tools/viz_actor_tree.py simple
```

## Data format

Only open trusted recordings because world labels use PKL. `capture.yaml` and `dataset_info.json` identify the request and run. Join `master_index.csv` to each actor's `sensor_index.csv` by absolute frame ID (ten-digit filenames), then check timestamps and `poses.csv`. Find calibration in `sensor_metadata.json` and `camera_info.csv`, and vehicle telemetry in `vehicle_status.csv`. [Python reader](RECORDING_READER.md)

| Stream | Format |
| --- | --- |
| RGB, instance | PNG |
| RT distance | [Lossless ZST](RT_DISTANCE_STORAGE.md), float32 ray lengths in meters |
| LiDAR, HSS | PLY with XYZ and intensity |
| Semantic LiDAR | PLY with XYZ, `cos_angle`, `obj_idx`, `obj_tag` |
| Radar | CSV with XYZ, depth, velocity, azimuth and altitude |

Vehicle and LiDAR axes point forward, left and up. Camera axes point right, down and forward. Native CARLA routes use Y to the right.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Import errors | Check that `uv run python --version` reports Python 3.12. Reinstall the matching wheel and [dependencies](../requirements.txt), including `numpy>=1.24.4,<2.0`. |
| Connection refused | Check server, host, RPC port (default 2000) and firewall. |
| Invalid YAML | Validate keys, sensor types and sampling periods with `tools/config_validate.py`. |
| Spawn collision | Inspect spawn points with `uv run tools/debug_info.py`. Move actors or reduce traffic. |
| Slow recording | Compare logged tick and write times with simulation timestamps. Rendering can exceed one tick. |
| Missing data | Check free space, sensor names, logs and verified frame count. |

[Home](../README.md) · [Developer guide](DEVELOPER.md) · [CARLA manual](https://carla-ue5.readthedocs.io/en/latest/) · [Report an issue](https://github.com/KevinLADLee/carla_dataset_tools/issues)
