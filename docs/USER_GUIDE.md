# CARLA Dataset Tools user guide

[Chinese version](USER_GUIDE_CN.md)

[Install](#installation) · [Record](#record-a-scene) · [Routes](#route-editor) · [Test all sensors](#test-all-sensors) · [Labels](#export-labels) · [Viewers](#visualization) · [Files](#data-format) · [Troubleshooting](#troubleshooting)

## Installation

```bash
git clone --branch migration/carla-1.0 https://github.com/KevinLADLee/carla_dataset_tools.git
cd carla_dataset_tools
```

On Linux x86_64, [install](../README.md#install-once) the CARLA 1.0 wheel for Python 3.12, dependencies and AdditionalMaps 1.0. In each shell, run from the repository root with your release path. Expect `1.0`.

```bash
export CARLA_ROOT="$(realpath ../CARLA_1.0/Carla-1.0-Linux-Shipping)"
source .venv/bin/activate
python -c "from importlib.metadata import version; print(version('carla'))"
```

## Record a scene

Choose `default` for multiple vehicles, `simple` for basic capture, `fisheye_hss` for three ray-traced frames, `kitti` for 3D labels or `cosmos` for segmentation. `argoverse` supports ring and stereo capture only.

List and validate profiles offline. The last command uses ports 2000–2003 and records to `raw_data/record_*/`.

```bash
python tools/config_list.py
python tools/config_validate.py --profile simple
python data_recorder.py --profile simple --launch-server
```

For a custom run, use a new directory and free ports 3470–3473.

```bash
run="raw_data/scene-$(date +%Y%m%d-%H%M%S)"
cfg="$run/scene.yaml"
python tools/config_capture.py "$cfg" --duration 3 --map Town01_Opt --weather ClearNoon &&
python tools/config_validate.py "$cfg" &&
python data_recorder.py --config "$cfg" --port 3470 --launch-server --output-root "$run" &&
python tools/verify_recording.py "$run"/record_* --config "$cfg"
```

Expect `"passed": true` and 60 verified groups. `--launch-server` manages CARLA. To reuse a dedicated server, substitute `--host HOST` and set its RPC `--port`. Recording reloads the world. `Ctrl+C` can leave a [partial run](RECORDING_READER.md#read-an-interrupted-recording).

Edit a copy of a [profile](../config/profiles/), validate it and pass it to `--config`. This example saves one frame per tick.

```yaml
recording:
  map: Town02_Opt
  weather: ClearNoon
  frame_total: 200
  frame_step: 1
```

- `frame_total` counts ticks and `frame_step` sets the save interval. With `world_settings.fixed_delta_seconds` set to 0.05, intervals of 1 and 2 give 20 and 10 Hz. Weather is optional.
- Give vehicles in `actors` unique names and spawn points. Reuse `sensors` templates via YAML anchors and aliases.

## Route editor

Use a desktop, the release's `PythonAPI/carla/agents` and an idle [dedicated server](../AGENTS.md#local-environment). `python tools/viz_map.py` shows the current map. In either tool, `--map` can switch worlds.

```bash
uv pip install matplotlib
python tools/editor_route.py --map Town02_Opt --name my_route
```

1. Left-click at least two points. Red circles snap to roads. Green traces the planned path and blue dashes connect points directly. Right-click a circle to delete it or press Ctrl+Z to undo.
2. For a loop, use at least three points and finish within 5 m of the start. Press Enter to save YAML and PKL under `routes/` or Esc to cancel.
3. For a vehicle on that map, set `route: {from_file: my_route.yaml}` or enter inline `waypoints` as in [route_example](../config/profiles/route_example.yaml). In `strict` mode BasicAgent follows roads. Use `loop: true` to repeat. Omitting `route` or setting `mode: disabled` enables autopilot.

## Test all sensors

Record one simulated second using a ray-tracing GPU and free ports 3760–3763. Capture and offline verification must exit 0 with `"passed": true` for [17 types, 20 streams and 400 observations](SENSOR_ACCEPTANCE.md).

```bash
out="raw_data/all-sensors-$(date +%Y%m%d-%H%M%S)"
python tests/smoke_all_sensors.py --output "$out" --port 3760 &&
python tests/smoke_all_sensors.py --verify-only "$out"/record_*
```

## Export labels

Reuse `$out` from the sensor test. For other verified recordings, adapt `-r` (directory), `-v` (vehicle) and sensor names. Find results in `dataset/`.

### KITTI Object

```bash
python label_tools/kitti_objects_label.py -r "$out" -v ego -c rgb -l lidar
```

Pair pinhole RGB with intensity LiDAR and world labels. For one rig, set the subdirectory with `-o NAME`. `kitti_object/training/` contains `calib`, `image_2`, `label_2` and `velodyne` (.bin clouds). Split the identical `ImageSets` lists before training.

### YOLOv5 format

```bash
python label_tools/yolo_label.py -r "$out" -v ego -c rgb -s semantic
```

Use pixel-aligned RGB and semantic cameras. Without detections, `yolo/` contains only `yolov5_carla.yaml`. For each frame with detections, the exporter saves the image and normalized boxes in TXT format (`class x_center y_center width height`). [Traffic lights](YOLO_TRAFFIC_LIGHTS.md) use 9 for generic, 81 for green and 82 for red.

## Visualization

Export MP4 or count DVS events from `$out` without a display.

```bash
python tools/preview_recording.py "$out"
python tools/viz_dvs_camera.py "$out"/record_*/ego/dvs --stats
```

Desktop viewers also accept single PLY or radar CSV files.

```bash
python tools/viz_lidar.py --type lidar --source "$out"/record_*/ego/lidar
python tools/viz_lidar.py --type lidar --source "$out"/record_*/ego/hss
python tools/viz_lidar.py --type semantic_lidar --source "$out"/record_*/ego/lidar_semantic
python tools/viz_lidar.py --type radar --source "$out"/record_*/ego/radar
```

Install system Graphviz to diagram actors, sensors and mounts offline. Pass a profile or YAML path. PNG is the default. Options include `--format svg`, `--format pdf`, `--output NAME` and `--view`.

```bash
uv pip install graphviz
python tools/viz_actor_tree.py simple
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
| Import errors | Activate the Python 3.12 environment. Reinstall the matching wheel and [dependencies](../requirements.txt), including `numpy>=1.24.4,<2.0`. |
| Connection refused | Check server, host, RPC port (default 2000) and firewall. |
| Invalid YAML | Validate keys, sensor types and sampling periods with `tools/config_validate.py`. |
| Spawn collision | Inspect spawn points with `python tools/debug_info.py`. Move actors or reduce traffic. |
| Slow recording | Compare logged tick and write times with simulation timestamps. Rendering can exceed one tick. |
| Missing data | Check free space, sensor names, logs and verified frame count. |

[Home](../README.md) · [Developer guide](DEVELOPER.md) · [CARLA manual](https://carla-ue5.readthedocs.io/en/latest/) · [Report an issue](https://github.com/KevinLADLee/carla_dataset_tools/issues)
