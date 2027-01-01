# CARLA Dataset Tools

Record synchronized camera, LiDAR, radar and V2X data in **CARLA 1.0**. Verify every frame offline, preview the drive as an MP4, or export KITTI Object and YOLO labels.

[First-time setup](#install-once) · [Common tasks](#common-tasks) · [Workflows](#choose-a-workflow) · [Troubleshooting](docs/USER_GUIDE.md#troubleshooting) · [Chinese version](README_CN.md)

## Record, verify and preview

Run this block from the repository root with ports **3470–3473** free. It starts a dedicated server, records three simulated seconds at 20 Hz in Town01 and shuts the server down.

```bash
source .venv/bin/activate
export CARLA_ROOT="${CARLA_ROOT:-$PWD/../CARLA_1.0/Carla-1.0-Linux-Shipping}"
out="raw_data/demo-$(date +%Y%m%d-%H%M%S)"
cfg="$out/scene.yaml"

python tools/config_capture.py "$cfg" --map Town01_Opt --weather ClearNoon --duration 3 &&
python data_recorder.py --config "$cfg" --port 3470 --launch-server --output-root "$out" &&
python tools/verify_recording.py "$out"/record_* --config "$cfg" &&
python tools/preview_recording.py "$out" -o "$out/preview.mp4"
```

Look for **`"passed": true`** and **`"verified_frame_groups": 60`**. Open `$out/preview.mp4` to see the RGB and LiDAR streams side by side. The raw data and calibration are in `$out/record_*/`.

Change `--duration`, `--map` or `--weather` and rerun the block for a fresh recording. To use your own YAML, skip the generator and set `cfg` to your file.

## Install once

Use Linux x86_64, a Vulkan GPU, Python 3.12 and `uv`. [Download CARLA 1.0 and AdditionalMaps 1.0](https://github.com/carla-simulator/carla/releases). Extract the simulator and keep the map pack compressed.

[Clone this branch](docs/USER_GUIDE.md#installation) and run the following from the repository root. Adjust the two paths to match your downloads. Skip the last command if the maps are already installed.

```bash
export CARLA_ROOT="$(realpath ../CARLA_1.0/Carla-1.0-Linux-Shipping)"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt \
  "$CARLA_ROOT/PythonAPI/carla/dist/carla-1.0-cp312-cp312-linux_x86_64.whl"
python3 "$CARLA_ROOT/Tools/carla_pack.py" install ../AdditionalMaps_1.0.tar.gz --server "$CARLA_ROOT"
```

[Run the example](#record-verify-and-preview). For a [server you manage](AGENTS.md#local-environment), replace `--launch-server` with `--host HOST` and set `--port` to its RPC port. Use a dedicated server because recording reloads the world.

## Common tasks

Run these commands in the same shell. `$out` and `$cfg` refer to the example above.

| Task | Command |
| --- | --- |
| List the 13 [built-in profiles](config/profiles/) | `python tools/config_list.py` |
| Record three fisheye and HSS LiDAR frames | `python data_recorder.py --profile fisheye_hss --port 3470 --launch-server` |
| Check an edited YAML offline | `python tools/config_validate.py "$cfg"` |
| Find the recording directory | `python tools/preview_recording.py "$out" --list` |
| Check camera, LiDAR and world alignment | `python data_label.py "$out" --with-world` |
| Export KITTI Object labels to `dataset/` | `python label_tools/kitti_objects_label.py -r "$out"` |
| Render the full drive at simulation speed | `python tools/preview_recording.py "$out" --full` |
| Test [all 17 sensor types](docs/SENSOR_ACCEPTANCE.md#all-sensor-smoke-test) on ports 3700–3703 | `python tests/smoke_all_sensors.py` |

The fisheye example and all-sensor test require a ray-tracing GPU. For surround recordings, add `--export-ipm NEW_DIRECTORY` to the preview command to save bird's-eye views.

For [YOLO labels](docs/USER_GUIDE.md#yolov5-format), use the [cosmos profile](config/profiles/cosmos.yaml) to record aligned RGB and semantic segmentation images.

## Choose a workflow

| Goal | Guides and examples |
| --- | --- |
| Get started | [User guide](docs/USER_GUIDE.md) · [Customize a YAML file](docs/CAPTURE_HANDOFF.md#routine-use) · [Capture skill](.agents/skills/carla-dataset-capture/SKILL.md) |
| Design a scene | [Edit routes](docs/USER_GUIDE.md#route-editor) · [Add traffic](docs/TRAFFIC_FLOW.md#compose-a-scene) · [Pedestrian occlusion](docs/PEDESTRIAN_OCCLUSION.md#scene-and-rerun-instructions) |
| Configure sensors | [Ray-traced lenses](docs/RT_LENS.md#configuration-and-data-access) · [Surround view and IPM](docs/SENSOR_CAMERAS.md#surround-view-and-ipm) · [LiDAR and V2X](docs/SENSOR_LIDAR_NAV_V2X.md) |
| Scale up | [Long recordings](docs/S1_CAPTURE.md) · [Queue and resume jobs](docs/S2_BATCH.md#run-and-resume) · [Parallel servers](docs/S2_PARALLEL.md#usage) |
| Read recordings | [Python reader](docs/RECORDING_READER.md) · [File layout and coordinates](docs/USER_GUIDE.md#data-format) · [Recover partial data](docs/RECORDING_READER.md#read-an-interrupted-recording) |
| Review results | [Pedestrian crossing](docs/PEDESTRIAN_CROSSING.md) · [Town10HD batch](docs/TOWN10HD_BATCH.md) · [Occlusion comparison](docs/TOWN10HD_RENDER_AB.md) · [First release](docs/P0_FUNCTIONAL_REVIEW.md) |
| Extend the toolkit | [Architecture](docs/ARCHITECTURE.md) · [Developer guide](docs/DEVELOPER.md) · [Migration checklist](TODO.md) |

Strict routes and the route editor need the release's `PythonAPI/carla/agents` package on the client. Set `CARLA_ROOT` locally or add the directory containing `agents` to `PYTHONPATH`.

## Project

Part of [CarlaFLCAV](https://github.com/SIAT-INVS/CarlaFLCAV). Built on [CARLA](https://carla.org/), [CARLA ROS Bridge](https://github.com/carla-simulator/ros-bridge) and [CARLA_INVS](https://github.com/zijianzhang/CARLA_INVS). [GPL-3.0](LICENSE) · [Report an issue](https://github.com/KevinLADLee/carla_dataset_tools/issues)

<details>
<summary>Cite this work</summary>

```bibtex
@article{wang2022federated,
  title={Federated deep learning meets autonomous vehicle perception: Design and verification},
  author={Wang, Shuai and Li, Chengyang and Ng, Derrick Wing Kwan and Eldar, Yonina C and Poor, H Vincent and Hao, Qi and Xu, Chengzhong},
  journal={IEEE network},
  volume={37},
  number={3},
  pages={16--25},
  year={2022},
  publisher={IEEE}
}
```

</details>
