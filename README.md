# CARLA Dataset Tools

Record synchronized camera, LiDAR, radar and V2X data in **CARLA 1.0**. Check the drive in a video or export labels for KITTI Object and YOLO.

[简体中文](README_CN.md) · [User guide](docs/USER_GUIDE.md) · [Troubleshooting](docs/USER_GUIDE.md#troubleshooting)

## Install once

On Linux x86_64 with a Vulkan GPU, Python 3.12 and `uv`, [install CARLA 1.0, AdditionalMaps and the Python packages](docs/USER_GUIDE.md#installation).

## Record, verify and preview

Run this from the repository root with ports 3470–3473 free. `uv` uses the project’s `.venv` automatically.

```bash
uv run demo.py
```

**Open `preview.mp4` at the path printed on the last line.** You'll see the front camera and roof LiDAR side by side. The demo starts and stops CARLA, records three simulated seconds in Town01 at 20 Hz and verifies all 60 frame groups.

Each run gets a new folder under `raw_data/`. The video, `capture.yaml`, [sensor files and calibration](docs/USER_GUIDE.md#data-format) stay together.

**Try five seconds in heavy rain**

```bash
uv run demo.py --duration 5 --weather HardRainNoon
```

Use `--map Town02_Opt` to change towns or `--port 3500` to use ports 3500–3503.

## Common tasks

| I want to… | Start here |
| --- | --- |
| Choose a sensor setup | [Browse 13 profiles](config/profiles/) or run `uv run tools/config_list.py` |
| Record my own scene | [Edit a YAML file or connect to a dedicated server](docs/USER_GUIDE.md#record-a-scene) |
| Check a recording or replay it | [Verify frames, check alignment and render a video](docs/USER_GUIDE.md#inspect-a-recording) |
| Export labels | [KITTI Object](docs/USER_GUIDE.md#kitti-object) · [YOLOv5](docs/USER_GUIDE.md#yolov5-format) |
| Test all 17 sensor types | [Run the one-second test](docs/SENSOR_ACCEPTANCE.md#all-sensor-smoke-test) on a ray-tracing GPU |
| Run multiple scenes | [Queue and resume jobs](docs/S2_BATCH.md#run-and-resume) · [Parallel servers](docs/S2_PARALLEL.md#usage) |

<details>
<summary>More guides, examples and test results</summary>

## Choose a workflow

| Goal | Guides and examples |
| --- | --- |
| Get started | [User guide](docs/USER_GUIDE.md) · [Customize a YAML file](docs/CAPTURE_HANDOFF.md#routine-use) · [Capture skill](.agents/skills/carla-dataset-capture/SKILL.md) |
| Design a scene | [Edit routes](docs/USER_GUIDE.md#route-editor) · [Add traffic](docs/TRAFFIC_FLOW.md#compose-a-scene) · [Pedestrian occlusion](docs/PEDESTRIAN_OCCLUSION.md#scene-and-rerun-instructions) |
| Configure sensors | [Ray-traced lenses](docs/RT_LENS.md#configuration-and-data-access) · [Surround view and IPM](docs/SENSOR_CAMERAS.md#surround-view-and-ipm) · [LiDAR and V2X](docs/SENSOR_LIDAR_NAV_V2X.md) |
| Record for longer | [Long recordings](docs/S1_CAPTURE.md) |
| Read recordings | [Python reader](docs/RECORDING_READER.md) · [File layout and coordinates](docs/USER_GUIDE.md#data-format) · [Recover partial data](docs/RECORDING_READER.md#read-an-interrupted-recording) |
| Review results | [Pedestrian crossing](docs/PEDESTRIAN_CROSSING.md) · [Town10HD batch](docs/TOWN10HD_BATCH.md) · [Occlusion comparison](docs/TOWN10HD_RENDER_AB.md) · [First release](docs/P0_FUNCTIONAL_REVIEW.md) |
| Extend the toolkit | [Architecture](docs/ARCHITECTURE.md) · [Developer guide](docs/DEVELOPER.md) · [Migration checklist](TODO.md) |

Strict routes and the route editor need the release's `PythonAPI/carla/agents` package on the client. Set `CARLA_ROOT` locally or add the directory containing `agents` to `PYTHONPATH`.

</details>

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
