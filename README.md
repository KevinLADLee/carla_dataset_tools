# 🚗 CARLA Dataset Tools

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![CARLA](https://img.shields.io/badge/CARLA-1.0-orange.svg)](https://carla.org/)
[![License](https://img.shields.io/badge/License-GPL%203.0-blue.svg)](LICENSE)

[Chinese version](README_CN.md)

> 📦 A comprehensive data collection and labeling toolkit for CARLA Simulator

Data collection and labeling tools for [CARLA Simulator](https://carla.org/). This toolkit provides an efficient pipeline for generating high-quality autonomous driving datasets with support for multiple sensor types and standard dataset formats.

This branch targets **CARLA 1.0**. The 13 shipped profiles span four maps. Live tests validate 17 sensor types, including [ray-traced fisheye RGB, distance and instance cameras](docs/RT_LENS.md), HSS LiDAR and DVS. [Acceptance criteria and commands](TODO.md) · [First release review](docs/P0_FUNCTIONAL_REVIEW.md) · [Lossless RT distance storage and benchmarks](docs/RT_DISTANCE_STORAGE.md)

Run `.venv/bin/python tests/smoke_all_sensors.py` to start a dedicated local server, capture all 17 supported sensor types together for one simulated second and verify every frame. The command emits a JSON report. [Setup and offline replay](docs/SENSOR_ACCEPTANCE.md#all-sensor-smoke-test)

Vehicle poses and world labels use right-handed coordinates. Camera poses use optical axes (right, down, forward), including new DVS recordings. Route files and the RSU's `infrastructure_metadata.json` use native CARLA coordinates. [Coordinate checks and existing recordings](docs/CARLA_1_0_REVIEW.md)

🌟 This work is part of the [**CarlaFLCAV**](https://github.com/SIAT-INVS/CarlaFLCAV) project. Feel free to give us a star!

---

## ✨ Key Features

- **Multi-Sensor Support**: RGB Camera, Semantic Segmentation, LiDAR, Semantic LiDAR, Radar, IMU, GNSS
- **V2X Communication**: Vehicle-to-Everything (V2X) sensor support for V2V and V2I scenarios
  - V2X CAM sensors (ETSI standard) for automatic message generation
  - V2X Custom sensors for manual message broadcasting
  - Realistic wireless channel modeling with path loss simulation
- **Infrastructure Support**: Roadside unit (RSU) simulation for V2X scenarios
  - Static infrastructure actors with sensor attachment
  - One-way message broadcasting from infrastructure to vehicles
  - Support for V2I (Vehicle-to-Infrastructure) communication
- **Label export** supports KITTI Object and YOLO TXT
- **Flexible Configuration**: YAML-based configuration with validation
- **Route Editor**: Interactive tool for creating custom vehicle routes with topology-aware path planning
- **BEV Map Capture**: Tool for generating bird's-eye view maps of entire CARLA maps
- **Synchronized Recording**: Synchronized multi-vehicle and multi-sensor data collection
- **Visualization Tools**: Built-in point cloud and data visualization utilities
- **Autopilot Integration**: Automatic vehicle control using CARLA's traffic manager

---

## 🚀 Quick Start with CARLA 1.0

Run these commands from the root of this repository on Linux x86_64. Set `CARLA_ROOT` to the extracted CARLA 1.0 package.

```bash
export CARLA_ROOT="$(realpath ../CARLA_1.0/Carla-1.0-Linux-Shipping)"
```

Strict waypoint following and the route editor use the matching `PythonAPI/carla/agents` from the CARLA 1.0 release. The wheel alone omits these modules. For remote servers, set `CARLA_ROOT` on the client or copy the release’s `agents` directory to the client and add its parent to `PYTHONPATH`.

For a fresh installation, create the virtual environment with uv, install the wheel bundled with the server and install the matching map pack once.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt \
  "$CARLA_ROOT/PythonAPI/carla/dist/carla-1.0-cp312-cp312-linux_x86_64.whl"
python3 "$CARLA_ROOT/Tools/carla_pack.py" install ../AdditionalMaps_1.0.tar.gz --server "$CARLA_ROOT"
```

For a production recording, run `.venv/bin/python data_recorder.py --profile pedestrian_occlusion --launch-server`. The recorder starts an isolated Epic server, loads the visibility settings, archives the launch parameters and closes the server after recording. Use `.venv/bin/python tools/town10hd_batch.py OUTPUT --launch-server` for a batch with the same settings. For a manually managed server, install the settings in an isolated user directory. [Town10HD comparison and acceptance criteria](docs/TOWN10HD_RENDER_AB.md)

```bash
render_dir=$(mktemp -d)
install -D config/rendering/visibility.ini "$render_dir/Saved/Config/Linux/Engine.ini"
"$CARLA_ROOT/CarlaUnreal.sh" -RenderOffScreen -quality-level=Epic "-UserDir=$render_dir" \
  '-ExecCmds=r.PathTracing.MaxFramePassCount 64,carla.RTLens.SyncModeBlockingReadback 1'
```

The default recorder saves every simulation tick. With a 0.05 s step, sensors sample at 20 Hz of simulation time. Rendering and writing may take longer than 50 ms per frame. The server command enables blocking readback for ray-traced lenses. [Sensor acceptance](docs/SENSOR_ACCEPTANCE.md)

In a second terminal at the repository root, run the smoke test. It loads `Town01_Opt` and prints the two recording directories under `raw_data/` with their verified frame IDs.

```bash
.venv/bin/python tests/smoke_recording.py --port 2000
```

To check a recording or batch offline, run `.venv/bin/python tests/test_sensor_data_format.py --data-dir PATH -v`. For sensors with different periods, see the [mixed-rate capture test](tests/smoke_multirate.py).

The recorder publishes index checkpoints every 200 complete frame groups by default. Set `recording.index_segment_frames` to change the interval. [RecordingReader](docs/RECORDING_READER.md) streams selected sensors by actor, absolute frame or simulation time window. See the [one-hour capture configuration](config/examples/long_capture.yaml) and [interruption recovery procedure](docs/S1_CAPTURE.md).

### Generate, edit and verify a capture

The first two commands create and validate a standalone YAML offline. The default request records front RGB and roof LiDAR at 20 Hz for 10 seconds in Town12 with heavy rain at night and five background vehicles. The third command saves a separate five-second version. To run the original request, choose four consecutive free ports and use the remaining commands.

```sh
.venv/bin/python tools/config_capture.py capture.yaml
.venv/bin/python tools/config_validate.py capture.yaml
.venv/bin/python tools/config_capture.py short.yaml --from-config capture.yaml --duration 5

mkdir -p raw_data
out=$(mktemp -d "$PWD/raw_data/capture-XXXXXXXX")
.venv/bin/python data_recorder.py --config capture.yaml --output-root "$out" --port 3470 --launch-server
.venv/bin/python tools/verify_recording.py "$out"/record_* --config capture.yaml
```

Check that both commands exit with code 0 and the JSON report contains `passed=true`. Use `.venv/bin/python tools/verify_recording.py --batch BATCH_DIR` for a published Town10HD batch. See the [handoff checks](docs/CAPTURE_HANDOFF.md) and [project skill](.agents/skills/carla-dataset-capture/SKILL.md).

### Town10HD traffic flow

Use [town10hd_population.yaml](config/examples/town10hd_population.yaml) for eight background vehicles within 85 m and twelve pedestrians within 70 m of the first rig at spawn time. Set `count`, `radius_m` and `seed` independently under `other_vehicles` and `pedestrians`. Traffic Manager and the native walker controllers handle motion. See the [seeded capture checks](docs/TRAFFIC_POPULATION.md).

Use [town10hd_flow.yaml](config/examples/town10hd_flow.yaml) with the standard capture command for 24 seconds of moving traffic, four crossing pedestrians and native signal cycles. Occlusion occurs naturally. Daily captures collect no physics rays. To verify the first visible frame after an occlusion, use the [separate QA tool](docs/OCCLUSION_QA.md) with the same YAML.

## Queue multiple capture YAMLs

Submit the two self-contained files from the example above to a new directory. Each position gets its own job ID and a default budget of two attempts. The example starts a dedicated server for each attempt. To reuse one dedicated server throughout the batch, use `--host HOST --port PORT` instead of the launch option.

```sh
.venv/bin/python tools/capture_batch.py raw_data/queue01 capture.yaml short.yaml --port 3650 --launch-server
.venv/bin/python tools/capture_batch.py raw_data/queue01 --status
.venv/bin/python tools/capture_batch.py raw_data/queue01 --wait-lock 180
.venv/bin/python tools/verify_recording.py raw_data/queue01 --batch
```

The third command resumes from frozen requests, rechecks completed recordings and uses only the remaining attempts for unfinished jobs. The batch is published once all jobs pass. [Recovery and acceptance tests](docs/S2_BATCH.md)

To run two dedicated CARLA servers in parallel, start them on RPC ports 3670 and 3680. Each instance reserves four consecutive ports including its own Traffic Manager. Use a new output directory.

```sh
.venv/bin/python tools/capture_batch.py raw_data/pool01 capture.yaml short.yaml --ports 3670 3680 --start-interval 4
.venv/bin/python tools/capture_batch.py raw_data/pool01 --wait-lock 180
.venv/bin/python tools/verify_recording.py raw_data/pool01 --batch
```

Recovery restores the original instance settings. Parallel recordings also check the live world ID, map, weather and per-frame file hashes. [Server isolation, recovery and capacity measurements](docs/S2_PARALLEL.md)

---

## Render a recording preview

Run `.venv/bin/python tools/preview_recording.py` for the latest complete run, or pass a recording directory. The tool writes a 1440×810, 24 fps H.264 film to `preview.mp4` inside that directory. It reads the recorded frame indices, sensor files and vehicle telemetry offline. The default view pairs RGB and a range-colored point cloud when available.

```bash
.venv/bin/python tools/preview_recording.py raw_data/record_YYYY_MMDD_HHMM --actor ego_vehicle --primary fisheye_front --secondary hss_lidar
```

The default reel covers the full simulation in up to 15 seconds and slows very short runs for inspection. Use `--max-seconds` for a different cap, `--full` for simulation-speed playback, and `-o` to choose the MP4 destination. Sensor and actor names come from the archived `capture.yaml`.

Check raw label inputs for a recording or batch with `python data_label.py PATH --with-world`. Use `python tools/preview_recording.py PATH --list` to list production recordings. [Frame pairing and occlusion regression](docs/TOWN10HD_BATCH.md#labels-and-missing-frames)

### Town10HD surround demo

Start the server with the [Epic offscreen settings](AGENTS.md), then run `.venv/bin/python data_recorder.py --profile surround_demo`. The downtown rig records six synchronized 64-sample ray-traced fisheyes at 20 Hz, HSS LiDAR and independent nadir RGB/depth references. Run `.venv/bin/python tools/preview_recording.py --full` to replay the latest run with the six source images and their stitched ground plane. The same layout supports four perimeter-mounted fisheyes with explicit Kannala–Brandt calibration and a recorded vehicle footprint.

Append `--export-ipm NEW_DIRECTORY` to save every master frame as a 500 × 500 RGBA PNG at 4 cm/pixel. The top of each PNG is vehicle forward. Alpha masks the vehicle and areas outside the calibrated views. The export includes frame IDs, simulator timestamps and a per-pixel camera count.

## 📚 Documentation

### For Users

**[User Guide](docs/USER_GUIDE.md)** - Complete installation and usage guide

- Installation and prerequisites
- Recording data with different profiles
- **Route Editor** - Create custom vehicle routes interactively
- Generating KITTI Object and YOLO TXT labels
- Data visualization
- Troubleshooting

[User guide in Chinese](docs/USER_GUIDE_CN.md)

### For Developers

[Capture architecture and Python examples](docs/ARCHITECTURE.md) cover scene hooks, sensor writers, batch scheduling and offline verification.

**[Developer Guide](docs/DEVELOPER.md)** - Technical documentation for developers

- Architecture overview
- Configuration system details (maps, weather, sensors)
- API reference
- Extending the toolkit
- Development workflow

[Developer guide in Chinese](docs/DEVELOPER_CN.md)

---

## ⚙️ Configuration Profiles

Pre-configured profiles for different dataset styles:

- **`default`** - General purpose with multiple vehicles and sensors
- **`kitti`** - KITTI-style (Velodyne HDL-64E, standard cameras)
- **`argoverse`** - Argoverse-style with ring cameras
- **`simple`** - Minimal configuration for testing
- **`fisheye_hss`** — Record three synchronized frames of 640 × 480 fisheye RGB and 128-channel hybrid solid-state LiDAR on a GPU with hardware ray tracing.
- **`route_example`** - Demonstrates vehicle route following feature
- **`v2x_test`** - V2X communication testing (V2V and V2I scenarios)
- **`bev`** - Bird's-eye view camera configuration for map capture
- **`cosmos`** - Front RGB and semantic segmentation
- **`full_sensors_test`** - Twelve synchronized streams on one vehicle
- **[`surround_demo`](docs/SENSOR_CAMERAS.md#surround-view-and-ipm)** - Six fisheye views, HSS LiDAR and overhead references
- **[`pedestrian_crossing`](docs/PEDESTRIAN_CROSSING.md)** - Crossing pedestrians and a parked ego vehicle
- **[`pedestrian_occlusion`](docs/PEDESTRIAN_OCCLUSION.md)** - Moving ego vehicle, background traffic and crossing pedestrians

```bash
# List available profiles
.venv/bin/python tools/config_list.py

# Validate a configuration offline
.venv/bin/python tools/config_validate.py --profile kitti
```

See [Developer Guide](docs/DEVELOPER.md) for complete configuration reference.

---

## 📊 Dataset Formats

- **KITTI Object Detection** - 3D bounding boxes with calibration
- **YOLOv5** - 2D bounding box annotations
- **Argoverse** - Ring camera setup (experimental)

---

## 🔧 Prerequisites

- **CARLA Simulator** 1.0 with the 1.0 AdditionalMaps pack
- **Python** 3.12 with the matching `carla` wheel from the simulator package
- **Verified environment** Linux x86_64 with a GPU for offscreen rendering

> Download CARLA: [https://github.com/carla-simulator/carla/releases](https://github.com/carla-simulator/carla/releases)

---

## 📁 Project Structure

```
carla_dataset_tools/
├── config/             # YAML, capture requests and process options
├── recorder/           # World clock, actors, sensors and index commits
├── batch/              # Serial and parallel scheduling, retry and resume
├── core/               # Publication, offline reading, verification and geometry
├── tools/              # Commands, quality checks and previews
├── label_tools/        # Downstream labeling
├── routes/             # Route definitions
├── docs/               # Architecture, usage and acceptance results
└── data_recorder.py    # Single recording CLI
```

---

## 🤝 Contributing

Contributions are welcome! Areas for contribution:

- Additional dataset format support (nuScenes, Waymo, etc.)
- Enhanced documentation and examples
- Bug fixes and performance improvements
- New sensor types or features

Please submit pull requests to the main repository.

---

## 📖 Citation

If you use this tool in your research, please cite:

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

---

## 🙏 Acknowledgements

This project builds upon:

- [**CARLA Simulator**](https://carla.org/) - Open-source autonomous driving simulator
- [**CARLA ROS Bridge**](https://github.com/carla-simulator/ros-bridge) - ROS integration for CARLA
- [**CARLA_INVS**](https://github.com/zijianzhang/CARLA_INVS) - Infrastructure and vehicle simulation

---

## 📄 License

This project is licensed under the GNU General Public License v3.0 - see the [LICENSE](LICENSE) file for details.

---

## 📮 Contact & Support

- **Issues**: [GitHub Issues](https://github.com/KevinLADLee/carla_dataset_tools/issues)
- **Project**: [CarlaFLCAV](https://github.com/SIAT-INVS/CarlaFLCAV)
- **Documentation**: [User Guide](docs/USER_GUIDE.md) | [Developer Guide](docs/DEVELOPER.md)

---

<div align="center">

**⭐ If this project helps your research, please give us a star! ⭐**

[🏠 Home](https://github.com/KevinLADLee/carla_dataset_tools) • [📖 User Guide](docs/USER_GUIDE.md) • [🔧 Developer Guide](docs/DEVELOPER.md) • [🐛 Report Bug](https://github.com/KevinLADLee/carla_dataset_tools/issues)

</div>
