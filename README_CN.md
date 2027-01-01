# 🚗 CARLA 数据集工具

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![CARLA](https://img.shields.io/badge/CARLA-1.0-orange.svg)](https://carla.org/)
[![License](https://img.shields.io/badge/License-GPL%203.0-blue.svg)](LICENSE)

[English version](README.md)

> 📦 一套完整的 CARLA 仿真器数据采集与标注工具

用于 [CARLA 仿真器](https://carla.org/) 的数据采集和标注工具。本工具包提供了高效的流水线,用于生成高质量的自动驾驶数据集,支持多种传感器类型和标准数据集格式。

本分支只支持 **CARLA 1.0**。13 个内置配置覆盖四张地图。17 种传感器通过实录解码验收，包括[光追鱼眼 RGB、距离与实例相机](docs/RT_LENS_CN.md)、混合固态 LiDAR 和 DVS。[验收标准与复跑命令](TODO.md) · [首版功能审查](docs/P0_FUNCTIONAL_REVIEW_CN.md) · [RT 距离图无损压缩与性能对比](docs/RT_DISTANCE_STORAGE_CN.md)

从项目根目录运行 `.venv/bin/python tests/smoke_all_sensors.py`，自动启动本地服务，在同一仿真秒内录制全部 17 类传感器并逐帧验收，输出 JSON 报告。[运行要求与离线复验](docs/SENSOR_ACCEPTANCE_CN.md#全传感器一秒回归)

车辆位姿和世界标签使用右手坐标系。相机位姿采用右、下、前的光学坐标轴，新录制的 DVS 也遵循此约定。路线文件和路侧单元的 `infrastructure_metadata.json` 使用 CARLA 原生坐标。[坐标核对与旧实录注意事项](docs/CARLA_1_0_REVIEW_CN.md)

🌟 本项目是 [**CarlaFLCAV**](https://github.com/SIAT-INVS/CarlaFLCAV) 项目的一部分。欢迎给我们点个 Star!

---

## ✨ 核心特性

- **多传感器支持**: RGB 相机、语义分割、激光雷达、语义激光雷达、毫米波雷达
- **标注导出**支持 KITTI Object 和 YOLO TXT
- **灵活配置**: 基于 YAML 的配置系统及验证
- **路线编辑器**: 交互式工具,用于创建具有拓扑感知路径规划的自定义车辆路线
- **路侧单元支持**: 支持 V2X 场景的路侧设备 (RSU) 仿真
- **同步录制**: 多车辆和多传感器的同步数据采集
- **可视化工具**: 内置点云和数据可视化工具
- **自动驾驶集成**: 使用 CARLA 交通管理器的自动车辆控制

---

## 🚀 CARLA 1.0 快速开始

以下命令从本仓库根目录运行，适用于 Linux x86_64。先将 `CARLA_ROOT` 指向解压好的 CARLA 1.0 主包。

```bash
export CARLA_ROOT="$(realpath ../CARLA_1.0/Carla-1.0-Linux-Shipping)"
```

严格路线跟随和路线编辑器会使用 CARLA 1.0 发行包中的 `PythonAPI/carla/agents`，wheel 未包含这些模块。连接远程服务器时，请在客户端设置 `CARLA_ROOT`，或把同版本的 `agents` 目录复制到客户端并将其父目录加入 `PYTHONPATH`。

首次安装时，用 uv 创建虚拟环境并安装发行包自带的 wheel，再为新解压的服务端安装一次配套地图包。

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt \
  "$CARLA_ROOT/PythonAPI/carla/dist/carla-1.0-cp312-cp312-linux_x86_64.whl"
python3 "$CARLA_ROOT/Tools/carla_pack.py" install ../AdditionalMaps_1.0.tar.gz --server "$CARLA_ROOT"
```

正式采集可运行 `.venv/bin/python data_recorder.py --profile pedestrian_occlusion --launch-server`。录制器启动独占的 Epic 服务，载入可见性修正，归档渲染配置并在结束后关闭服务。批量采集可使用 `.venv/bin/python tools/town10hd_batch.py OUTPUT --launch-server` 固定同一份渲染配置。手工启动专用服务时，在独立用户目录安装以下配置。[Town10HD 对照与验收标准](docs/TOWN10HD_RENDER_AB_CN.md)

```bash
render_dir=$(mktemp -d)
install -D config/rendering/visibility.ini "$render_dir/Saved/Config/Linux/Engine.ini"
"$CARLA_ROOT/CarlaUnreal.sh" -RenderOffScreen -quality-level=Epic "-UserDir=$render_dir" \
  '-ExecCmds=r.PathTracing.MaxFramePassCount 64,carla.RTLens.SyncModeBlockingReadback 1'
```

默认录制每个仿真步。步长设为 0.05 秒时，采样率为仿真时间的 20 Hz，每帧的渲染和写盘可以超过 50 毫秒。上述启动命令为光追镜头启用阻塞回读。[传感器验收](docs/SENSOR_ACCEPTANCE_CN.md)

在第二个终端从仓库根目录运行三帧验收。脚本会加载 `Town01_Opt`，结束时打印 `raw_data/` 下两个录制目录和已核对的帧号。

```bash
.venv/bin/python tests/smoke_recording.py --port 2000
```

离线逐帧检查单段或批次时，运行 `.venv/bin/python tests/test_sensor_data_format.py --data-dir 路径 -v`。多种采样周期共用同一世界时钟的示例见[混合采样实录测试](tests/smoke_multirate.py)。

长时采集默认每 200 个完整帧组提交一次索引。可在 YAML 中设置 `recording.index_segment_frames`。用 [RecordingReader](docs/RECORDING_READER_CN.md) 按主体、传感器、绝对帧或仿真时间窗读取。参见[一小时采集配置](config/examples/long_capture.yaml)和[长时验收与中断恢复](docs/S1_CAPTURE_CN.md)。

### 生成、修改和核验采集任务

只要配置时运行前两条。默认生成 Town12 雨夜、1 辆自车、5 辆背景车、前视 RGB 和车顶 LiDAR，按 20 Hz 录 10 秒。第三条另存 5 秒版本。需要实录时选择连续四个空闲端口，用下面的命令启动独占服务并核验原始数据。

```sh
.venv/bin/python tools/config_capture.py capture.yaml
.venv/bin/python tools/config_validate.py capture.yaml
.venv/bin/python tools/config_capture.py short.yaml --from-config capture.yaml --duration 5

mkdir -p raw_data
out=$(mktemp -d "$PWD/raw_data/capture-XXXXXXXX")
.venv/bin/python data_recorder.py --config capture.yaml --output-root "$out" --port 3470 --launch-server
.venv/bin/python tools/verify_recording.py "$out"/record_* --config capture.yaml
```

离线核验输出 JSON。录制和核验均返回 0 且 `passed=true` 表示通过。检查已发布的 Town10HD 批次可用 `.venv/bin/python tools/verify_recording.py --batch 批次目录`。详见[复跑、错误定位与实测](docs/CAPTURE_HANDOFF_CN.md)和[项目技能](.agents/skills/carla-dataset-capture/SKILL.md)。

### Town10HD 基础交通流

要自动生成交通流，使用 [town10hd_population.yaml](config/examples/town10hd_population.yaml)。以下两行分别请求 8 辆背景车和 12 名行人。半径以 `actors[0]` 的出生位置为圆心。官方 Traffic Manager 和行人控制器负责运动，无需手写行人路线。[配置与复现实测](docs/TRAFFIC_POPULATION_CN.md)

```yaml
other_vehicles: {count: 8, radius_m: 85, seed: 17}
pedestrians: {count: 12, radius_m: 70, seed: 73}
```

将上方录制和核验命令中的 `capture.yaml` 换成 [town10hd_flow.yaml](config/examples/town10hd_flow.yaml)，使用新的输出目录。示例在 24 秒内采集移动自车、背景车、四名过街行人和路口灯态。遮挡由交通流自然产生，日常采集不发射验收射线。需要独立判断遮挡后首帧身份时，用同一份 YAML 运行[专项工具](docs/OCCLUSION_QA_CN.md)。[基础交通流配置](docs/TRAFFIC_FLOW_CN.md)

## 单实例与多实例批量采集

使用上面的两份自包含 YAML 和新的输出目录。每项有独立任务编号，首次失败后默认最多重试一次。示例由录制器为每次尝试启动独占服务。若已有专用服务，可改用 `--host HOST --port PORT`，整个批次复用同一个进程。

```sh
.venv/bin/python tools/capture_batch.py raw_data/queue01 capture.yaml short.yaml --port 3650 --launch-server
.venv/bin/python tools/capture_batch.py raw_data/queue01 --status
.venv/bin/python tools/capture_batch.py raw_data/queue01 --wait-lock 180
.venv/bin/python tools/verify_recording.py raw_data/queue01 --batch
```

第三条命令从原目录恢复，已完成的任务会重新核验，未完成的任务按剩余次数执行。全部通过后才发布正式批次。[任务状态、重试规则和实录验收](docs/S2_BATCH_CN.md)

如果已有两个专用服务分别监听 3670 和 3680，可并行提交，按需错开任务启动时间。

```sh
.venv/bin/python tools/capture_batch.py raw_data/pool01 capture.yaml short.yaml --ports 3670 3680 --start-interval 4
.venv/bin/python tools/capture_batch.py raw_data/pool01 --wait-lock 180
.venv/bin/python tools/verify_recording.py raw_data/pool01 --batch
```

每个实例独占从 RPC 到 RPC + 3 的四个端口。重启时调度器会读取原实例设置。并行录制额外核对世界 ID、实际地图天气和逐帧文件摘要。[服务隔离、故障恢复和容量对照](docs/S2_PARALLEL_CN.md)

---

## 生成录制回放

在仓库根目录运行。第一条命令选择最近一次完整录制，第二条命令指定录制目录、演员和两路传感器。

```bash
.venv/bin/python tools/preview_recording.py
.venv/bin/python tools/preview_recording.py raw_data/record_YYYY_MMDD_HHMM --actor ego_vehicle --primary fisheye_front --secondary hss_lidar
```

输出为该录制目录的 `preview.mp4`（1440×810、24 fps、H.264）。渲染直接读取磁盘上的主索引、演员索引和传感器文件，无需启动 CARLA 或图形窗口。默认从所选演员中优先选取鱼眼或 RGB 以及点云，点云以传感器坐标绘制，颜色表示距离。车辆状态表提供实际车速、油门、制动和轨迹。

默认预览覆盖整段录制，长片压缩至 15 秒，短于 3 秒的片段会慢放。画面显示真实仿真时间和回放倍率；展示视角绕点云旋转。用 `--max-seconds 30` 调整展示时长上限，`--full` 按仿真速度播放全程，`-o /path/to/demo.mp4` 指定输出。传感器名与演员名可在归档的 `capture.yaml` 中查看。显式传入部分完成的录制时，只回放主索引中已提交的帧。

用 `python data_label.py 目录 --with-world` 核对录制或批次的标注输入，用 `python tools/preview_recording.py 目录 --list` 列出正式录制。[缺帧与遮挡回归实测](docs/TOWN10HD_BATCH_CN.md#标注读取与缺帧回归)

### Town10HD 六路环视演示

`surround_demo` 在 Town10HD_Opt 的市中心道路上以 20 Hz 采集。车身四周六台光追鱼眼采用 64 samples/pixel 和同步回读，另存 HSS 点云及验收用的俯拍 RGB 和深度。启动服务时使用 [离屏 Epic 配置](AGENTS.md#local-environment)。

```sh
.venv/bin/python data_recorder.py --profile surround_demo
.venv/bin/python tools/preview_recording.py --full
```

自动回放把四路或六路环视鱼眼与同帧地面 IPM 并排显示。支持车身周边安装、有显式 Kannala–Brandt 内参和车身轮廓的对外镜头。要导出全部 500 × 500 的透明底 IPM，在回放命令后加 `--export-ipm 新目录`。每像素 4 cm，车头朝上。目录中的 `index.csv` 保留源帧号和时间戳，`coverage.png` 每个像素的数值是可观测该地面的镜头数。[覆盖、接缝与俯拍对照验收](docs/SENSOR_CAMERAS_CN.md#环视鱼眼与地面-ipm-验收)

行人过街使用 `pedestrian_crossing` 配置。官方控制器驱动行人走到街对侧，采集车同步记录六路鱼眼和 HSS。验收通过后用 `tools/preview_recording.py 录制目录 --crossing --full` 生成带行人局部放大、轨迹和原始点云的回放。[配置、验收与实录](docs/PEDESTRIAN_CROSSING_CN.md)

## 📚 文档

### 用户文档

**[用户指南](docs/USER_GUIDE_CN.md)** - 完整的安装和使用指南

- 安装和前置要求
- 使用不同配置文件录制数据
- **路线编辑器** - 交互式创建自定义车辆路线
- 生成 KITTI Object 和 YOLO TXT 标签
- 数据可视化
- 故障排除

**[User Guide (English)](docs/USER_GUIDE.md)** - Complete installation and usage guide

### 开发者文档

[采集架构与 Python 接口](docs/ARCHITECTURE_CN.md)涵盖场景控制、传感器扩展、批次调度和离线核验。

**[开发者指南](docs/DEVELOPER_CN.md)** - 开发者技术文档

- 架构概述
- 配置系统详解 (地图、天气、传感器)
- API 参考
- 扩展工具包
- 开发工作流

**[Developer Guide (English)](docs/DEVELOPER.md)** - Technical documentation for developers

---

## ⚙️ 配置文件

不同数据集风格的预配置文件:

- **`default`** - 多车辆和传感器的通用配置
- **`kitti`** - KITTI 风格 (Velodyne HDL-64E, 标准相机)
- **`argoverse`** - Argoverse 风格环形相机
- **`simple`** - 测试用最小配置
- **`fisheye_hss`** — 在支持硬件光线追踪的 GPU 上同步录制三帧 640 × 480 鱼眼 RGB 和 128 线混合固态点云。
- **`route_example`** - 演示车辆路线跟随功能
- **`v2x_test`** - 车车及车路通信
- **`bev`** - 地图俯视相机
- **`cosmos`** - 前视 RGB 和语义分割
- **`full_sensors_test`** - 单车 12 路同步观测
- **[`surround_demo`](docs/SENSOR_CAMERAS_CN.md#环视鱼眼与地面-ipm-验收)** - 六路鱼眼、HSS 和俯拍参考
- **[`pedestrian_crossing`](docs/PEDESTRIAN_CROSSING_CN.md)** - 静止自车与过街行人
- **[`pedestrian_occlusion`](docs/PEDESTRIAN_OCCLUSION_CN.md)** - 移动自车、背景车与过街行人

```bash
# 列出可用配置文件
.venv/bin/python tools/config_list.py

# 离线验证配置
.venv/bin/python tools/config_validate.py --profile kitti
```

完整配置参考请查看[开发者指南](docs/DEVELOPER_CN.md)。

---

## 📊 数据集格式

- **KITTI 对象检测** - 3D 边界框和标定
- **YOLOv5** - 2D 边界框标注
- **Argoverse** - 环形相机设置 (实验性)

---

## 🔧 环境要求

- **CARLA 仿真器** 1.0 和配套的 AdditionalMaps 1.0 地图包
- **Python** 3.12 和主包自带的 `carla` 1.0 wheel
- **已验证环境** Linux x86_64，使用 GPU 离屏渲染

> 下载 CARLA: [https://github.com/carla-simulator/carla/releases](https://github.com/carla-simulator/carla/releases)

---

## 📁 项目结构

```
carla_dataset_tools/
├── config/             # YAML、采集请求与进程选项
├── recorder/           # 单世界驱动、主体与传感器、索引提交
├── batch/              # 串并行调度、失败重试与恢复
├── core/               # 发布清单、离线读取、核验与几何类型
├── tools/              # 命令行、专项质检与预览
├── label_tools/        # 下游标注
├── routes/             # 路线定义
├── docs/               # 架构、使用方法与验收记录
└── data_recorder.py    # 单次采集命令
```

---

## 🤝 参与贡献

欢迎贡献! 贡献方向:

- 额外的数据集格式支持 (nuScenes, Waymo 等)
- 增强文档和示例
- 错误修复和性能改进
- 新的传感器类型或功能

请向主代码库提交拉取请求。

---

## 📖 引用说明

如果您在研究中使用本工具,请引用:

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

## 🙏 致谢

本项目基于以下优秀工作:

- [**CARLA Simulator**](https://carla.org/) - 开源自动驾驶仿真器
- [**CARLA ROS Bridge**](https://github.com/carla-simulator/ros-bridge) - CARLA 的 ROS 集成
- [**CARLA_INVS**](https://github.com/zijianzhang/CARLA_INVS) - 基础设施和车辆仿真

---

## 📄 许可证

本项目采用 GNU 通用公共许可证 v3.0 - 详见 [LICENSE](LICENSE) 文件。

---

## 📮 联系与支持

- **问题反馈**: [GitHub Issues](https://github.com/KevinLADLee/carla_dataset_tools/issues)
- **项目主页**: [CarlaFLCAV](https://github.com/SIAT-INVS/CarlaFLCAV)
- **文档**: [用户指南](docs/USER_GUIDE_CN.md) | [开发者指南](docs/DEVELOPER_CN.md)

---

<div align="center">

**⭐ 如果本项目对您的研究有帮助,请给我们一个 Star! ⭐**

[🏠 主页](https://github.com/KevinLADLee/carla_dataset_tools) • [📖 用户指南](docs/USER_GUIDE_CN.md) • [🔧 开发者指南](docs/DEVELOPER_CN.md) • [🐛 报告问题](https://github.com/KevinLADLee/carla_dataset_tools/issues)

</div>
