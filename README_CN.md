# CARLA 数据集工具

在 **CARLA 1.0** 中同步采集相机图像、激光雷达点云、雷达检测数据和 V2X 消息。支持逐帧离线验证、MP4 回放和 KITTI Object、YOLO 标注导出。

[首次安装](#首次安装) · [常用命令](#常用命令) · [操作指南](#操作指南) · [故障排除](docs/USER_GUIDE_CN.md#故障排除) · [English version](README.md)

## 录制、验证与回放

确认端口 **3470–3473** 空闲，在仓库根目录运行以下命令。脚本会启动独立服务，在 Town01 以 20 Hz 录制 3 秒仿真数据，随后关闭服务。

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

验证报告应显示 **`"passed": true`** 和 **`"verified_frame_groups": 60`**。打开 `$out/preview.mp4` 并排查看 RGB 图像和激光雷达点云。原始数据和标定参数保存在 `$out/record_*/`。

修改 `--duration`、`--map` 或 `--weather` 后，重新运行整段命令即可开始新的录制。若已有 YAML 文件，将 `cfg` 设为该文件的路径，跳过配置生成命令。

## 首次安装

需要 Linux x86_64、支持 Vulkan 的显卡、Python 3.12 和 `uv`。[下载 CARLA 1.0 和 AdditionalMaps 1.0](https://github.com/carla-simulator/carla/releases)，只解压模拟器，保留地图压缩包。

[克隆本分支](docs/USER_GUIDE_CN.md#安装)，按实际下载位置修改以下两处路径，在仓库根目录运行。已安装地图包时跳过最后一条命令。

```bash
export CARLA_ROOT="$(realpath ../CARLA_1.0/Carla-1.0-Linux-Shipping)"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt \
  "$CARLA_ROOT/PythonAPI/carla/dist/carla-1.0-cp312-cp312-linux_x86_64.whl"
python3 "$CARLA_ROOT/Tools/carla_pack.py" install ../AdditionalMaps_1.0.tar.gz --server "$CARLA_ROOT"
```

安装后即可[运行示例](#录制验证与回放)。若[自行管理服务](AGENTS.md#local-environment)，将 `--launch-server` 替换为 `--host HOST`，并将 `--port` 设为 RPC 端口。录制会重新加载场景，请使用独立服务。

## 常用命令

在运行示例的终端中执行以下命令。`$out` 和 `$cfg` 分别指向示例的输出目录和配置文件。

| 任务 | 命令 |
| --- | --- |
| 列出 13 个[内置配置](config/profiles/) | `python tools/config_list.py` |
| 同步录制 3 帧鱼眼图像和 HSS 点云 | `python data_recorder.py --profile fisheye_hss --port 3470 --launch-server` |
| 离线检查修改后的 YAML | `python tools/config_validate.py "$cfg"` |
| 查找录制目录 | `python tools/preview_recording.py "$out" --list` |
| 检查相机、激光雷达和世界数据是否对齐 | `python data_label.py "$out" --with-world` |
| 将 KITTI Object 标注导出到 `dataset/` | `python label_tools/kitti_objects_label.py -r "$out"` |
| 按仿真速度渲染完整回放 | `python tools/preview_recording.py "$out" --full` |
| 用端口 3700–3703 [测试全部 17 类传感器](docs/SENSOR_ACCEPTANCE_CN.md#全传感器一秒回归) | `python tests/smoke_all_sensors.py` |

鱼眼示例和全传感器测试需要支持光线追踪的显卡。回放环视录制时，添加 `--export-ipm NEW_DIRECTORY` 可导出鸟瞰图。

如需[导出 YOLO 标注](docs/USER_GUIDE_CN.md#yolov5-格式)，用 [cosmos 配置](config/profiles/cosmos.yaml) 录制对齐的 RGB 图像和语义分割图。

## 操作指南

| 目标 | 指南与示例 |
| --- | --- |
| 快速入门 | [用户指南](docs/USER_GUIDE_CN.md) · [自定义 YAML](docs/CAPTURE_HANDOFF_CN.md#日常使用) · [采集技能](.agents/skills/carla-dataset-capture/SKILL.md) |
| 设计场景 | [编辑路线](docs/USER_GUIDE_CN.md#路线编辑器) · [添加交通流](docs/TRAFFIC_FLOW_CN.md#如何组合) · [行人遮挡](docs/PEDESTRIAN_OCCLUSION_CN.md#场景与复跑) |
| 配置传感器 | [光追镜头](docs/RT_LENS_CN.md#配置和数据读取) · [环视与 IPM](docs/SENSOR_CAMERAS_CN.md#环视鱼眼与地面-ipm-验收) · [激光雷达与 V2X](docs/SENSOR_LIDAR_NAV_V2X_CN.md) |
| 扩大采集规模 | [长时录制](docs/S1_CAPTURE_CN.md) · [批次排队与恢复](docs/S2_BATCH_CN.md#运行和恢复) · [多服务并行](docs/S2_PARALLEL_CN.md#使用方式) |
| 读取录制数据 | [Python 读取器](docs/RECORDING_READER_CN.md) · [文件结构与坐标系](docs/USER_GUIDE_CN.md#数据格式) · [读取中断录制](docs/RECORDING_READER_CN.md#读取中断录制) |
| 查看验收结果 | [行人过街](docs/PEDESTRIAN_CROSSING_CN.md) · [Town10HD 批次](docs/TOWN10HD_BATCH_CN.md) · [遮挡对照](docs/TOWN10HD_RENDER_AB_CN.md) · [首版功能审查](docs/P0_FUNCTIONAL_REVIEW_CN.md) |
| 扩展工具 | [架构](docs/ARCHITECTURE_CN.md) · [开发者指南](docs/DEVELOPER_CN.md) · [迁移清单](TODO.md) |

严格路线跟随模式和路线编辑器依赖发行包中的 `PythonAPI/carla/agents`。请在客户端设置 `CARLA_ROOT`，或将 `agents` 的父目录加入 `PYTHONPATH`。

## 项目信息

本工具属于 [CarlaFLCAV](https://github.com/SIAT-INVS/CarlaFLCAV) 项目，基于 [CARLA](https://carla.org/)、[CARLA ROS Bridge](https://github.com/carla-simulator/ros-bridge) 和 [CARLA_INVS](https://github.com/zijianzhang/CARLA_INVS) 开发。[GPL-3.0](LICENSE) · [反馈问题](https://github.com/KevinLADLee/carla_dataset_tools/issues)

<details>
<summary>引用本项目</summary>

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
