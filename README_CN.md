# CARLA 数据集工具

在 **CARLA 1.0** 中同步采集相机图像、激光雷达点云、雷达检测数据和 V2X 消息。可用视频回看录制结果，也可导出 KITTI Object 和 YOLO 标注。

[English](README.md) · [用户指南](docs/USER_GUIDE_CN.md) · [故障排除](docs/USER_GUIDE_CN.md#故障排除)

## 首次安装

需要 Linux x86_64、支持 Vulkan 的显卡、Python 3.12 和 `uv`。按[安装指南](docs/USER_GUIDE_CN.md#安装)准备 CARLA 1.0、AdditionalMaps 地图包和 Python 依赖。

## 录制、验证与回放

确认端口 3470–3473 空闲，在仓库根目录运行以下命令。`uv` 会自动使用项目的 `.venv`。

```bash
uv run demo.py
```

**打开终端最后一行给出的 `preview.mp4`**，就能并排查看前置相机画面和车顶激光雷达点云。示例会自动启停 CARLA，在 Town01 以 20 Hz 录制 3 秒仿真数据，并验证全部 60 个帧组。

每次运行都会在 `raw_data/` 下新建目录。视频、配置文件 `capture.yaml`、[传感器数据和标定参数](docs/USER_GUIDE_CN.md#数据格式)都在里面。

**试试在大雨中录制 5 秒**

```bash
uv run demo.py --duration 5 --weather HardRainNoon
```

加上 `--map Town02_Opt` 可切换地图，`--port 3500` 可改用端口 3500–3503。

## 常见任务

| 我想做什么 | 从这里开始 |
| --- | --- |
| 挑选传感器组合 | [浏览 13 个内置配置](config/profiles/)或运行 `uv run tools/config_list.py` |
| 录制自己的场景 | [修改 YAML 或连接独立服务](docs/USER_GUIDE_CN.md#录制场景) |
| 检查或回放录制结果 | [逐帧验证、检查对齐并生成视频](docs/USER_GUIDE_CN.md#检查录制结果) |
| 导出标注 | [KITTI Object](docs/USER_GUIDE_CN.md#kitti-object) · [YOLOv5](docs/USER_GUIDE_CN.md#yolov5-格式) |
| 测试全部 17 类传感器 | 在光追显卡上[运行一秒测试](docs/SENSOR_ACCEPTANCE_CN.md#全传感器一秒回归) |
| 连续录制多个场景 | [批次排队与恢复](docs/S2_BATCH_CN.md#运行和恢复) · [多服务并行](docs/S2_PARALLEL_CN.md#使用方式) |

<details>
<summary>更多操作指南、示例和验收结果</summary>

## 操作指南

| 目标 | 指南与示例 |
| --- | --- |
| 快速入门 | [用户指南](docs/USER_GUIDE_CN.md) · [自定义 YAML](docs/CAPTURE_HANDOFF_CN.md#日常使用) · [采集技能](.agents/skills/carla-dataset-capture/SKILL.md) |
| 设计场景 | [编辑路线](docs/USER_GUIDE_CN.md#路线编辑器) · [添加交通流](docs/TRAFFIC_FLOW_CN.md#如何组合) · [行人遮挡](docs/PEDESTRIAN_OCCLUSION_CN.md#场景与复跑) |
| 配置传感器 | [光追镜头](docs/RT_LENS_CN.md#配置和数据读取) · [环视与 IPM](docs/SENSOR_CAMERAS_CN.md#环视鱼眼与地面-ipm-验收) · [激光雷达与 V2X](docs/SENSOR_LIDAR_NAV_V2X_CN.md) |
| 延长录制时间 | [长时录制](docs/S1_CAPTURE_CN.md) |
| 读取录制数据 | [Python 读取器](docs/RECORDING_READER_CN.md) · [文件结构与坐标系](docs/USER_GUIDE_CN.md#数据格式) · [读取中断录制](docs/RECORDING_READER_CN.md#读取中断录制) |
| 查看验收结果 | [行人过街](docs/PEDESTRIAN_CROSSING_CN.md) · [Town10HD 批次](docs/TOWN10HD_BATCH_CN.md) · [遮挡对照](docs/TOWN10HD_RENDER_AB_CN.md) · [首版功能审查](docs/P0_FUNCTIONAL_REVIEW_CN.md) |
| 扩展工具 | [架构](docs/ARCHITECTURE_CN.md) · [开发者指南](docs/DEVELOPER_CN.md) · [迁移清单](TODO.md) |

严格路线跟随模式和路线编辑器依赖发行包中的 `PythonAPI/carla/agents`。请在客户端设置 `CARLA_ROOT`，或将 `agents` 的父目录加入 `PYTHONPATH`。

</details>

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
