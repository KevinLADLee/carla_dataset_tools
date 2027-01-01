# CARLA 1.0 采集计划

[English version](UPSTREAM_CAPTURE_PLAN.md)

2026-11-30 单智能体任务书以 `dev@633fa9a` 为基准。用可移交的 YAML 经 Python API 采集可核验数据，再扩展到长时和批量任务。[迁移基线](../TODO.md)

**优先级。** 先解决录制阻塞、静默丢帧、核验和复跑失败。六鱼眼与 HSS 扩容前须测持续吞吐、磁盘、内存及显存。单查客户端内存增长和 Traffic Manager 连接等待。

## 首个里程碑与交接

在仓库根目录连接独占服务，按 [A1–A6 命令](CAPTURE_HANDOFF_CN.md)核验输出目录。自动交接已通过，A3 由独立代理在终端复跑，真人交接待验。

```sh
.venv/bin/python tools/config_validate.py config/examples/capture.yaml
.venv/bin/python data_recorder.py --config config/examples/capture.yaml --port 2000
```

**Town12。** `HardRainNight`，自车一辆、背景车五辆。前视 `rgb_front` 为 800 × 600、90°。车顶 `lidar_roof` 为 32 线、50 m、标称每秒 320,000 点，实际以 PLY 和索引为准。`frame_step=1`、步长 0.05 秒，仿真 10 秒得 200 组，首末间隔 9.95 秒，预热另计。首次加载超出 RPC 的 10 秒时限，保留失败记录，加载和重载改为 120 秒后复跑通过。

原 `capture.yaml` 的 SHA-256 为 `4fdc4d64bb3a22a7bcfaa7a429ea13ece7eb58a9ed2486aa95707d27f5f94c6a`。[当前样例](../config/examples/capture.yaml)配置值不变，注释翻译后摘要已变。复验旧录制请用原归档。

| 负责人及依赖 | 交付要求 |
| --- | --- |
| T1 [配置](../config/config_manager.py) | 区分显式值、时长换算与 `simple` 默认值。结构错误、未知字段、同车重名或采样周期不兼容须定位 YAML 路径。在线查版本、地图、天气及蓝图属性，载图后生成主体前查出生点。 |
| T2 [录制器](../recorder/session.py)依赖 T1 | `--config` 只读一次，同一份字节计算摘要、解析及归档。尽早建立独立运行记录供预检诊断。失败留文件，达标才返回 0。 |
| T3 [助手集成](../.agents/skills/carla-dataset-capture/SKILL.md)与 T2 并行 | T1 后支持离线生成、修改、执行和复跑。执行前按官方流程检查环境，联调 T2。保留各次 YAML、命令、结果和路径。 |
| T4 独立测试依赖 T2、T3 | 新会话跑 A1–A6，留版本、摘要、命令、退出码、索引与目录。4–6 个工作日仅估 T1–T4，前提为独占服务和可用 RGB、LiDAR。 |

[结果契约](ARCHITECTURE_CN.md)在 `dataset_info.json` 记运行 ID、提交、客户端与服务端版本、摘要、状态、请求及实得车数、各路计数、完整组数、末个完整帧及失败原因。

| 用例 | 通过条件 |
| --- | --- |
| A1 | 独立 YAML、摘要和复跑命令通过离线检查，不启服、不录制。 |
| A2 | 核实车数，碰撞时有限补生或报缺。两路连续同帧 200 组，解码 400 条，时间、位姿与索引一致。 |
| A3 | 同事独立用 CLI 复跑，核对摘要、地图、天气、传感器和组数。绝对帧号与像素可变。 |
| A4 | 只改 `recording.frame_total` 从 200 至 100，验证 5 秒 100 组并保留原件。 |
| A5 | 离线拒绝拼写错误和重名，在线拒绝缺图，生成传感器前定位错误。 |
| A6 | 持续超时返回非零，报传感器、末个完整帧及残段路径。恢复服务，同摘要换目录重试，原件可读。 |

## 传感器验收与分工

单客户端写完再推进固定步长世界。按仿真时间验收[观测](SENSOR_ACCEPTANCE_CN.md)、标定和帧时钟。保留事件原始时间、色彩、曝光、畸变和角分辨率。选目标硬件已验证的高质量模型，按墙钟计容量。

- 首轮含 7 类相机、8 类其他传感器，余 13 个蓝图另定条件。新增写入器须有解码、受控场景及反例。[当前覆盖表](SENSOR_ACCEPTANCE_CN.md)
- [运动试验](CONTROLLED_MOTION_CN.md)覆盖光流、DVS 亮度切换、已知运动雷达目标。[目标试验](CONTROLLED_TARGETS_CN.md)含独立色板、5 m 和 15 m 平面、独立渲染下双车重现及固定位置 V2X 阈值对照。

[CARLA 1.0](https://carla.org/2026/11/17/release-1.0/) 提供 [MCP 技能](https://carla-ue5.readthedocs.io/en/latest/agent_skills/)。Codex 经 stdio 启动 `Util/AgenticTools/bin/carla-agentic-tools.js`（0.6.0），用 `list_skills`、`read_skill` 读取 `run-carla-ue58-server`，可用 `check_prerequisites`。本机注册独立于 YAML。复用或启动独占服务，录制器负责场景、传感器和[时钟](https://carla-ue5.readthedocs.io/en/latest/core_synchrony/)。单传感器诊断另跑。

[随包导航](https://carla-ue5.readthedocs.io/en/latest/core_agents/)导入通过。更换[自车控制](../recorder/vehicle.py)前用已知路线对照 `recorder/agents` 和 `run_step()`。每步记录唯一控制源及实际控制。背景车交给 Traffic Manager。接入 ScenarioRunner、Leaderboard、Alpamayo 或 Autoware 前明确时钟、车辆生成和传感器归属。

## S1 与 S2 容量

- [S1](S1_CAPTURE_CN.md) 用有界队列、背压和分段索引，应到观测、位姿和索引全落盘才提交。强停、盘满或断服后仅读已提交段。[读取器](RECORDING_READER_CN.md)按绝对帧或时间对齐主体、控制、物体和传感器。验 30 秒转弯，缺文件定位帧及传感器。
- [20 Hz 一小时](S1_CAPTURE_CN.md)须 72,000 组无重漏，记墙钟、磁盘、队列峰值、内存、显存及写入 P95。[串行](S2_BATCH_CN.md)和[并行](S2_PARALLEL_CN.md)调度区分任务与尝试，保存心跳和路径。空间不足暂停，复核在途及发布结果后有限重试临时故障。
- 隔离进程、目录和端口。[托管或并行实例](../data_recorder.py)的 [Traffic Manager](https://carla-ue5.readthedocs.io/en/latest/core_traffic_manager/) 用 RPC + 3，外部串行用 8000。背景车抽样和交通共用 `recording.seed`（默认 42），记录 `traffic_seed`，行人独立。
- [2026-12-16](S2_BATCH_CN.md) · Town01_Opt、Town02_Opt 配 ClearNoon、HardRainNight 各 25 项，首次 99%、最终 100%。核验 1,000 组、2,000 条，每小时 3,415.65 组，每仿真小时 14.15 GB。重启复用原结果。
- [2026-12-18](S2_PARALLEL_CN.md) · 双服含断服和调度器重启，吞吐从 342.28 升至 575.44 项/小时，显存峰值从 13.22 升至 22.22 GiB。无串帧、漏采或重复，交换图像及点云均检出错帧。
