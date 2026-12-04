# CARLA 1.0 迁移清单

开发分支为 `migration/carla-1.0`，起点为 `dev` 的 `633fa9a`。本分支仅面向 CARLA 1.0，依赖、API 选择和验收均以 1.0 服务端和配套 wheel 为准。环境启动、GitNexus 查询和回归命令见 [开发流程](AGENTS.md)。

## 迁移前基线（633fa9a）

- [x] Linux 主包和 AdditionalMaps 均匹配 `carla-1.0-Linux`。安装器校验了 35 个文件，运行中的服务列出 16 张地图，覆盖附加包的全部 12 张。
- [x] uv 虚拟环境使用 CPython 3.12.3 和随包 wheel。客户端与服务端均返回 `1.0`，`uv pip check` 通过。
- [x] 在 RTX 4090 上以离屏模式从默认地图切换至 `Town01_Opt`，得到 255 个出生点。直接通过 API 读取到一帧 320 × 240 的 RGB 图像（307200 字节）和一帧非空 LiDAR 数据。
- [x] `python -m unittest discover -s tests` 通过 65 项测试。对真实录制器的 3 帧测试在创建车辆前退出，未产生数据集。首次异常位于 `DataRecorder.setting_world_and_actors` 的 `self.tm.set_respawn_dormant_vehicles(True)`。

## 按顺序实施

- [x] **P0 · 恢复 Traffic Manager 初始化。** 录制入口使用 CARLA 1.0 的 TM 接口。实机验证了自车自动驾驶和部分生成失败两条路径。两台指定车辆争用同一出生点时，CLI 返回 1 并报告失败车辆。退出后场景中的车辆和传感器均为零，世界恢复异步推进，同一服务可再次录制。
- [x] **P0 · 打通最小录制。** 在 `Town01_Opt` 上连续录制两轮，每轮三帧，分别保存到独立目录。逐帧解码 800 × 600 的 PNG、读取非空 PLY 并核对点数。`poses.csv`、`vehicle_status.csv`、`master_index.csv` 和车辆 `sensor_index.csv` 的帧号及时间戳一致，传感器元数据可追溯至自车。
- [x] **P1 · 迁移地图、蓝图和路线。** 十个内置配置均通过 1.0 实机检查。按服务端已安装地图解析配置；逐个核对出生点、路线车道、传感器蓝图属性，并在替换后的三种车型上实测挂载变换。
- [x] **P1 · 鱼眼 RGB 和混合固态 LiDAR。** `fisheye_hss` 通过同帧录制、内外参、重投影和点云验收。`full_sensors_test` 和 `v2x_test` 另有三帧回归，检查各传感器文件、位姿及自定义 V2X 双向消息。
- [x] **城市环视展示与 IPM。** `surround_demo` 在 Town10HD_Opt 实录 180 个同步帧，六台鱼眼、HSS 和独立俯拍 RGB/深度共 1620 条原始观测均通过解码。六个接缝和六台相机的外侧视场通过地面几何验收。离线回放可导出视频及逐帧带标尺定义的 IPM。[验收标准及实测](docs/SENSOR_CAMERAS.md#环视鱼眼与地面-ipm-验收)
- [x] **Town10HD 行人过街。** `pedestrian_crossing` 通过 YAML 使用官方行人控制器，停车采集六路鱼眼、HSS 及实例参考。210 个同步帧均与动态行人轨迹对齐，连续 138 帧通过跨传感器联合验收。[标准、复跑命令与实测](docs/PEDESTRIAN_CROSSING.md)
- [x] **Town10HD 移动自车与行人遮挡。** 480 帧实录覆盖移动自车、背景交通与两名过街行人。六路鱼眼、实例参考、HSS 和世界轨迹逐帧验收通过，左前方连续遮挡 71 帧后恢复同一行人身份。[配置、验收结果与视频复跑](docs/PEDESTRIAN_OCCLUSION.md)
- [x] **Town10HD 多分钟批量采集。** 种子 17、73、131 在三条路线上各录 120 秒，7,200 个世界帧全部通过六路鱼眼、HSS 和行人轨迹验收。三段典型事件及检查点画面已在本地剪成 23.35 秒视频。[实录结果、视频与复跑方法](docs/TOWN10HD_BATCH.md)
- [x] **逐传感器验收与 T1/T2。** 15 类已有写入器接入离线解码和正常入口实景，另为 13 个蓝图定义接入标准。原始语义图、float32 光流、语义点云和两种 V2X 已有回归。Town12 雨夜录制 200 个完整帧组且全量解码通过。[验收总表](docs/SENSOR_ACCEPTANCE.md)
- [ ] **受控实景第二轮。** 相机组完成动态光流、色板与 DVS 刺激；点云及通信组完成移动目标测量和超距通信负例。对照每类专表记录误差、触发次数和未决项。
- [ ] **下一里程碑 · 一个助手、一份 YAML、一个录制入口。** 用 T3 项目 Skill 交接配置，按 T4 独立复跑，完成 A1–A6 的操作证据。官方 CARLA MCP 提供环境准备，Dataset Tools 负责 Python API 采集、数据验收和运行结果。[开发计划与 A1–A6](docs/UPSTREAM_CAPTURE_PLAN.md)
- [ ] **随后 · 长时采集与解析。** 给帧队列和内存索引设上限，分段持久化，支持中断识别和按场景读取。用转弯或停车片段核对自车动作、物体 ID、世界坐标和 3D 框。[S1 稳定性验收](docs/UPSTREAM_CAPTURE_PLAN.md#s1-单实例长时采集与解析)
- [ ] **随后 · 批量作业。** 先验证单实例吞吐和重试，再按 GPU、磁盘和端口容量扩展到多实例。以完整数据组数、失败可追溯性和断点重启后的去重验收。[S2 批量作业](docs/UPSTREAM_CAPTURE_PLAN.md#s2-批量作业与容量)
- [ ] **发布回归。** 用 1.0 wheel 重建环境，重跑单测、P0 双轮实机和上述里程碑验收。KITTI、YOLO 保留为下游基线；其导出与 COCO 等新格式排在稳定采集和解析之后。

## 地图与新传感器的验收标准

| 范围 | 通过条件 |
| --- | --- |
| 配置清单 | 在没有地图环境变量覆盖的条件下，逐个加载所有内置 profile。在装有 AdditionalMaps 的 1.0 服务上加载各 profile 使用的地图，确认指定出生点索引有效、路线位于可驾驶车道、车辆蓝图可用。自定义地图按服务端实际清单解析；缺失地图的报错应包含名称。 |
| 蓝图参数 | 对每个配置的传感器，用录制器的构造路径在真实蓝图上设置每一项显式属性。检查属性值；未知属性报出传感器名和字段名。覆盖会被旧实现忽略的嵌套 `attributes`。 |
| 新数据类型 | 新增鱼眼 RGB 和混合固态 LiDAR。通过常规 CLI 同步录制至少三个连续帧。实际解码鱼眼 PNG，核对宽高、投影模型、内参及畸变参数；读取 LiDAR PLY，核对有限的 XYZ、强度、点数和右手系约定。两种传感器的文件、位姿、索引按相同的绝对帧号和时间戳关联。 |
| 回归 | 已有单元测试、针对配置或新格式的回归测试，以及 P0 的双轮真实录制均通过。记录使用的地图、profile 和实机结果。 |

## 复跑地图与传感器验收

启动独立的 CARLA 1.0 渲染服务，安装 AdditionalMaps，并使用支持硬件光线追踪的 GPU。从仓库根目录运行以下命令。第一条命令生成可直接使用的三帧数据集，第二条命令检查全部配置并重新采集验收样本。

```sh
.venv/bin/python data_recorder.py --profile fisheye_hss --port 2000
.venv/bin/python tests/smoke_sensor_profiles.py --port 2000
```

- 三张地图实测出生点数量为 `Town01_Opt` 255、`Town02_Opt` 101、`Town03_Opt` 265。完整遍历十个 profile 中的 58 组传感器配置，核对显式属性。额外挂载验证覆盖 Lincoln MKZ、Dodge Charger 警车、Mini Cooper。
- 鱼眼采用 `sensor.camera.rt_lens` 的 Kannala–Brandt 投影。640 × 480 样本的像素焦距为 (211.2, 211.2)，主点为 (320, 240)。`sensor_metadata.json` 和 `camera_info.csv` 保存模型、归一化及像素内参、按顺序排列的四个畸变系数。相机采用光学坐标，外参将传感器坐标变换到车辆坐标，`poses.csv` 保存世界位姿。独立同机位针孔对拍要求至少 12 对特征的重投影误差小于 3 像素，全部筛选匹配的中位误差也小于 3 像素。[CARLA 1.0 镜头说明](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#ray-traced-lens-camera)
- 混合固态 LiDAR 使用 `sensor.lidar.hss_lidar`，保存 128 通道配置和水平角分辨率。PLY 每个顶点包含 float32 的 x、y、z、intensity。点云坐标为前、左、上。实机逐帧读取点数并核对索引；已知输入点的单元测试检查 Y 轴符号和强度。
- 在本机 Linux 发行包、RTX 4090 和 Low 离屏设置下，另行对拍的 `sensor.camera.rgb_fisheye` 光栅相机原生图像出现颜色与纹理异常。本配置使用通过重投影验收的光追相机。
- 验收脚本会另外运行三帧 `full_sensors_test` 和 `v2x_test`。后者核对两辆车和一个路侧单元接收到的对方广播，消息内容和帧号均可从传感器 JSON 复查。多车使用相同传感器名时，`dataset_info.json` 用 `车辆或路侧单元名/传感器名` 分别索引；单独出现的名字仍可直接查找。

2026-11-30 在本机 CARLA 1.0 上通过 87 项单元测试及上述实机验收。鱼眼与 HSS 的样本目录为 `raw_data/record_2026_1130_2203`，绝对帧为 6814685 至 6814687，间隔 0.05 秒，点数依次为 23773、23559、23524。独立对拍的 29 对匹配中有 20 对误差小于 3 像素，中位误差为 1.29 像素。P0 的普通 RGB 和旋转 LiDAR 在同一服务上连续两轮各验证三帧。原始录制保存在本机。

## 复跑 P0 实机验收

按开发流程启动独立的 CARLA 1.0 离屏服务，保持 Traffic Manager 端口 8000 空闲。从仓库根目录运行下列命令，`--port` 指向该服务的 RPC 端口。

```sh
.venv/bin/python tests/smoke_recording.py --port 2000
```

脚本从 `simple` 生成临时配置，沿用配置中的 `Town01_Opt`，关闭背景车并保留自车、前置 RGB 和车顶 LiDAR。每轮使用独立的 `raw_data/record_*` 目录。它解码 PNG、读取 PLY，核对点数、帧号与时间戳，并在每轮退出后等待服务自行推进一帧。输出目录和绝对帧号会打印在末尾。
