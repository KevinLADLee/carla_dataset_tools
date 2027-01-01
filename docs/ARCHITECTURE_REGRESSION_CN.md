# 采集架构回归记录

[English version](ARCHITECTURE_REGRESSION.md)

模块职责、数据流与扩展示例见[采集架构](ARCHITECTURE_CN.md)。本页保留各轮验收标准和本机实录结果。原始数据与报告位于被 Git 忽略的 `raw_data/` 下。

主链路重构后已补跑 [Town10HD 长录与双实例故障恢复](POST_REFACTOR_REGRESSION_CN.md)。三段共 7,200 帧组逐帧对齐，双实例 100 项经断服和调度器重启后全部通过。

## 主链路重构验收标准

行为基线为 `301b070`。保留命令行、YAML、场景钩子、时钟、归档和批次格式。

1. 同一请求的原始 YAML、有效配置、来源与地图覆盖在加载时一起确定。后续加载、替换源文件或改变环境变量均不改变此前的请求。批次与单次采集使用同一请求定义，调度进程无需导入模拟器或录制器。
2. 只有已提交的索引组参与失败终态判定。首段提交失败记为 `failed`，尾段失败保留原检查点并记为 `partial`。成功时仍须完成计划内全部帧组并清理资源。
3. 批次发布、目录发现和离线核验共用发布规则。重启不重复采集，未发布或被替换的尝试不进入下游。独立部署 `config/` 和 `core/` 即可核验，专项交通质检不依赖预览布局。
4. 通过全套单元测试及依赖检查。对已有五段交通流和串、并行各 100 项重新离线核验，对比原报告。用相同 YAML 在 CARLA 1.0 Town10HD 短录，对照单段与批次路径、六路鱼眼、HSS、世界轨迹和时间戳。

### 主链路实测

在 CARLA 1.0、Town10HD_Opt、ClearNoon 下，用[交通流基线](TRAFFIC_POPULATION_CN.md)的两份原始 YAML 实录。按车辆名、背景车出生点及行人名对齐参与者，按相对步号比较世界位置。每段内部使用绝对帧号和仿真时间对齐观测。

| 运行方式 | 世界帧 | 参与者 | 六路鱼眼 RGB | HSS | 实例图 | 最大时间偏差 | 与旧段最大位置差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 独立录制，随机交通 | 6164–6175 | 21 | 72 | 12 | 0 | 0 s | 0 m |
| S2 作业一，同一随机交通 | 8430–8441 | 21 | 72 | 12 | 0 | 0 s | 0 m |
| S2 作业二，固定与随机混合 | 9842–9849 | 18 | 48 | 8 | 48 | 0 s | 0 m |

- 三次采集均退出 0，全部 32 组、272 条观测核验通过。批次恢复前后两份作业记录和发布清单相同，各一次尝试，无新增录制。见[逐段对照](#evidence-1)及[批次核验](#evidence-2)。
- 对五份交通流归档以及串行、并行各 100 项原始批次重做离线核验，七份报告逐字节一致。容量不足归档仍按预期失败。禁用预览、FFmpeg、录制器与 CARLA 后，对已有 480 帧重新做[遮挡质检](#evidence-3)，三份输出逐字节一致，三例物理再现首帧均未漏画。
- [单元回归](#evidence-4)共 410 项通过，覆盖依赖方向、请求与环境隔离、索引写入故障、乱序完成与拒绝错配尝试。此次只实录短段，未重复长时采集、并行断服或性能基准。

## 基础交通流重构的验收标准

以 `0b3f61a` 为行为基线。保持 YAML、命令、生成顺序、传感器和归档格式，保持默认关闭遮挡探针。

1. 数量、半径、有效种子及固定参与者计数由同一个不依赖 CARLA 的配置模块解析。采集、配置摘要和核验共用这些规则。输入字典不变，离线核验仍可独立部署。
2. 录制会话通过明确接口取得出生原点。备用车位只属于本次生成计划，不能因同一工厂先后准备两个计划而串用。行人候选选择与控制器生命周期分离，失败清理和到达逻辑保持有效。采样期继续只有一个世界时钟。
3. 保持现有单测，增加计划隔离和配置一致性测试。重新核验上轮随机、同种子、换种子、混合和容量不足五段数据，逐项与原报告比较。使用相同的 Town10HD 1.0 短段 YAML 重新实录，核对抽样、首帧位置、逐帧轨迹及六路鱼眼与 HSS 的同步，不要求跨次世界 ID 相同。

见[交通流模块的分工](ARCHITECTURE_CN.md#交通流模块的分工)。

### 重构后的实录对照

在 CARLA 1.0 Town10HD_Opt、ClearNoon 下，使用[上轮交通流回归](TRAFFIC_POPULATION_CN.md)中原样保存的两份短段 YAML，服务端分两次独立启动。按具名车辆名、背景车地图点和行人名对齐，逐帧比较世界 XYZ 坐标。跨次比较不依赖临时世界 ID。

| 配置 | 世界帧 | 交通参与者 | 成功解码 | 最大时钟偏差 | 与原段的最大位置差 |
| --- | --- | ---: | ---: | ---: | ---: |
| 随机车流与人流 | 8721–8732 | 21 | 六路鱼眼和 HSS 共 84 条 | 0 s | 0 m |
| 固定与随机混合 | 7497–7504 | 18 | 六路鱼眼、六路实例和 HSS 共 104 条 | 0 s | 0 m |

两段的车辆和行人抽样、步速、初始目的地及每帧轨迹均与原段一致。重验之前的四份完整归档与一份容量不足的失败归档，核验退出码相同，五个 JSON 报告逐字节一致。401 项单元测试通过。详见本地 [对照报告](#evidence-5)。本轮只做短段行为回归。

## 前期通用采集架构验收标准

以本地提交 `3b03949` 为行为基线。保留 CLI 参数、退出码、YAML、数据文件、检查点和批次发布格式。无需转换历史 CARLA 1.0 实录。本次不调整仿真、渲染或重试参数。

| 范围 | 通过条件 |
| --- | --- |
| 依赖方向 | 采集、调度和核验可从 Python 导入。正式模块不导入测试或命令行入口。仅部署运行代码即可核验实录，无需测试目录、CARLA 服务或加载 CARLA 绑定。 |
| 传感器与索引 | 15 种配置蓝图均有对应写入器、读取规则和核验器。增加或遗漏类型时有自动检查。核验多主体时每份主索引和传感器索引只流式解析一次，保留独立的检查点哈希预校验与已提交前缀语义。 |
| 采集 | 车辆、路侧单元和传感器共用正式批量生成流程。保留非实时同步、渲染等待、资源清理及失败清单。用 CARLA 1.0 实录两轮 RGB 和 LiDAR，额外覆盖鱼眼与 HSS、多主体 V2X。逐帧校验帧号、时间戳和解码数量。 |
| 调度 | 串行、并行复用计划、状态转移、重试、检查点恢复和发布。覆盖断服、占锁、限次、暂停、重启去重、错误来源与损坏数据拒绝发布。用真实双实例跑短队列，重复执行不新增尝试。 |
| 历史与回归 | 现有 305 项单元测试与新增用例通过。对原串行和并行各 100 项实录重做全量离线核验，JSON 与基线逐字段一致。记录实测范围和待办。 |

### 前期通用采集架构实测

在 CARLA 1.0 Linux 发行包与对应 CPython 3.12 wheel 上完成回归。以下实录、日志和报告都保留在本地，链接相对于仓库，数据不进入版本控制。

| 检查 | 结果 |
| --- | --- |
| [单元测试](#evidence-6) | 328 项通过。覆盖新旧入口、独立部署、帧组流式读取、扩展时序、配置与写入器对应关系及中断边界 |
| [基础与全传感器实录](#evidence-7) | 两轮基础采集、鱼眼与 HSS、全传感器车、两车与路侧单元、自车间 CAM 共 6 段，35 组、109 条观测，覆盖 15 种蓝图。两轮基础实录退出后世界均恢复异步推进 |
| [地图与标定](#evidence-8) | 13 份内置配置在四张地图核对 88 组传感器。鱼眼重投影 30 对匹配中 20 对小于 3 px，中位误差 1.56 px |
| [动态光流](#evidence-9) 与 [双灯换相](#evidence-10) | 调用场景钩子实录 23 帧光流和 80 帧双灯，最大时差均为 0。双灯第 41 帧互换，160 个导出框的类别错误为 0 |
| [单实例](#evidence-11) | 两地图、两天气共 8 项。第 3 项超时后保留 3 个部分帧组，重试一次。第 6 项杀停调度器后接回原目录。9 次尝试，发布 80 组、160 条观测。漏采、重复发布、重放新增录制均为 0 |
| [双实例](#evidence-12) | 取原队列每种组合的前两项，两个端口各完成 4 项。80 个 tick 与索引一致，160 个文件来源均正确，同端口重叠、串帧、漏采、重复发布与重放新增均为 0。副本中替换另一实例的 RGB 和 PLY，均在目标帧检出 |
| [历史串行](#evidence-13) 和 [历史并行](#evidence-14) | 两批各 100 项，共 2,000 个完整帧组和 4,000 条观测。分别与 `3b03949` 在同一数据上输出的完整 JSON 逐字节相同 |

首轮双实例采集和逐帧核验通过，独立日志审计因 TM 端口文本变化失败。恢复 `TM port` 字段后新建批次重跑，表格只统计通过独立审计的最终批次。串行初始设置从首次写入初始化日志起可恢复，已记录的正退出码在重启后也沿用原失败判定。两个中断点另有离线故障注入。

原有命令行选项及 `from data_recorder import DataRecorder` 保留。未继续维护无人调用的 `ActorTree.init_legacy` 和逐个生成的旧工厂方法。原排队脚本若修改命令行模块内部函数，可改用 `command_factory`。本次未重录两批 100 项、长时 Town10HD 或双实例真实断服场景，原容量数据见 [S2 并行实测](S2_PARALLEL_CN.md)。

### 复跑

先在专用服务上按 [基础回归](../TODO.md) 执行 `tests/smoke_recording.py` 与 `tests/smoke_sensor_profiles.py`。场景钩子的实录和核验命令见[动态光流](CONTROLLED_MOTION_CN.md)与[双灯换相](YOLO_TRAFFIC_LIGHTS_CN.md)。关闭手工服务后，以下两个短批次自行启停服务，需空闲端口 3670–3673、3680–3683 和 8000。将 `original` 设为本机已有的 100 项计划目录。

```sh
.venv/bin/python -m unittest discover -s tests
out=$(mktemp -d "$PWD/raw_data/architecture-XXXXXXXX")
original=raw_data/audits/s2_parallel_20261218/single/batch
.venv/bin/python tests/smoke_capture_batch.py "$out/serial" --per-cell 2 --port 3670
.venv/bin/python tests/smoke_parallel_batch.py probe "$original" "$out/parallel" --port 3670
.venv/bin/python tests/validate_parallel_batch.py "$out/parallel"
```

## 本地验证资料

以下路径相对于采集机上的仓库根目录。实录数据和生成的报告未纳入 Git。

- <a name="evidence-1"></a>逐段对照 — `raw_data/audits/project_architecture_20261220/report.json`
- <a name="evidence-2"></a>批次核验 — `raw_data/audits/project_architecture_20261220/batch.verify.json`
- <a name="evidence-3"></a>遮挡质检 — `raw_data/audits/project_architecture_20261220/quality/comparison.json`
- <a name="evidence-4"></a>单元回归 — `raw_data/audits/project_architecture_20261220/unit.log`
- <a name="evidence-5"></a>对照报告 — `raw_data/audits/traffic_architecture_20261220/report.json`
- <a name="evidence-6"></a>单元测试 — `raw_data/audits/architecture_20261218/unit-final.log`
- <a name="evidence-7"></a>基础与全传感器实录 — `raw_data/audits/architecture_20261218/recordings.json`
- <a name="evidence-8"></a>地图与标定 — `raw_data/audits/architecture_20261218/real.log`
- <a name="evidence-9"></a>动态光流 — `raw_data/audits/architecture_20261218/hooks/flow/record_2026_1220_1554/motion_flow_acceptance.json`
- <a name="evidence-10"></a>双灯换相 — `raw_data/audits/architecture_20261218/hooks/evaluation/acceptance.json`
- <a name="evidence-11"></a>单实例 — `raw_data/audits/architecture_20261218/serial_final/result.json`
- <a name="evidence-12"></a>双实例 — `raw_data/audits/architecture_20261218/parallel_final/result.json`
- <a name="evidence-13"></a>历史串行 — `raw_data/audits/architecture_20261218/single.after.json`
- <a name="evidence-14"></a>历史并行 — `raw_data/audits/architecture_20261218/parallel.after.json`
