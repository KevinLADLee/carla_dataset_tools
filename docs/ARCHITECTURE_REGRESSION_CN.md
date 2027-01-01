# 采集架构回归

[English version](ARCHITECTURE_REGRESSION.md)

以下[架构](ARCHITECTURE_CN.md)回归限短录与归档复验。[后续实录](POST_REFACTOR_REGRESSION_CN.md)对齐 Town10HD 三段 7,200 组，双实例断服及调度重启后恢复全部 100 项。

## 主链路 · `301b070`

保留 CLI、YAML、钩子、时钟及归档格式。验收要求如下。

- 加载即固定来源、原文、地图覆盖和有效配置，重载、换文件或环境变动不影响请求。调度禁导入模拟器和录制器。
- 首次提交失败为 `failed`，后续失败保留已提交前缀并记 `partial`。成功须录满且完成清理。
- 发布、发现和核验规则一致，排除未发布及被替换尝试，重启不重录。仅靠 `config/` 与 `core/` 核验，质检独立于预览。

CARLA 1.0 Town10HD_Opt、ClearNoon 复用[原 YAML](TRAFFIC_POPULATION_CN.md)。段内按帧号和时间对齐，跨段按车名、行人名、背景车出生点及相对步比较 XYZ。下表六路鱼眼、HSS 及可选实例图均零时差、零位置差。

| 路径 | 帧段 | 主体 | RGB | HSS | 实例 |
| --- | --- | ---: | ---: | ---: | ---: |
| 单次随机 | 6164–6175 | 21 | 72 | 12 | 0 |
| S2 作业 1 随机 | 8430–8441 | 21 | 72 | 12 | 0 |
| S2 作业 2 混合 | 9842–9849 | 18 | 48 | 8 | 48 |

[三录](#evidence-1)均退出 0，32 组 272 条全过。[批次恢复](#evidence-2)两项各一次，发布不变。五段交通流及两批各 100 项共七份报告字节一致，容量不足仍失败。禁用预览、FFmpeg、录制器与 CARLA 后，[遮挡质检](#evidence-3)复验 480 帧，三份输出一致，三次首帧重现无遗漏。[410 项单测](#evidence-4)覆盖依赖、隔离、检查点、乱序及来源。

## 交通流 · `0b3f61a`

[保持](ARCHITECTURE_CN.md#交通流模块的分工)入口、生成顺序、格式、单时钟和默认关闭遮挡探针。摘要、采集与离线核验共用无 CARLA 的只读数量、半径、种子及固定主体规则。显式取原点，同一工厂生成的各计划须隔离备用点。行人抽样与清理、到达分离。

分两次启动复录[原配置](TRAFFIC_POPULATION_CN.md)。[对照](#evidence-5)抽样、速度、首目的地和逐帧位置一致，零时差。随机 8721–8732 共 21 主体 84 条，混合 7497–7504 共 18 主体 104 条，含六路实例。401 项通过。随机、同种子、换种子、混合、容量不足五段退出码与 JSON 字节一致。

## 通用采集 · `3b03949`

Linux CARLA 1.0、CPython 3.12。保持命令、退出码、格式、物理、渲染及重试。运行库禁导入测试与 CLI，离线核验无需 CARLA。核对 15 类读写与核验，预查哈希，已提交索引各扫一次。保留批量生成、同步等待及清理。调度共用重试、暂停、恢复和发布，检查锁、限次及损坏错配拒收。

| 验收 | 结果 |
| --- | --- |
| [单测](#evidence-6) | 328 项通过，含原 305 项。 |
| [六段实录](#evidence-7) | 两轮 RGB/激光恢复异步。另测鱼眼/HSS、全传感器、路侧双车和 CAM。共 35 组 109 条。 |
| [标定](#evidence-8) | 13 配置四图 88 组，鱼眼 30 对中 20 对 <3 px，中位 1.56 px。 |
| [光流](#evidence-9)与[双灯](#evidence-10) | 23 和 80 帧零偏差，第 41 帧换相，160 框分类全对。 |
| [串行](#evidence-11) | 两图两天气八项。第 3 项超时留三组重试一次，第 6 项强停调度器后复用原目录。九次尝试，发布 80 组 160 条。 |
| [并行](#evidence-12) | 每组前两项，每端口四项。80 步 160 文件均匹配，端口无重叠，检出跨服 RGB/PLY 互换。两批均无漏采、重复发布或重录。 |
| [旧串行](#evidence-13)和[并行](#evidence-14) | 各 100 项共 2,000 组 4,000 条，JSON 字节一致。 |

并行首轮帧通过但日志审计失败，恢复 `TM port` 后重跑才计入。串行从初始化日志首笔写入起即可恢复，保留正退出码失败判定。保留 `from data_recorder import DataRecorder`，用 `command_factory` 替代 CLI 补丁。移除 `ActorTree.init_legacy` 及单体生成方法。[S2 容量](S2_PARALLEL_CN.md)

## 复跑

独占服务跑[基础测试](../TODO.md)（`tests/smoke_recording.py`、`tests/smoke_sensor_profiles.py`）、[光流](CONTROLLED_MOTION_CN.md)及[双灯](YOLO_TRAFFIC_LIGHTS_CN.md)后停服。托管批次预留 3670–3673、3680–3683 和 8000。`original` 指向本地 100 项计划。

```sh
.venv/bin/python -m unittest discover -s tests
out=$(mktemp -d "$PWD/raw_data/architecture-XXXXXXXX")
original=raw_data/audits/s2_parallel_20261218/single/batch
.venv/bin/python tests/smoke_capture_batch.py "$out/serial" --per-cell 2 --port 3670
.venv/bin/python tests/smoke_parallel_batch.py probe "$original" "$out/parallel" --port 3670
.venv/bin/python tests/validate_parallel_batch.py "$out/parallel"
```

## 本地证据

采集机目录 `raw_data/audits/`，数据和报告均未入库。

`project_architecture_20261220/`

- <a name="evidence-1"></a>`report.json`
- <a name="evidence-2"></a>`batch.verify.json`
- <a name="evidence-3"></a>`quality/comparison.json`
- <a name="evidence-4"></a>`unit.log`

`traffic_architecture_20261220/`

- <a name="evidence-5"></a>`report.json`

`architecture_20261218/`

- <a name="evidence-6"></a>`unit-final.log`
- <a name="evidence-7"></a>`recordings.json`
- <a name="evidence-8"></a>`real.log`
- <a name="evidence-9"></a>`hooks/flow/record_2026_1220_1554/motion_flow_acceptance.json`
- <a name="evidence-10"></a>`hooks/evaluation/acceptance.json`
- <a name="evidence-11"></a>`serial_final/result.json`
- <a name="evidence-12"></a>`parallel_final/result.json`
- <a name="evidence-13"></a>`single.after.json`
- <a name="evidence-14"></a>`parallel.after.json`
