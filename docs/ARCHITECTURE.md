# CARLA 1.0 采集架构

## 重构前确定的验收标准

以本地提交 `3b03949` 为行为基线。保留 CLI 参数、退出码、YAML、数据文件、检查点和批次发布格式。无需转换历史 CARLA 1.0 实录。本次不调整仿真、渲染或重试参数。

| 范围 | 通过条件 |
| --- | --- |
| 依赖方向 | 采集、调度和核验可从 Python 导入。正式模块不导入测试或命令行入口。仅部署运行代码即可核验实录，无需测试目录、CARLA 服务或加载 CARLA 绑定。 |
| 传感器与索引 | 15 种配置蓝图均有对应写入器、读取规则和核验器。增加或遗漏类型时有自动检查。核验多主体时每份主索引和传感器索引只流式解析一次，保留独立的检查点哈希预校验与已提交前缀语义。 |
| 采集 | 车辆、路侧单元和传感器共用正式批量生成流程。保留非实时同步、渲染等待、资源清理及失败清单。用 CARLA 1.0 实录两轮 RGB 和 LiDAR，额外覆盖鱼眼与 HSS、多主体 V2X。逐帧校验帧号、时间戳和解码数量。 |
| 调度 | 串行、并行复用计划、状态转移、重试、检查点恢复和发布。覆盖断服、占锁、限次、暂停、重启去重、错误来源与损坏数据拒绝发布。用真实双实例跑短队列，重复执行不新增尝试。 |
| 历史与回归 | 现有 305 项单元测试与新增用例通过。对原串行和并行各 100 项实录重做全量离线核验，JSON 与基线逐字段一致。记录实测范围和待办。 |

## 从哪里扩展

| 需要做什么 | 入口 | 谁负责保证一致性 |
| --- | --- | --- |
| 加载 YAML、校验采样和传感器属性 | [ConfigManager](../config/config_manager.py) 和 [传感器目录](../config/sensor_catalog.py) | 路线展开、匿名主体命名与原始字节保存在同一次加载结果中 |
| 接入场景、控制世界 | [DataRecorder](../recorder/session.py)、[仿真设置](../recorder/simulation.py)、[请求归档](../recorder/archive.py) | 一个会话独占一个世界，按帧等待回调和写入，退出时恢复资源 |
| 新增主体或传感器 | [ActorFactory](../recorder/actor_factory.py) 准备命令，[ActorTree](../recorder/actor_tree.py) 执行并拥有生成结果 | 父主体先于挂载生成，成功的节点逐个登记以便失败时清理 |
| 调整批次派发、重试、恢复 | [batch](../batch/) | [运行参数与锁](../batch/runtime.py)、[状态与恢复](../batch/state.py)、[派发顺序与时间](../batch/dispatch.py) 分开。仅 [Scheduler](../batch/scheduler.py) 收取进程结果并发布 |
| 联合读取、核验或接下游格式 | [RecordingReader](../core/recording_reader.py)、[core.verification](../core/verification/) | 每组使用同一世界帧与时间戳。各路解码和来源校验都通过才增加已验收组数 |

三个通用 CLI 分别负责参数解析和退出码。业务代码直接导入下层模块。批次通过 [RecorderOptions.command](../recorder/options.py) 启动独立进程，保留端口锁继承、异常隔离和逐次日志。Town10HD 专项入口复用命令和 JSON 原子发布，仍单独运行遮挡与首帧再现专项验收脚本。

### 单次采集和场景控制

从仓库根目录运行。下面使用一个可用的本机独占端口组，录制器负责启停服务。外部专用服务省略 `launch_server`。

```python
from pathlib import Path
from config.config_manager import ConfigManager
from recorder.session import DataRecorder, RecorderOptions
from core.verification import verify_recording

request = Path("config/profiles/fisheye_hss.yaml")
manager = ConfigManager()
config = manager.load_config(request)
options = RecorderOptions(port=3670, launch_server="capture", output_root=Path("raw_data/demo"))
recorder = DataRecorder(options)
recorder.start_record(config, source_bytes=manager.source_bytes, config_source="file")
report = verify_recording(recorder.base_save_dir, request)
if not report["passed"]:
    raise RuntimeError(report["error"])
```

自定义场景可继承 `DataRecorder`。准备场景时在 `setting_world_and_actors(config)` 中先调用父类实现。每个世界步按以下顺序运行。

1. 执行主体控制，再调用 `before_tick(step)`。步号从 0 开始，适合移动目标或切换灯态。
2. 会话驱动一次世界 tick 并取得对应快照。不要在两个逐帧钩子中再次推进世界。
3. 命中 `frame_step` 时等待各路写入，然后调用 `on_sample(snapshot)`，可用绝对帧号和仿真时间保存独立真值。随后记录行人与可见性证据并收集索引。钩子抛错时当前组不提交。

实用示例见[动态光流](../tests/smoke_motion_flow.py)和[信号灯换相](../tests/record_yolo_traffic_lights.py)。主线程只在采集期间临时接管 SIGINT 和 SIGTERM，结束后恢复原处理器。后台线程不修改进程信号。

### 直接提交和恢复批次

以下示例要求两个已就绪的专用实例。串行时把 `ports=(3670, 3680)` 换为 `port=3670`。首次提交要求空目录及自包含 YAML。

```python
from batch import BatchOptions, batch_status, run_batch
from core.verification import verify_batch

root = "raw_data/demo_batch"
options = BatchOptions(ports=(3670, 3680), start_interval=4)
code = run_batch(root, ["day.yaml", "night.yaml"], options=options)
print(code, batch_status(root)["counts"])
if code == 0:
    print(verify_batch(root)["passed"])
```

恢复用 `run_batch(root, options=BatchOptions(wait_lock=180))`。调用者可通过 `command_factory(config, options)` 为每次尝试构造 argv，例如给 `options.command(config)` 增加性能监控。子进程仍须把同一请求写到指定的 `output_root`，保留端口、尝试标识和结果清单。库默认保留宿主的信号处理，CLI 启用 `handle_signals=True` 以便等待当前任务结束后暂停。初始化、锁冲突、计划损坏会抛出异常，正常完成返回 0，未完成返回非零。详见[串行](S2_BATCH.md)与[并行](S2_PARALLEL.md)。

### 新增传感器

1. 从实际 CARLA 1.0 蓝图获取属性并更新 [属性白名单](../config/sensor_attributes_1_0.json)。默认存储为每帧一个文件。共享 CSV、附加 raw 文件或事件回调的例外在 [sensor_catalog](../config/sensor_catalog.py) 声明。
2. 在 `recorder/` 实现 `Sensor.save_to_disk_impl` 并注册到 `SENSOR_WRITERS`。主数据为追加 CSV 时可继承 [TableSensor](../recorder/table_sensor.py)，定义有序字段、坐标说明和 `measurement`。可参考 [GNSS](../recorder/gnss.py)。
3. 在 [相机](../core/verification/cameras.py) 或 [非视觉](../core/verification/nonvisual.py) 核验器中加入真实字节、元数据和计数检查。写入器与解码器分别声明支持类型，交叉测试可发现单边遗漏。
4. 先补受控场景的[验收标准](SENSOR_ACCEPTANCE.md)，再跑 `.venv/bin/python -m unittest tests.test_architecture` 和服务端集成验收。新增类型也要包含错误数据的对照。

### 只部署离线读取与通用核验

保持 `core/` 和 `config/` 的相对位置，安装 NumPy、transforms3d、PyYAML、OpenCV 和 plyfile。命令行另带 `tools/verify_recording.py`。Python 直接导入 `core.verification.verify_recording` 或 `verify_batch`，报告中的 `passed` 表示核验结果。读取未结束录制、选择传感器和多主体扫描见[读取接口](RECORDING_READER.md)。仅处理可信本地录制。

## 验收结果

在 CARLA 1.0 Linux 发行包与对应 CPython 3.12 wheel 上完成回归。以下实录、日志和报告都保留在本地，链接相对于仓库，数据不进入版本控制。

| 检查 | 结果 |
| --- | --- |
| [单元测试](../raw_data/audits/architecture_20261218/unit-final.log) | 328 项通过。覆盖新旧入口、独立部署、帧组流式读取、扩展时序、配置与写入器对应关系及中断边界 |
| [基础与全传感器实录](../raw_data/audits/architecture_20261218/recordings.json) | 两轮基础采集、鱼眼与 HSS、全传感器车、两车与路侧单元、自车间 CAM 共 6 段，35 组、109 条观测，覆盖 15 种蓝图。两轮基础实录退出后世界均恢复异步推进 |
| [地图与标定](../raw_data/audits/architecture_20261218/real.log) | 13 份内置配置在四张地图核对 88 组传感器。鱼眼重投影 30 对匹配中 20 对小于 3 px，中位误差 1.56 px |
| [动态光流](../raw_data/audits/architecture_20261218/hooks/flow/record_2026_1220_1554/motion_flow_acceptance.json) 与 [双灯换相](../raw_data/audits/architecture_20261218/hooks/evaluation/acceptance.json) | 调用场景钩子实录 23 帧光流和 80 帧双灯，最大时差均为 0。双灯第 41 帧互换，160 个导出框的类别错误为 0 |
| [单实例](../raw_data/audits/architecture_20261218/serial_final/result.json) | 两地图、两天气共 8 项。第 3 项超时后保留 3 个部分帧组，重试一次。第 6 项杀停调度器后接回原目录。9 次尝试，发布 80 组、160 条观测。漏采、重复发布、重放新增录制均为 0 |
| [双实例](../raw_data/audits/architecture_20261218/parallel_final/result.json) | 取原队列每种组合的前两项，两个端口各完成 4 项。80 个 tick 与索引一致，160 个文件来源均正确，同端口重叠、串帧、漏采、重复发布与重放新增均为 0。副本中替换另一实例的 RGB 和 PLY，均在目标帧检出 |
| [历史串行](../raw_data/audits/architecture_20261218/single.after.json) 和 [历史并行](../raw_data/audits/architecture_20261218/parallel.after.json) | 两批各 100 项，共 2,000 个完整帧组和 4,000 条观测。分别与 `3b03949` 在同一数据上输出的完整 JSON 逐字节相同 |

首轮双实例采集和逐帧核验通过，独立日志审计因 TM 端口文本变化失败。恢复 `TM port` 字段后新建批次重跑，表格只统计通过独立审计的最终批次。串行初始设置从首次写入初始化日志起可恢复，已记录的正退出码在重启后也沿用原失败判定。两个中断点另有离线故障注入。

原有命令行选项及 `from data_recorder import DataRecorder` 保留。未继续维护无人调用的 `ActorTree.init_legacy` 和逐个生成的旧工厂方法。原排队脚本若修改命令行模块内部函数，可改用 `command_factory`。本次未重录两批 100 项、长时 Town10HD 或双实例真实断服场景，原容量数据见 [S2 并行实测](S2_PARALLEL.md)。

### 复跑

先在专用服务上按 [基础回归](../TODO.md) 执行 `tests/smoke_recording.py` 与 `tests/smoke_sensor_profiles.py`。场景钩子的实录和核验命令见[动态光流](CONTROLLED_MOTION.md)与[双灯换相](YOLO_TRAFFIC_LIGHTS.md)。关闭手工服务后，以下两个短批次自行启停服务，需空闲端口 3670–3673、3680–3683 和 8000。将 `original` 设为本机已有的 100 项计划目录。

```sh
.venv/bin/python -m unittest discover -s tests
out=$(mktemp -d "$PWD/raw_data/architecture-XXXXXXXX")
original=raw_data/audits/s2_parallel_20261218/single/batch
.venv/bin/python tests/smoke_capture_batch.py "$out/serial" --per-cell 2 --port 3670
.venv/bin/python tests/smoke_parallel_batch.py probe "$original" "$out/parallel" --port 3670
.venv/bin/python tests/validate_parallel_batch.py "$out/parallel"
```
