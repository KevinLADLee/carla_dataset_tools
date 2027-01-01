# CARLA 1.0 采集架构

[English version](ARCHITECTURE.md)

项目以一段可独立核验的原始录制为基本单位。单次采集和批量作业使用相同的录制器。选择入口时，先区分要修改的是**采集请求、仿真时钟、作业调度，还是数据读取**。

```mermaid
flowchart LR
    Y["YAML / profile"] --> C["config · 解析请求"]
    C --> R["recorder · 单世界录制"]
    C --> B["batch · 冻结计划与派发"]
    B -->|每次尝试独立进程| R
    R --> D["record_* · 数据与检查点"]
    D --> V["core.verification · 离线核验"]
    V -->|批次逐项通过| P["batch_acceptance.json"]
    D -->|独立录制| I["core · 按帧读取"]
    P -->|选出正式段| I
    I --> T["专项质检 / 预览 / 标注"]
```

## 谁负责什么

| 关注点 | 首先读这里 | 持有的状态与职责 |
| --- | --- | --- |
| 录什么 | [ConfigManager.load_request](../config/config_manager.py) 和 [CaptureRequest](../config/capture.py) | 一次加载得到原始 YAML、有效配置、来源和地图覆盖。只对具名 profile 应用 `CARLA_MAP`。路线展开与匿名主体命名在这里完成。 |
| 在哪里运行 | [RecorderOptions](../config/capture.py) 和 [批次运行参数](../batch/runtime.py) | 主机、端口、渲染模式、尝试标识和输出目录与场景 YAML 分开。批次锁住资源，用 `options.command(path)` 启动独立录制进程。 |
| 谁推进世界 | [DataRecorder.record](../recorder/session.py) | 一次会话管理服务、世界与资源释放。[ActorTree](../recorder/actor_tree.py) 持有主体和传感器，[TrafficFlow](../recorder/traffic_flow.py) 组合交通行为，共用会话快照。 |
| 哪些帧可读 | [IndexManager](../recorder/index_manager.py) 和 [检查点](../core/index_checkpoint.py) | 传感器与辅助写入全部成功后才收集帧组。索引按段刷盘，最后原子替换 `dataset_info.json`，公布可读前缀。 |
| 哪些作业可重试 | [Scheduler](../batch/scheduler.py) | 负责派发、重试、重启对账和最终提交。计划定义任务身份，调度状态记录每次尝试，任务按计划顺序发布。 |
| 哪些录制可交付 | [发布清单](../core/publication.py)、[离线核验](../core/verification/) 和 [RecordingReader](../core/recording_reader.py) | `discover_recordings` 选段，`verify_recording` 或 `verify_batch` 解码核验，`frame_groups` 对齐多主体数据。目录发现只检查清单和索引等信息，不能代替逐帧核验。 |

## 三个关键约束

**一个世界只有一个采集时钟。** 非实时采集固定仿真步长。每个采样步等待所有必需回调和写入完成，渲染变慢只增加墙钟耗时。以世界帧号和仿真时间戳联合对齐，缺帧直接失败。过街、背景交通和信号灯使用[基础交通流](TRAFFIC_FLOW_CN.md)，遮挡自然产生。独立射线证据只由[专项质检](OCCLUSION_QA_CN.md)显式开启。

**采集完成、核验通过和批次发布各有凭据。** 排查故障时按下表查找数据归属。

| 文件 | 能回答的问题 |
| --- | --- |
| `capture.yaml`、可选的 `capture.resolved.yaml` | 当时读取了什么请求，外部路线展开成什么内容。有效地图覆盖记录在录制清单中。 |
| `dataset_info.json` | 哪些帧组已经提交。发生异常时有已提交组记为 `partial`，否则为 `failed`。清理完成且满足计划帧数后才能写 `complete`。离线核验另看报告的 `passed`。 |
| `batch_plan.json`、`batch_state.json` | S2 计划固定作业顺序、输入摘要和尝试上限，状态文件跟踪进度。恢复时核对已有尝试的清单和数据。重复提交同一 YAML 可以是两个不同作业。 |
| `batch_acceptance.json` | S2 每个作业只选择一个验收通过的尝试。下游按清单发现正式段，保留其他尝试供诊断。Town10HD 专项批次保留原有格式。 |

发现和核验批次时，`batch_acceptance.json` 必须是本地普通文件。软链接以及包含 `NaN` 或 `Infinity` 常量的发布清单都会被拒绝。

**依赖从入口指向共享代码。** `config` 独立解析请求，`core` 只依赖配置与离线库。`batch` 和 `recorder` 分别依赖这两层，通过进程参数和文件协作。标注和离线质检直接读取归档，两者均无需加载视频预览或模拟器。CLI 负责参数、日志和退出码。[依赖测试](../tests/test_architecture.py)检查导入方向、独立部署与传感器写读一致性。

## 从哪里扩展

### 单次采集和场景控制

从仓库根目录运行。下面使用一个可用的本机独占端口组，录制器负责启停服务。外部专用服务省略 `launch_server`。

```python
from pathlib import Path
from config.config_manager import ConfigManager
from config.capture import RecorderOptions
from recorder.session import DataRecorder
from core.verification import verify_recording

source = Path("config/profiles/fisheye_hss.yaml")
request = ConfigManager().load_request(source)
options = RecorderOptions(port=3670, launch_server="capture", output_root=Path("raw_data/demo"))
directory = DataRecorder(options).record(request)
report = verify_recording(directory, source)
if not report["passed"]:
    raise RuntimeError(report["error"])
```

使用内置配置时可调用 `ConfigManager().load_request(profile="simple")`。请把请求中的配置字典视为只读。已有 `start_record(config, ...)` 调用仍可运行。新代码直接传递请求，避免分开传递配置和原始字节。

自定义场景可继承 `DataRecorder`。准备场景时在 `setting_world_and_actors(config)` 中先调用父类实现。每个世界步按以下顺序运行。

1. 执行主体控制，再调用 `before_tick(step)`。步号从 0 开始，适合移动目标或切换灯态。
2. 会话驱动一次世界 tick 并取得对应快照。不要在两个逐帧钩子中再次推进世界。
3. 命中 `frame_step` 时等待各路写入，然后调用 `on_sample(snapshot)`，可用绝对帧号和仿真时间保存独立真值。随后记录行人、灯态并收集索引。专项 [QualityRecorder](../tools/quality/capture.py) 在这个钩子中采样独立可见性证据。钩子或组件抛错时当前组不提交。跳过的世界帧仍检查行人是否到达终点。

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

恢复用 `run_batch(root, options=BatchOptions(wait_lock=180))`。调用者可通过 `command_factory(config, options)` 为每次尝试构造 argv，例如给 `options.command(config)` 增加性能监控。子进程仍须把同一请求写到指定的 `output_root`，保留端口、尝试标识和结果清单。库默认保留宿主的信号处理，CLI 启用 `handle_signals=True` 以便等待当前任务结束后暂停。初始化、锁冲突、计划损坏会抛出异常，正常完成返回 0，未完成返回非零。详见[串行](S2_BATCH_CN.md)与[并行](S2_PARALLEL_CN.md)。

<a name="traffic-module-responsibilities"></a>

### 交通流模块的分工

| 改动目标 | 所在模块 | 约束 |
| --- | --- | --- |
| 新增或校验交通参数 | [config/traffic.py](../config/traffic.py) 与 [基础校验](../config/validation.py) | `vehicle_population` 和 `pedestrian_population` 返回独立的只读参数。配置摘要、生成和核验都用 `requested` 表示固定数量加随机数量。配置层不加载 CARLA。 |
| 调整车辆选点和碰撞补位 | [ActorFactory](../recorder/actor_factory.py) 与 [ActorTree](../recorder/actor_tree.py) | 每次准备生成命令返回一个 `SpawnPlan`，包含原点、父主体命令、车辆参数及有序备用点。执行时碰撞补位只更新本次实际命令，保留原计划。 |
| 调整行人分布与选点 | [WalkerSampler](../recorder/walker_sampling.py) | 每次录制独立持有候选点和随机数状态。使用同一水平半径规则，保留先抽取目标再选蓝图的顺序。 |
| 修改到达行为、控制器或轨迹 | [Crossings](../recorder/pedestrians.py) 和 [TrafficFlow](../recorder/traffic_flow.py) | 行人生成、控制、销毁与轨迹写入共享原有生命周期。指定路线和随机行人共用快照。 |
| 接入录制或离线检查 | [会话](../recorder/session.py) 和 [名册校验](../core/verification/population.py) | 会话通过 `tree.spawn_origin` 取得原点副本，由树接管其车辆。传感器挂载失败时，失败清单仍保存已登记的车辆及背景车 ID。诊断失败保留原始异常。 |

直接调用内部 `ActorFactory.prepare_spawn_commands(config)` 的代码可通过返回值的 `.commands` 访问原来的命令序列。正式录制入口、批次和 YAML 无需更改。离线核验独立计算归档出生点与原点的距离，避免生成端的筛选错误被同一算法掩盖。

### 新增传感器

1. 从实际 CARLA 1.0 蓝图获取属性并更新 [属性白名单](../config/sensor_attributes_1_0.json)。默认存储为每帧一个文件。共享 CSV、附加 raw 文件或事件回调的例外在 [sensor_catalog](../config/sensor_catalog.py) 声明。
2. 在 `recorder/` 实现 `Sensor.save_to_disk_impl` 并注册到 `SENSOR_WRITERS`。主数据为追加 CSV 时可继承 [TableSensor](../recorder/table_sensor.py)，定义有序字段、坐标说明和 `measurement`。可参考 [GNSS](../recorder/gnss.py)。
3. 在 [相机](../core/verification/cameras.py) 或 [非视觉](../core/verification/nonvisual.py) 核验器中加入真实字节、元数据和计数检查。写入器与解码器分别声明支持类型，交叉测试可发现单边遗漏。
4. 先补受控场景的[验收标准](SENSOR_ACCEPTANCE_CN.md)，再跑 `.venv/bin/python -m unittest tests.test_architecture` 和服务端集成验收。新增类型也要包含错误数据的对照。

### 只部署离线读取与通用核验

保持 `core/` 和 `config/` 的相对位置，安装 NumPy、transforms3d、PyYAML、OpenCV 和 plyfile。命令行另带 `tools/verify_recording.py`。Python 直接导入 `core.verification.verify_recording` 或 `verify_batch`，报告中的 `passed` 表示核验结果。读取未结束录制、选择传感器和多主体扫描见[读取接口](RECORDING_READER_CN.md)。仅处理可信本地录制。


### 坐标转换与迁移

离线类型从 `core.geometry` 导入，Open3D 框使用 `bbox.to_open3d(color=[0., 0., 0.])`。需要 CARLA 对象转换时，从 [recorder.carla_transform](../recorder/carla_transform.py) 导入原来的转换函数。`core.transform` 已移除，历史几何对象的序列化路径保持不变。

[验收标准、实录对照和复跑方法](ARCHITECTURE_REGRESSION_CN.md)单独维护。
