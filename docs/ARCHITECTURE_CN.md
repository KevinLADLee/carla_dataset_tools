# CARLA 1.0 采集架构

[English version](ARCHITECTURE.md)

单次和批量共用录制器，逐段核验。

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

## 数据流

| 阶段 | 约束 |
| --- | --- |
| [请求](../config/config_manager.py) | [配置](../config/capture.py)保存来源、原文、有效配置和地图覆盖，展开路线并命名主体。仅具名配置支持 `CARLA_MAP`。 |
| [运行参数](../config/capture.py) | 主机、端口、渲染、尝试 ID 和输出独立于场景。[批次](../batch/runtime.py)锁资源并启动 `options.command(path)`。 |
| [会话](../recorder/session.py) | 管服务、时钟和清理。[主体树](../recorder/actor_tree.py)与[交通流](../recorder/traffic_flow.py)共享快照。 |
| [索引](../recorder/index_manager.py) | 写齐才收组，分段刷盘，用原子[检查点](../core/index_checkpoint.py)公布可读前缀。 |
| [调度](../batch/scheduler.py) | 派发、重试、重启对账并按计划发布。 |
| [发布](../core/publication.py) | `discover_recordings` 查清单与索引，[核验](../core/verification/)逐帧解码。[读取器](../core/recording_reader.py)用 `frame_groups` 对齐主体。 |

每个世界单时钟、固定步长。采样步等齐回调与写入，按帧号和时间对齐。慢渲染只增耗时，缺帧失败。[交通流](TRAFFIC_FLOW_CN.md)管过街、车流和灯态，仅[遮挡质检](OCCLUSION_QA_CN.md)开启独立射线。

## 诊断

| 文件 | 含义 |
| --- | --- |
| `capture.yaml`、可选 `capture.resolved.yaml` | 原请求与展开路线。地图覆盖见录制清单。 |
| `dataset_info.json` | 出错时有已提交组为 `partial`，否则 `failed`。录满并清理后才记 `complete`，离线报告另查 `passed`。 |
| `batch_plan.json`、`batch_state.json` | S2 固定顺序、摘要和尝试上限，跟踪进度。同一 YAML 可建多项，恢复核对清单和数据。 |
| `batch_acceptance.json` | 每项发布一个已验结果，其余留查。限本地普通文件，拒软链、`NaN` 和 `Infinity`。Town10HD 沿用专用格式。 |

[依赖测试](../tests/test_architecture.py)要求配置独立，核心仅依赖配置和离线库。批次与录制共用两层，经文件和参数通信。CLI 管参数、日志及退出码。标注与质检无需预览或模拟器。

## 单次采集和场景控制

使用光追显卡，预留端口 3470–3473，在仓库根目录运行[三帧示例](examples/scene.sh)。

```sh
bash docs/examples/scene.sh config/profiles/fisheye_hss.yaml
```

等价的 Python 示例使用端口 3670–3673。复用独立服务时省略 `launch_server`。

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
print(directory, report["verified_frame_groups"])
```

请求只读。按名加载传 `profile="simple"`，核验省略 `source`。兼容 `start_record`。

继承 `DataRecorder` 时，`setting_world_and_actors(config)` 先调父类。钩子禁推进时钟，异常阻止提交当前组。

1. 第 0 步起先控制，再调 `before_tick(step)`。
2. 会话推进一步并取快照，跳采也查行人到达。
3. 按 `frame_step` 采样，写完传感器后调 `on_sample(snapshot)`。按绝对帧号和时间记[真值](../tools/quality/capture.py)，再记行人、灯态与索引。

仅主线程临时接管并恢复 SIGINT/SIGTERM。[运动](../tests/smoke_motion_flow.py) · [灯态](../tests/record_yolo_traffic_lights.py)

## 直接提交和恢复批次

[并行示例](S2_PARALLEL_CN.md#使用方式)会自动生成两段短录制请求。以下 Python 代码使用两份内置配置，需要光追显卡。首次运行需空目录，预留端口 3670–3673 和 3680–3683 自动启停两台服务。串行时把 `ports` 改为 `port=3670`，删除 `start_interval`。

```python
from batch import BatchOptions, batch_status, run_batch
from core.verification import verify_batch

root = "raw_data/demo_batch"
inputs = ["config/examples/capture.yaml", "config/profiles/fisheye_hss.yaml"]
options = BatchOptions(ports=(3670, 3680), launch_server="capture", start_interval=4)
code = run_batch(root, inputs, options=options)
print(code, batch_status(root)["counts"])
if code == 0:
    print(verify_batch(root)["passed"])
```

恢复时沿用原端口池，省略输入，等锁 180 秒。

```python
from batch import BatchOptions, run_batch

code = run_batch("raw_data/demo_batch", options=BatchOptions(wait_lock=180))
print(code)
```

`command_factory(config, options)` 可包装 `options.command(config)`，保留请求、输出、端口、尝试 ID 和清单。仅 CLI 默认 `handle_signals=True`，等任务完成再暂停。

初始化、锁或计划错误抛异常，仅完成返回 0。[串行](S2_BATCH_CN.md) · [并行](S2_PARALLEL_CN.md)

## 交通流模块的分工<a name="traffic-module-responsibilities"></a>

| 入口 | 约束 |
| --- | --- |
| [交通](../config/traffic.py)与[校验](../config/validation.py) | 车辆和行人配置只读。`requested` 为固定加随机。 |
| [工厂](../recorder/actor_factory.py)与[主体树](../recorder/actor_tree.py) | `prepare_spawn_commands(config)` 返回 `SpawnPlan`，含原点、父级 `.commands`、车辆参数和有序备用点。碰撞重试保留原计划。 |
| [行人采样](../recorder/walker_sampling.py) | 每轮独立候选与随机状态，按水平半径筛选，先抽终点再选蓝图。 |
| [过街](../recorder/pedestrians.py)与[交通流](../recorder/traffic_flow.py) | 指定和随机行人共用快照及生命周期。 |
| [会话](../recorder/session.py)与[名册](../core/verification/population.py) | 复制 `tree.spawn_origin`。挂载失败保留已登记车辆 ID 和首个异常，离线独立复算距离。 |

## 新增传感器

1. 按实机更新[蓝图属性](../config/sensor_attributes_1_0.json)。默认每帧一文件，共享 CSV、附加原件和事件在[目录](../config/sensor_catalog.py)声明。
2. 实现 `Sensor.save_to_disk_impl`，注册到 `SENSOR_WRITERS`。CSV 继承 [TableSensor](../recorder/table_sensor.py)，参照 [GNSS](../recorder/gnss.py) 定义字段顺序、坐标与 `measurement`。
3. [相机](../core/verification/cameras.py)或[其他](../core/verification/nonvisual.py)解码器独立声明类型，查字节、元数据和计数。
4. 先定[标准](SENSOR_ACCEPTANCE_CN.md)，跑架构测试、实录及错误对照。

```sh
uv run -m unittest tests.test_architecture
```

## 离线部署

`config/` 与 `core/` 同级。CLI 另带 `tools/verify_recording.py`。仅[读取](RECORDING_READER_CN.md)可信本地归档。

```sh
uv pip install 'numpy>=1.24.4,<2' transforms3d 'pyyaml>=6' opencv-python plyfile 'zstandard>=0.22,<1'
```

用 `core.geometry`、`bbox.to_open3d()` 和 [CARLA 转换](../recorder/carla_transform.py)取代 `core.transform`，保留旧序列化路径。[回归](ARCHITECTURE_REGRESSION_CN.md)
