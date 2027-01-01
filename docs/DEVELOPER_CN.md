# CARLA 1.0 开发指南

[English version](DEVELOPER.md)

按[安装指南](USER_GUIDE_CN.md#安装)准备环境，在仓库根目录执行命令。Python 示例可用 `uv run python` 运行。

[代码导航](#代码导航) · [场景配置](#配置场景) · [Python 接口](#录制与验证) · [路线与 V2X](#控制场景主体) · [扩展与测试](#扩展与测试)

## 代码导航

| 任务 | 入口 |
| --- | --- |
| 输入 | [ConfigManager](../config/config_manager.py) 保留 YAML 原文，[RecorderOptions](../config/capture.py) 管理进程参数。 |
| 录制 | [DataRecorder](../recorder/session.py) 控制时钟并清理资源，`ActorTree` 管理传感器，`IndexManager` 提交完整帧组。 |
| 批次 | [run_batch 和 batch_status](ARCHITECTURE_CN.md#直接提交和恢复批次) 提交、恢复和查询任务，`discover_recordings` 筛选已发布录制。 |
| 离线 | [RecordingReader](RECORDING_READER_CN.md) 按帧对齐可信归档。`verify_recording` 和 `verify_batch` 无需 CARLA 绑定。 |

## 配置场景

运行 `uv run tools/config_validate.py --profile simple` 可先检查内置场景。要以 20 Hz 录制一秒 RGB，将以下内容保存为仓库根目录的 `demo.yaml`。复用 `&rgb` 时分别指定名称和位姿。

```yaml
# Save ceil(frame_total / frame_step) groups, starting at tick 0.
recording: {map: Town02_Opt, weather: ClearNoon, frame_total: 20, frame_step: 1}
world_settings:
  synchronous_mode: true
  fixed_delta_seconds: 0.05
  # With substepping, fixed_delta_seconds <= max_substep_delta_time * max_substeps.
  substepping: true
  max_substep_delta_time: 0.01
  max_substeps: 10
sensor_templates:
  rgb: &rgb
    type: sensor.camera.rgb
    image_size_x: 800
    image_size_y: 600
    fov: 90
actors:
  - type: vehicle.tesla.model3
    name: ego
    spawn_point: 1
    sensors:
      - <<: *rgb
        name: front
        spawn_point: {x: 2.0, y: 0.0, z: 1.5}
```

离线校验配置，列出地图、天气预设和传感器 ID。`CARLA_MAP` 仅对按名称加载的配置生效。

```python
from config.config_manager import ConfigManager

cm = ConfigManager()
maps = {
    cm.load_config(cm.profiles_dir / f"{name}.yaml")["recording"]["map"]
    for name in cm.list_profiles()
}
print(sorted(maps))
print(sorted(cm.VALID_WEATHER_PRESETS))
print(sorted(cm.VALID_SENSOR_TYPES))
```

- YAML 上限 10 MiB。语法、字段、重名和属性错误抛出 `ConfigValidationError`。用 `client.get_available_maps()` 核对服务端地图。
- 同步步长不超过 0.1 秒。慢速周期传感器的 `sensor_tick / fixed_delta_seconds` 须为 `frame_step` 的正因数。
- 视角和信号灯配时见[默认配置](../config/profiles/default.yaml)。省略 `traffic_lights` 沿用地图配时，该节加 `record_states: true` 记录灯态。
- [背景交通](TRAFFIC_POPULATION_CN.md#日常配置)在固定出生点外另加 `other_vehicles.count` 辆随机车辆。

## 录制与验证

在光追显卡上运行内置的三帧鱼眼和 HSS 示例，预留端口 3470–3473。

```sh
bash docs/examples/scene.sh config/profiles/fisheye_hss.yaml
```

Python 版本使用端口 3670–3673。要录制自己的 RGB 场景，设为 `source = Path("demo.yaml")`。

```python
from pathlib import Path
from config.capture import RecorderOptions
from config.config_manager import ConfigManager
from core.verification import verify_recording
from recorder.session import DataRecorder

source = Path("config/profiles/fisheye_hss.yaml")
request = ConfigManager().load_request(source)
options = RecorderOptions(port=3670, launch_server="capture")
directory = DataRecorder(options).record(request)
report = verify_recording(directory, source)
if not report["passed"]:
    raise RuntimeError(report["error"])
print(directory, report["verified_frame_groups"])
```

勿修改请求。指定源文件时逐字节复验（含注释）。`capture.resolved.yaml` 固化外部路线。

[继承会话](ARCHITECTURE_CN.md#单次采集和场景控制)时先调用父类初始化。控制后用 `before_tick(step)`，写盘后、提交索引前用 `on_sample(snapshot)`。钩子内禁止推进时钟。

## 控制场景主体

主体名称可省略，指定时须唯一。出生点用索引或右手系位姿（米、度）。在独占场景中设置天气和位姿时注意[坐标转换](../recorder/carla_transform.py)。

```python
import carla
from core.geometry import Transform
from recorder.carla_transform import transform_to_carla_transform

def configure_scene(world, actor, pose: Transform):
    world.set_weather(carla.WeatherParameters(cloudiness=80.0))
    actor.set_transform(transform_to_carla_transform(pose))
    return world.get_map().get_spawn_points()
```

**路线。** 用[编辑器](USER_GUIDE_CN.md#路线编辑器)或手写至少两个 CARLA 原生坐标点 `x, y, z`。每车二选一。

- [文件路线](../routes/Town02_example_route.yaml)放在 `routes/`，上限 1 MiB，严格模式须匹配地图。

```yaml
route: {from_file: Town02_example_route.yaml, mode: strict, speed_kmh: 20}
```

- [内联路线](../config/profiles/route_example.yaml)用 `route.waypoints`，循环加 `loop: true`。`strict` 模式由 `GlobalRoutePlanner` 规划，`BasicAgent` 跟随。

`parked: true` 与 `route` 互斥。行驶车辆省略路线或设 `mode: disabled` 即由 [Traffic Manager](../recorder/simulation.py) 自动驾驶，统一设置同步、车距、车速和种子。默认端口为 RPC + 3（托管）或 8000（外部串行）。

**V2X。** CAM 依赖车辆动力学。车辆和虚拟路侧单元可在范围内互发广播。[无线参数](../config/profiles/v2x_test.yaml) · [UTF-8 发送](../recorder/v2x_sensor.py)

```text
sensor.other.v2x          CAM, vehicles only
sensor.other.v2x_custom   CustomV2XSensor.send_text, vehicles and infrastructure
```

自定义广播自动携带类型（`VEHICLE` 或 `RSU`）、名称和 CARLA 世界坐标（米）。

```json
{"type":"RSU","name":"infrastructure_rsu","location":{"x":90,"y":180,"z":5}}
```

**鸟瞰图。** 启动[独立服务](examples/server.py)，预留端口 2000–2003。看到 `Ready` 后打开第二个终端，采集完成后按 Ctrl+C 停止服务。

```bash
uv run docs/examples/server.py
```

在第二个终端加载 Town02，将 RGB、深度、归一化深度、语义 PNG 和 `metadata.json` 保存到新目录。默认高度 120 米，视场角 60°，重叠 15%，瓦片边长 2000 像素。

```bash
uv run tools/capture_map_bev.py --map Town02_Opt --output raw_data/bev
```

## 扩展与测试

1. [新增传感器](ARCHITECTURE_CN.md#新增传感器)时更新[属性](../config/sensor_attributes_1_0.json)和[布局](../config/sensor_catalog.py)，实现 `Sensor.save_to_disk_impl`，CSV 可用 `TableSensor`。在 [SENSOR_WRITERS](../recorder/actor_factory.py) 注册并添加[离线解码](../core/verification/)。
2. 新标注格式复用[帧对齐](../label_tools/recordings.py)，参考 [KITTI](../label_tools/kitti_objects_label.py) 或 [YOLO](../label_tools/yolo_label.py)。测试输出并同步双语文档。

遵循 PEP 8，功能分支测试后再提合并请求，排除实录。

```bash
uv run -m unittest tests.test_architecture
uv run -m unittest discover -s tests
git diff --check
```

用 `uv run tools/debug_info.py` 查出生点。给 `data_recorder.py` 加 `--verbose` 对比步进与写盘耗时。按索引核对回调帧号和时间戳，重测[传感器](SENSOR_ACCEPTANCE_CN.md)和[录制](ARCHITECTURE_REGRESSION_CN.md)。

[项目首页](../README_CN.md) · [用户指南](USER_GUIDE_CN.md) · [开发流程](../AGENTS.md)
