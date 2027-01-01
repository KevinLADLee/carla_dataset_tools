# CARLA 数据集工具用户指南

[English version](USER_GUIDE.md)

[安装](#安装) · [录制](#录制场景) · [验证](#检查录制结果) · [路线](#路线编辑器) · [全传感器测试](#全传感器测试) · [标注](#导出标注) · [可视化](#可视化) · [文件](#数据格式) · [故障排除](#故障排除)

## 安装

需要 Linux x86_64、支持 Vulkan 的显卡、Python 3.12 和 `uv`。[下载 CARLA 1.0 和 AdditionalMaps 1.0](https://github.com/carla-simulator/carla/releases)，只解压模拟器，保留地图压缩包。

**1. 克隆仓库。** 在下载目录中运行以下命令。

```bash
git clone --branch migration/carla-1.0 https://github.com/KevinLADLee/carla_dataset_tools.git
cd carla_dataset_tools
```

**2. 安装 Python 依赖。** 将 `CARLA_ROOT` 设为包含 `CarlaUnreal.sh` 的目录。如果使用其他安装位置，每次打开新终端时都要重新设置此变量。

```bash
export CARLA_ROOT="$PWD/../CARLA_1.0/Carla-1.0-Linux-Shipping"
uv venv --python 3.12
uv pip install -r requirements.txt "$CARLA_ROOT/PythonAPI/carla/dist/carla-1.0-cp312-cp312-linux_x86_64.whl"
```

**3. 安装地图包。** 每份 CARLA 只需安装一次。请按实际位置调整压缩包路径。

```bash
python3 "$CARLA_ROOT/Tools/carla_pack.py" install ../AdditionalMaps_1.0.tar.gz --server "$CARLA_ROOT"
```

**4. 在仓库根目录[运行示例](../README_CN.md#录制验证与回放)。** 确认端口 3470–3473 空闲。`uv run` 会自动使用 `.venv`。

```bash
uv run demo.py
```

## 录制场景

**使用内置配置。** 单车选 [simple](../config/profiles/simple.yaml)，多车选 `default`，三帧光追鱼眼选 `fisheye_hss`，3D 标注选 `kitti`，语义分割选 [cosmos](../config/profiles/cosmos.yaml)。`argoverse` 仅支持环视和双目采集。

```bash
uv run data_recorder.py --profile simple --launch-server
```

**使用自己的 YAML。** 将[内置配置](../config/profiles/)复制为 `scene.yaml`，也可以[生成一份新配置](CAPTURE_HANDOFF_CN.md#日常使用)。编辑后先离线检查。

```bash
uv run tools/config_validate.py scene.yaml
```

检查通过后开始录制。

```bash
uv run data_recorder.py --config scene.yaml --launch-server
```

`--launch-server` 用端口 2000–2003 自动启停 CARLA。若已有[独立服务](../AGENTS.md#local-environment)，将该参数换成 `--host HOST --port PORT`。录制会重载场景，Ctrl+C 可能留下[部分录制](RECORDING_READER_CN.md#读取中断录制)。

下例每个仿真步都保存一帧。

```yaml
recording:
  map: Town02_Opt
  weather: ClearNoon
  frame_total: 200
  frame_step: 1
```

- `frame_total` 为总步数，`frame_step` 为保存间隔。`world_settings.fixed_delta_seconds` 为 0.05 时，间隔 1 和 2 分别对应 20 和 10 Hz。天气可选。
- `actors` 中各车名称和出生点应不同。用 YAML 锚点和别名复用 `sensors` 模板。

## 检查录制结果

将 `RUN` 换成含有 `dataset_info.json` 的目录。示例会在 `Recording saved to` 后打印这个路径。也可用 `uv run tools/preview_recording.py --list` 列出已完成的录制。

| 任务 | 命令 |
| --- | --- |
| 逐帧验证 | `uv run tools/verify_recording.py RUN` |
| 检查相机、激光雷达和世界数据是否对齐 | `uv run data_label.py RUN --with-world` |
| 按仿真速度回放完整录制 | `uv run tools/preview_recording.py RUN --full` |

对默认示例运行逐帧验证，应显示 `"passed": true`，共验证 60 个帧组。若用自己的 `scene.yaml` 录制，可加上 `--config scene.yaml` 核对原始配置。回放环视录制时，加上 `--export-ipm NEW_DIRECTORY` 可导出鸟瞰图。

## 路线编辑器

需要图形桌面、发行包中的 `PythonAPI/carla/agents` 和空闲的[独占服务](../AGENTS.md#local-environment)。`uv run tools/viz_map.py` 显示当前地图。两个工具的 `--map` 参数都可能切换场景。

```bash
uv pip install matplotlib
uv run tools/editor_route.py --map Town02_Opt --name my_route
```

1. 左键添加至少两个点。红圈吸附到道路，绿线为规划路线，蓝色虚线直连各点。右击红圈删除，按 Ctrl+Z 撤销。
2. 环线至少需要三个点，终点距起点不超过 5 米。按 Enter 在 `routes/` 保存 YAML 和 PKL，按 Esc 取消。
3. 在相同地图的车辆配置中设置 `route: {from_file: my_route.yaml}`，或按 [route_example](../config/profiles/route_example.yaml) 内联 `waypoints`。`strict` 模式下 BasicAgent 沿路网依次行驶。内联环线加 `loop: true`。省略 `route` 或设置 `mode: disabled` 可使用自动驾驶。

## 全传感器测试

需要光追显卡和空闲端口 3760–3763。测试会录制一秒仿真数据。[17 类、20 路、400 条观测](SENSOR_ACCEPTANCE_CN.md)应全部通过，命令返回 0 并报告 `"passed": true`。

```bash
uv run tests/smoke_all_sensors.py --port 3760
```

如需离线复验，将 `RUN` 换成报告中 `recording` 指向的可信目录。结果应与前一步一致。

```bash
uv run tests/smoke_all_sensors.py --verify-only RUN
```

## 导出标注

结果保存在 `dataset/`。用于其他已验证录制时，需修改 `-r`（目录）、`-v`（车辆）及传感器名。

### KITTI Object

将 `RUN` 换成示例的[录制目录](#检查录制结果)。导出工具会自动识别相机和激光雷达。

```bash
uv run label_tools/kitti_objects_label.py -r RUN
```

若使用[全传感器测试](#全传感器测试)的录制结果，请指定车辆和传感器组合。

```bash
uv run label_tools/kitti_objects_label.py -r RUN -v ego -c rgb -l lidar
```

需要针孔 RGB、带强度的点云及世界标注。单车可用 `-o NAME` 指定子目录。`kitti_object/training/` 包含 `calib`、`image_2`、`label_2` 和 `velodyne`（.bin 点云）。`ImageSets` 两份列表相同，训练前请划分。

### YOLOv5 格式

将 `RUN` 换成[全传感器测试](#全传感器测试)的录制目录。首页示例没有配置语义相机。

```bash
uv run label_tools/yolo_label.py -r RUN -v ego -c rgb -s semantic
```

RGB 与语义相机须逐像素对齐。未检出目标时，`yolo/` 只有 `yolov5_carla.yaml`。检出目标的帧另存图像和归一化 TXT 框（`class x_center y_center width height`）。[交通灯](YOLO_TRAFFIC_LIGHTS_CN.md)通用类别为 9，绿灯 81，红灯 82。

## 可视化

无需桌面即可导出 `RUN` 的 MP4 或统计 DVS 事件。

```bash
uv run tools/preview_recording.py RUN
uv run tools/viz_dvs_camera.py RUN/ego/dvs --stats
```

桌面查看器也接受单帧 PLY 或雷达 CSV 文件。

```bash
uv run tools/viz_lidar.py --type lidar --source RUN/ego/lidar
uv run tools/viz_lidar.py --type lidar --source RUN/ego/hss
uv run tools/viz_lidar.py --type semantic_lidar --source RUN/ego/lidar_semantic
uv run tools/viz_lidar.py --type radar --source RUN/ego/radar
```

离线绘制车辆、传感器及安装位置需安装系统 Graphviz。传入配置名或 YAML 路径，默认输出 PNG，支持 `--format svg`、`--format pdf`、`--output NAME` 和 `--view`。

```bash
uv pip install graphviz
uv run tools/viz_actor_tree.py simple
```

## 数据格式

世界标注采用 PKL，只读取可信录制。`capture.yaml` 和 `dataset_info.json` 记录请求及运行信息。按绝对帧号（十位数字文件名）关联 `master_index.csv` 和各主体的 `sensor_index.csv`，再核对时间戳与 `poses.csv`。标定见 `sensor_metadata.json` 和 `camera_info.csv`，车辆状态见 `vehicle_status.csv`。[Python 读取器](RECORDING_READER_CN.md)

| 数据 | 格式 |
| --- | --- |
| RGB、实例 | PNG |
| 光追距离 | [无损 ZST](RT_DISTANCE_STORAGE_CN.md)，float32 射线长度，单位米 |
| 激光雷达、HSS | PLY，XYZ 和强度 |
| 语义点云 | PLY，XYZ、`cos_angle`、`obj_idx`、`obj_tag` |
| 雷达 | CSV，XYZ、深度、速度、方位角和仰角 |

车体和激光雷达三轴依次向前、左、上，相机三轴向右、下、前。CARLA 原生路线的 Y 轴向右。

## 故障排除

| 问题 | 检查项 |
| --- | --- |
| 导入失败 | 确认 `uv run python --version` 输出 Python 3.12，重装配套 wheel 与[依赖](../requirements.txt)，包括 `numpy>=1.24.4,<2.0`。 |
| 连接被拒 | 检查服务、主机、RPC 端口（默认 2000）和防火墙。 |
| YAML 无效 | 用 `tools/config_validate.py` 检查字段、传感器类型和采样周期。 |
| 出生点冲突 | 用 `uv run tools/debug_info.py` 检查出生点，调整位置或减少车辆。 |
| 录制慢 | 对照步进、写盘耗时与仿真时间戳。渲染可能慢于仿真。 |
| 数据缺失 | 检查剩余空间、传感器名、日志和已验证帧数。 |

[首页](../README_CN.md) · [开发者指南](DEVELOPER_CN.md) · [CARLA 手册](https://carla-ue5.readthedocs.io/en/latest/) · [反馈问题](https://github.com/KevinLADLee/carla_dataset_tools/issues)
