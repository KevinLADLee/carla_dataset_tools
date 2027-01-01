# CARLA 数据集工具用户指南

[English version](USER_GUIDE.md)

[安装](#安装) · [录制](#录制场景) · [路线](#路线编辑器) · [全传感器测试](#全传感器测试) · [标注](#导出标注) · [可视化](#可视化) · [文件](#数据格式) · [故障排除](#故障排除)

## 安装

```bash
git clone --branch migration/carla-1.0 https://github.com/KevinLADLee/carla_dataset_tools.git
cd carla_dataset_tools
```

在 Linux x86_64 上[安装](../README_CN.md#首次安装) CARLA 1.0 的 Python 3.12 wheel、依赖及 AdditionalMaps 1.0。每次打开终端，在仓库根目录按实际路径执行以下命令，应输出 `1.0`。

```bash
export CARLA_ROOT="$(realpath ../CARLA_1.0/Carla-1.0-Linux-Shipping)"
source .venv/bin/activate
python -c "from importlib.metadata import version; print(version('carla'))"
```

## 录制场景

多车选 `default`，基础录制选 `simple`，三帧光追鱼眼选 `fisheye_hss`，3D 标注选 `kitti`，语义分割选 `cosmos`。`argoverse` 仅支持环视和双目采集。

前两条命令离线列出并验证配置，第三条用端口 2000–2003 录制到 `raw_data/record_*/`。

```bash
python tools/config_list.py
python tools/config_validate.py --profile simple
python data_recorder.py --profile simple --launch-server
```

自定义录制需要新目录和空闲端口 3470–3473。

```bash
run="raw_data/scene-$(date +%Y%m%d-%H%M%S)"
cfg="$run/scene.yaml"
python tools/config_capture.py "$cfg" --duration 3 --map Town01_Opt --weather ClearNoon &&
python tools/config_validate.py "$cfg" &&
python data_recorder.py --config "$cfg" --port 3470 --launch-server --output-root "$run" &&
python tools/verify_recording.py "$run"/record_* --config "$cfg"
```

应返回 `"passed": true` 并验证 60 个帧组。`--launch-server` 自动启停 CARLA。复用独占服务时改为 `--host HOST`，用 `--port` 指定 RPC 端口。录制会重载场景，`Ctrl+C` 可能留下[部分录制](RECORDING_READER_CN.md#读取中断录制)。

修改[配置](../config/profiles/)副本，验证后传给 `--config`。此例每个仿真步都保存一帧。

```yaml
recording:
  map: Town02_Opt
  weather: ClearNoon
  frame_total: 200
  frame_step: 1
```

- `frame_total` 为总步数，`frame_step` 为保存间隔。`world_settings.fixed_delta_seconds` 为 0.05 时，间隔 1 和 2 分别对应 20 和 10 Hz。天气可选。
- `actors` 中各车名称和出生点应不同。用 YAML 锚点和别名复用 `sensors` 模板。

## 路线编辑器

需要图形桌面、发行包中的 `PythonAPI/carla/agents` 和空闲的[独占服务](../AGENTS.md#local-environment)。`python tools/viz_map.py` 显示当前地图。两个工具的 `--map` 参数都可能切换场景。

```bash
uv pip install matplotlib
python tools/editor_route.py --map Town02_Opt --name my_route
```

1. 左键添加至少两个点。红圈吸附到道路，绿线为规划路线，蓝色虚线直连各点。右击红圈删除，按 Ctrl+Z 撤销。
2. 环线至少需要三个点，终点距起点不超过 5 米。按 Enter 在 `routes/` 保存 YAML 和 PKL，按 Esc 取消。
3. 在相同地图的车辆配置中设置 `route: {from_file: my_route.yaml}`，或按 [route_example](../config/profiles/route_example.yaml) 内联 `waypoints`。`strict` 模式下 BasicAgent 沿路网依次行驶。内联环线加 `loop: true`。省略 `route` 或设置 `mode: disabled` 可使用自动驾驶。

## 全传感器测试

用光追显卡和空闲端口 3760–3763 录制一秒仿真数据并离线复验。[17 类、20 路、400 条观测](SENSOR_ACCEPTANCE_CN.md)应全部通过，两条命令均应返回 0 并报告 `"passed": true`。

```bash
out="raw_data/all-sensors-$(date +%Y%m%d-%H%M%S)"
python tests/smoke_all_sensors.py --output "$out" --port 3760 &&
python tests/smoke_all_sensors.py --verify-only "$out"/record_*
```

## 导出标注

沿用上例 `$out`。其他已验证录制需修改 `-r`（目录）、`-v`（车辆）及传感器名。输出到 `dataset/`。

### KITTI Object

```bash
python label_tools/kitti_objects_label.py -r "$out" -v ego -c rgb -l lidar
```

需要针孔 RGB、带强度的点云及世界标注。单车可用 `-o NAME` 指定子目录。`kitti_object/training/` 包含 `calib`、`image_2`、`label_2` 和 `velodyne`（.bin 点云）。`ImageSets` 两份列表相同，训练前请划分。

### YOLOv5 格式

```bash
python label_tools/yolo_label.py -r "$out" -v ego -c rgb -s semantic
```

RGB 与语义相机须逐像素对齐。未检出目标时，`yolo/` 只有 `yolov5_carla.yaml`。检出目标的帧另存图像和归一化 TXT 框（`class x_center y_center width height`）。[交通灯](YOLO_TRAFFIC_LIGHTS_CN.md)通用类别为 9，绿灯 81，红灯 82。

## 可视化

无需桌面即可导出 `$out` 的 MP4 或统计 DVS 事件。

```bash
python tools/preview_recording.py "$out"
python tools/viz_dvs_camera.py "$out"/record_*/ego/dvs --stats
```

桌面查看器也接受单帧 PLY 或雷达 CSV 文件。

```bash
python tools/viz_lidar.py --type lidar --source "$out"/record_*/ego/lidar
python tools/viz_lidar.py --type lidar --source "$out"/record_*/ego/hss
python tools/viz_lidar.py --type semantic_lidar --source "$out"/record_*/ego/lidar_semantic
python tools/viz_lidar.py --type radar --source "$out"/record_*/ego/radar
```

离线绘制车辆、传感器及安装位置需安装系统 Graphviz。传入配置名或 YAML 路径，默认输出 PNG，支持 `--format svg`、`--format pdf`、`--output NAME` 和 `--view`。

```bash
uv pip install graphviz
python tools/viz_actor_tree.py simple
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
| 导入失败 | 激活 Python 3.12 环境，重装配套 wheel 与[依赖](../requirements.txt)，包括 `numpy>=1.24.4,<2.0`。 |
| 连接被拒 | 检查服务、主机、RPC 端口（默认 2000）和防火墙。 |
| YAML 无效 | 用 `tools/config_validate.py` 检查字段、传感器类型和采样周期。 |
| 出生点冲突 | 用 `python tools/debug_info.py` 检查出生点，调整位置或减少车辆。 |
| 录制慢 | 对照步进、写盘耗时与仿真时间戳。渲染可能慢于仿真。 |
| 数据缺失 | 检查剩余空间、传感器名、日志和已验证帧数。 |

[首页](../README_CN.md) · [开发者指南](DEVELOPER_CN.md) · [CARLA 手册](https://carla-ue5.readthedocs.io/en/latest/) · [反馈问题](https://github.com/KevinLADLee/carla_dataset_tools/issues)
