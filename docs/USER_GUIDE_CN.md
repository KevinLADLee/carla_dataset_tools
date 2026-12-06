# CARLA 数据集工具 - 用户指南

本指南涵盖 CARLA 数据集工具的安装、使用和常见工作流程。

## 目录

- [前置要求](#前置要求)
- [安装](#安装)
- [快速开始](#快速开始)
- [路线编辑器](#路线编辑器)
- [配置文件](#配置文件)
- [录制数据](#录制数据)
- [生成标签](#生成标签)
- [可视化](#可视化)
- [数据格式](#数据格式)
- [故障排除](#故障排除)

---

## 前置要求

在开始之前,请确保您具备以下条件:

- **CARLA 模拟器** 1.0
- **Python** 3.12
- **CARLA Python API** (包含在 CARLA 发行版中)
- **操作系统**: Linux (推荐) / Windows

> 下载 CARLA: [https://github.com/carla-simulator/carla/releases](https://github.com/carla-simulator/carla/releases)

---

## 安装

### 步骤 1: 克隆代码库

```bash
git clone https://github.com/KevinLADLee/carla_dataset_tools.git
cd carla_dataset_tools
```

### 步骤 2: 安装依赖

```bash
export CARLA_ROOT="$(realpath ../CARLA_1.0/Carla-1.0-Linux-Shipping)"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt \
  "$CARLA_ROOT/PythonAPI/carla/dist/carla-1.0-cp312-cp312-linux_x86_64.whl"
source .venv/bin/activate
```

内置地图需要安装 AdditionalMaps 1.0。安装命令见[快速开始](../README_CN.md)。

**所需包:**
- opencv-python > 4.0
- carla == 1.0
- numpy < 2.0, >= 1.24.4
- transforms3d ~= 0.4.2
- open3d
- plyfile
- shapely
- networkx
- pyyaml >= 6.0

### 步骤 3: 配置环境变量

将以下内容添加到您的 `~/.bashrc` 或 `~/.zshrc`:

```bash
# 设置 CARLA 根目录
export CARLA_ROOT=/path/to/your/carla
```

将 `/path/to/your/carla` 替换为您实际的 CARLA 安装路径。

然后重新加载 shell 配置:

```bash
source ~/.bashrc  # 或 source ~/.zshrc
```

### 步骤 4: 验证安装

```bash
python -c "from importlib.metadata import version; print(version('carla'))"
```

如果看到打印的 CARLA 版本,说明安装成功!

---

## 快速开始

### 1. 启动 CARLA 模拟器

首先,启动 CARLA 服务器:

```bash
cd $CARLA_ROOT
./CarlaUnreal.sh
```

离屏渲染模式

```bash
./CarlaUnreal.sh -RenderOffScreen
```

### 2. 录制数据

使用配置文件运行数据记录器:

```bash
# 使用默认配置文件
python3 data_recorder.py

# 使用 KITTI 风格配置
python3 data_recorder.py --profile kitti

# 使用 Argoverse 风格配置
python3 data_recorder.py --profile argoverse

# 使用简单配置进行测试
python3 data_recorder.py --profile simple

# 使用自定义 YAML 配置文件
python3 data_recorder.py --config my_custom_config.yaml
```

**控制选项:**
- 记录器将自动收集数据,直到达到配置的帧数
- 按 `Ctrl+C` 手动停止录制

**输出位置:**
数据将保存到: `raw_data/record_YYYY_MMDD_HHMM/`

### 3. 生成标签

录制后,以您想要的格式生成标签:

#### KITTI 对象格式

```bash
python3 label_tools/kitti_objects_label.py -r record_2022_0119_1303
```

**选项:**
```bash
# 指定车辆
python3 label_tools/kitti_objects_label.py -r record_2022_0119_1303 -v vehicle.tesla.model3_1

# 指定传感器
python3 label_tools/kitti_objects_label.py -r record_2022_0119_1303 -l velodyne -c image_2

# 自定义输出目录
python3 label_tools/kitti_objects_label.py -r record_2022_0119_1303 -o my_dataset
```

#### YOLOv5 格式

```bash
python3 label_tools/yolo_label.py -r record_2022_0119_1303
```

#### Argoverse 格式 (实验性)

```bash
python3 label_tools/argoverse_label.py -r record_2022_0119_1303
```

---

## 路线编辑器

路线编辑器是一个用于创建自定义车辆路线的交互式工具。它允许您在地图上可视化定义路径点,系统会自动计算遵循道路拓扑的路径,以实现真实的车辆导航。

### 为什么使用路线编辑器?

- **精确控制**: 定义车辆在数据采集期间遵循的确切路径
- **循环路线**: 创建用于连续数据记录的循环路径
- **视觉反馈**: 查看车辆将采取的实际道路路径(而不仅仅是直线)
- **拓扑感知**: 路线遵循真实的道路网络、车道和交叉口

### 快速开始

**1. 启动路线编辑器**

确保 CARLA 服务器正在运行,然后:

```bash
python3 tools/editor_route.py --map Town02_Opt --name my_route
```

**2. 创建您的路线**

- **左键点击**: 添加路径点(可以多次点击同一位置)
- **右键点击圆圈**: 删除路径点
- **Ctrl+Z**: 撤销上一个路径点
- **Enter**: 保存并退出
- **Escape**: 取消

**3. 视觉元素**

- **红色圆圈**: 您选择的路径点
- **石灰绿路径**: 车辆将遵循的实际道路路径(拓扑感知)
- **蓝色虚线**: 路径点之间的直接连接(参考线)
- **状态计数器**: 右下角显示路径点数量和循环状态

### 创建循环路线

要创建循环路线,只需使最后一个路径点靠近第一个路径点(5米内)。系统将自动:
- 检测循环
- 在窗口标题中显示 `[检测到循环]`
- 绘制从最后一个路径点到第一个路径点的返回路径

### 在配置中使用路线

创建路线后,在 YAML 配置中使用它:

**方法 1: 从文件加载**
```yaml
actors:
  - type: vehicle.tesla.model3
    name: vehicle_1st
    spawn_point: 73
    route:
      from_file: my_route.yaml
    sensors: [...]
```

**方法 2: 内联路径点**
```yaml
actors:
  - type: vehicle.tesla.model3
    name: vehicle_1st
    spawn_point: 73
    route:
      mode: strict
      loop: true  # 可选: 用于循环路线
      waypoints:
        - {x: 107.5, y: -133.2, z: 0.3}
        - {x: 150.0, y: -130.5, z: 0.3}
        - {x: 200.3, y: -128.8, z: 0.3}
    sensors: [...]
```

### 路线跟随模式

- **`strict`**: 车辆严格按照路径点序列使用道路拓扑跟随
- **`disabled`**: 忽略路线,使用默认的 CARLA 自动驾驶
- **未指定路线**: 默认自动驾驶行为(向后兼容)

### 工作原理

1. **用户输入**: 您指定 3-8 个关键路径点
2. **路径规划**: GlobalRoutePlanner 计算每对路径点之间的完整道路路径
3. **扩展**: 您的 8 个路径点 → 450+ 个遵循车道/交叉口的道路路径点
4. **导航**: BasicAgent 引导车辆沿着完整路径行驶

**示例控制台输出:**
```
Vehicle 'vehicle_1st' configured with route: 8 waypoints
expanded to 453 road waypoints following topology (LOOP)
```

### 提示

- **循环路线**: 在结尾处点击靠近起点的位置(5米半径内)
- **路径点放置**: 路径点代表"必须经过"的位置,而不是每个转弯
- **道路吸附**: 路径点自动吸附到最近的有效道路位置
- **拓扑预览**: 绿色路径准确显示车辆将行驶的路径
- **测试**: 使用 `--profile route_example` 查看完整的工作示例

### 示例工作流程

```bash
# 1. 启动 CARLA
cd $CARLA_ROOT && ./CarlaUnreal.sh

# 2. 创建路线(在另一个终端中)
python3 tools/editor_route.py --map Town02_Opt --name downtown_loop

# 3. 在地图上点击路径点
# 4. 按 Enter 保存

# 5. 在录制中使用路线
python3 data_recorder.py --profile route_example
```

保存的路线存储在 `routes/` 目录中,同时包含 YAML(人类可读)和 PKL(内部)格式。

---

## 配置文件

工具包含多个预配置文件,位于 `config/profiles/` 目录:

### 可用配置

- **`default`** - 多车辆和传感器的通用配置
- **`kitti`** - KITTI 风格数据集配置 (Velodyne HDL-64E, 标准相机)
- **`argoverse`** - Argoverse 风格环形相机和立体设置
- **`simple`** - 快速测试的最小配置
- **`fisheye_hss`** — 同步录制鱼眼 RGB 和混合固态 LiDAR 的三帧示例。

### 使用配置文件

```bash
# 列出可用配置文件
python3 tools/config_list.py

# 验证配置文件
python3 tools/config_validate.py --profile kitti

# 使用配置文件进行录制
python3 data_recorder.py --profile kitti
```

### 创建自定义配置

1. **复制现有配置文件:**
   ```bash
   cp config/profiles/default.yaml config/profiles/my_config.yaml
   ```

2. **编辑配置:**
   - 修改传感器参数、车辆类型、生成点
   - YAML 支持注释
   - 使用 YAML 锚点 (`&` 和 `*`) 重用配置

3. **验证您的配置:**
   ```bash
   python3 tools/config_validate.py config/profiles/my_config.yaml
   ```

4. **使用您的配置:**
   ```bash
   python3 data_recorder.py --config config/profiles/my_config.yaml
   ```

---

## 录制数据

### 基本录制工作流

1. **启动 CARLA 服务器** - 启动模拟器
2. **选择配置** - 选择或创建配置文件
3. **运行记录器** - 使用选择的配置执行 `data_recorder.py`
4. **监控进度** - 查看控制台输出了解帧进度
5. **停止录制** - 等待完成或按 `Ctrl+C`

### 录制参数

在 YAML 配置文件中配置这些参数:

```yaml
recording:
  frame_total: 12000        # 要录制的总帧数
  frame_step: 1             # 默认每个仿真步保存一次
  map: Town02_Opt               # CARLA 地图名称
  weather: ClearNoon        # 天气预设 (可选)
```

### 多车辆录制

在 `actors` 部分配置多个车辆:

```yaml
actors:
  - type: vehicle.tesla.model3
    name: ego_vehicle
    spawn_point: 73
    sensors: [...]

  - type: vehicle.audi.a2
    name: following_vehicle
    spawn_point: 76
    sensors: [...]
```

---

## 生成标签

### KITTI 格式

KITTI 标签工具将原始数据转换为 KITTI 对象检测格式:

```bash
python3 label_tools/kitti_objects_label.py -r <record_name> [options]
```

**常用选项:**
- `-r, --record` - 录制文件夹名称 (必需)
- `-v, --vehicle` - 要处理的特定车辆
- `-l, --lidar` - 激光雷达传感器名称 (默认: velodyne)
- `-c, --camera` - 相机传感器名称 (默认: image_2)
- `-o, --output` - 输出目录名称

**输出结构:**
```
dataset/record_YYYY_MMDD_HHMM/vehicle_name/kitti_object/
├── ImageSets/
│   ├── train.txt
│   └── val.txt
└── training/
    ├── calib/         # 标定文件
    ├── image_2/       # RGB 图像
    ├── label_2/       # 3D 边界框标签
    └── velodyne/      # 点云 (.bin)
```

### YOLOv5 格式

为 YOLOv5 生成 2D 边界框标签:

```bash
python3 label_tools/yolo_label.py -r <record_name>
```

同一帧里的每个灯头单独判定。训练类别为通用交通灯 9、绿灯 81 和红灯 82。两盏灯同时交换状态的复现命令及逐框核对方法见[多灯验收](YOLO_TRAFFIC_LIGHTS.md)。

输出包括:
- YOLO 格式的图像
- 标签文本文件 (类别 x中心 y中心 宽度 高度)
- 数据集配置文件

---

## 可视化

### 可视化Actor树（录制前）

在录制之前，您可以可视化配置文件来验证actor层次结构是否正确：

```bash
# 可视化默认配置
python3 tools/viz_actor_tree.py default

# 可视化自定义配置
python3 tools/viz_actor_tree.py my_config.yaml

# 生成SVG格式
python3 tools/viz_actor_tree.py simple --format svg --output my_tree

# 生成PDF格式
python3 tools/viz_actor_tree.py argoverse --format pdf

# 生成后自动打开
python3 tools/viz_actor_tree.py default --view

# 列出可用的配置文件
python3 tools/viz_actor_tree.py --list
```

**功能特性:**
- **无需CARLA**: 直接从配置文件可视化，无需启动CARLA
- **完整信息**: 显示车辆、传感器、生成点、传感器参数、路径
- **颜色编码**: 不同类型的节点使用不同颜色（车辆、传感器、基础设施）
- **多种格式**: PNG（默认）、SVG、PDF
- **统计摘要**: 显示总actor数、传感器数、背景车辆数

**输出内容:**
该工具生成图形化树形结构，显示：
- 配置摘要（地图、帧数、时间步长）
- World节点及所有actors
- 每个车辆/基础设施及其传感器
- 传感器参数（分辨率、FOV、范围等）
- 生成点和坐标
- 路径信息（waypoint数量、模式）

**依赖项:**
```bash
# 安装所需包
pip install graphviz

# 安装系统graphviz（如果需要）
# Ubuntu/Debian:
sudo apt-get install graphviz

# macOS:
brew install graphviz
```

### 可视化点云

```bash
# 可视化单个文件
python3 tools/viz_lidar.py --type lidar --source raw_data/record_2022_0119_1303/vehicle.tesla.model3_1/000001_lidar.npy

# 可视化所有帧 (glob 模式)
python3 tools/viz_lidar.py --type lidar --source raw_data/record_2022_0119_1303/vehicle.tesla.model3_1/
```

**支持的类型:**
- `lidar` - 标准激光雷达点云
- `semantic_lidar` - 带类别标签的语义激光雷达
- `radar` - 雷达检测点

**可视化控制:**
- 鼠标: 旋转和缩放
- 方向键: 在帧之间导航 (glob 模式)
- `Q`: 退出可视化

---

## 数据格式

### 原始数据结构

```
raw_data/
└── record_YYYY_MMDD_HHMM/
    ├── carla_raw_record.log           # CARLA 记录器日志
    ├── dataset_info.json              # 数据集元数据
    ├── master_index.csv               # 全局帧索引
    ├── vehicle.tesla.model3_1/
    │   ├── 000001_image_2.png         # RGB 图像
    │   ├── 000001_image_2_semantic.png
    │   ├── 000001_velodyne.npy        # 激光雷达 (Nx4: x,y,z,强度)
    │   ├── 000001_velodyne_semantic.npy
    │   ├── 000001_radar_front.npy
    │   ├── sensor_index.csv           # 单车传感器索引
    │   ├── image_2/
    │   │   └── poses.csv              # 相机位姿
    │   ├── velodyne/
    │   │   └── poses.csv              # 激光雷达位姿
    │   ├── sensor_data.csv            # [Legacy] 传感器位姿
    │   └── vehicle_data.csv           # 车辆状态
    └── others.world_0/
        ├── 000001_objects.pkl         # 对象标签
        └── objects_index.csv          # 世界对象索引
```

**索引文件** (自动生成):
- `dataset_info.json` - 数据集元数据 (地图、天气、传感器、帧率)
- `master_index.csv` - 全局帧级索引，带数据可用性标志
- `sensor_index.csv` - 单车传感器数据索引，带文件路径
- `objects_index.csv` - 世界对象索引，带对象计数
- `{sensor_name}/poses.csv` - 单传感器位姿数据 (位置、旋转)

### 标注数据集结构 (KITTI 格式)

```
dataset/
└── record_YYYY_MMDD_HHMM/
    └── vehicle.tesla.model3_1/
        └── kitti_object/
            ├── ImageSets/
            │   ├── train.txt
            │   └── val.txt
            └── training/
                ├── calib/         # 标定文件
                ├── image_2/       # RGB 图像
                ├── label_2/       # 3D 边界框标签
                └── velodyne/      # 点云 (.bin)
```

### 坐标系统

**重要**: 所有原始数据使用**右手坐标系**:
- **X**: 前方
- **Y**: 右侧
- **Z**: 上方

**KITTI 格式**: 使用相机坐标系 (X: 右, Y: 下, Z: 前)

**转换**: 在标注过程中自动进行转换。

### 文件格式

- **图像**: PNG 格式 (RGB, 语义分割)
- **激光雷达**: NumPy `.npy` 文件 (Nx4: x, y, z, 强度)
- **语义激光雷达**: NumPy `.npy` 文件 (Nx6: x, y, z, cos角度, 对象索引, 标签)
- **雷达**: NumPy `.npy` 文件 (Nx4: x, y, z, 速度)
- **标签**: Pickle `.pkl` 文件 (原始) 或文本文件 (KITTI/YOLO)

---

## 故障排除

### 问题: `ModuleNotFoundError: No module named 'carla'`

**解决方案:**
1. 验证 CARLA_ROOT 已设置: `echo $CARLA_ROOT`
2. 检查 CARLA Python API 可访问
3. 确保 .egg 文件与您的 Python 版本匹配

### 问题: 连接 CARLA 服务器被拒绝

**解决方案:**
1. 确保 CARLA 服务器正在运行: `./CarlaUnreal.sh`
2. 检查端口 (默认: 2000): `python3 data_recorder.py -p 2000`
3. 验证防火墙设置允许连接
4. 尝试连接到不同的主机: `python3 data_recorder.py --host localhost`

### 录制耗时超过仿真时长

离线采集按固定仿真步长推进。例如步长为 0.05 秒时，即使某帧的光追和写盘需要 200 毫秒，相邻采样时间仍相差 0.05 秒。检查运行日志的 tick 和写入耗时可定位瓶颈。按主索引、原生测量时间和完整帧组数判断采集是否成功。默认配置逐 tick 保存；需要更稀疏的时间采样时可显式配置 `frame_step`。[离线验收与实测](SENSOR_ACCEPTANCE.md)

### 问题: Numpy 版本冲突

**解决方案:**
```bash
pip3 install "numpy>=1.24.4,<2.0"
```

### 问题: 配置验证错误

**解决方案:**
1. 检查 YAML 语法是否有效
2. 确保所有必需字段都存在
3. 验证传感器类型与 CARLA 1.0 API 匹配
4. 使用验证工具: `python3 tools/config_validate.py --profile <name>`

### 问题: 生成点碰撞

**解决方案:**
1. 在配置中更改生成点
2. 减少车辆数量
3. 使用有更多生成点的不同地图
4. 使用 `tools/debug_info.py` 发现有效位置

### 问题: 输出中缺少传感器数据

**解决方案:**
1. 检查 YAML 中传感器配置正确
2. 验证配置中的传感器名称匹配
3. 确保有足够的磁盘空间存储数据
4. 检查控制台输出是否有传感器错误

---

## 获取帮助

如果遇到此处未涵盖的问题:

- **GitHub Issues**: [https://github.com/KevinLADLee/carla_dataset_tools/issues](https://github.com/KevinLADLee/carla_dataset_tools/issues)
- **CARLA 文档**: [https://carla.readthedocs.io/](https://carla.readthedocs.io/)
- **开发者指南**: 查看 [DEVELOPER_CN.md](DEVELOPER_CN.md) 了解高级主题

---

[← 返回 README](../README_CN.md) | [开发者指南 →](DEVELOPER_CN.md)
