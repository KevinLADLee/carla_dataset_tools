# CARLA 1.0 光追镜头联合采集

[English version](RT_LENS.md)

## 实录前的验收标准

1. 配置、正式录制、清单、离线读取与逐帧核验均支持 `sensor.camera.rt_lens`、`sensor.camera.rt_lens_distance`、`sensor.camera.rt_lens_instance`。三者共用镜头标定和光学坐标约定。距离为原始米制射线长度，保存 H×W float32，保留 100000 m 未命中值。实例保留 BGRA8，分别读取语义 R 和实例键 B×256+G。实例键只在本段关联，不作为 Python Actor ID。禁止将距离或实例当作普通颜色处理。
2. 用同一 Town10HD_Opt、ClearNoon、种子 17 的移动自车和交通流做独立 A/B 实录。两段各 60 个连续 tick，20 Hz，3 秒仿真时间。A 为六路 640×480 Kannala–Brandt 光追 RGB 与 HSS，B 同位姿增加六路距离和六路实例。RGB 64 spp、降噪、AutomotiveHDR，几何两路 1 spp、无降噪，Epic 离屏阻塞回读。逐段记录冷启动总耗时、逐帧 tick 和写盘耗时分布、吞吐、显存、实际磁盘占用与每仿真小时估算。成本仅作测量，不设速度门槛。
3. 正式录制退出 0，清单 complete。分别逐帧解码 420 和 1,140 条观测。世界、车辆、各路索引、位姿和文件帧号一致，时间差不超过 1 微秒，无缺失、重复、乱序。六个机位逐帧核对三路内参、畸变、尺寸和外参，位置差不超过 1 毫米，旋转矩阵元素差不超过 0.0001。
4. B 段在每帧每个机位检查全部像素。检查未命中距离和天空标记 (11, 65535) 一致性，报告不一致数，要求一致率至少 99.9%。每机位每帧以实例类别边界到同帧 RGB 边缘的距离评估配准，中位数不超过 3 像素。另按真实结构检查几何，投影同帧 HSS 有效点到前视镜头，在非遮挡、远离距离突变的实体内部比较射线距离，逐帧至少 100 个样本，中位绝对误差不超过 0.15 米。对六个机位再用相邻视角距离图进行独立重投影，统计有效样本与误差。明确记录筛选规则和天空、边界、透明物体的局限。
5. 更新全传感器一秒自动化测试，已注册 17 类、20 路、400 条观测均通过，支持离线复验。补充错误距离格式、错误实例编码或标定错配等反例，运行全量单元测试。失败保留证据，区分服务端行为、实现错误和未达标项。

## 配置和数据读取

[六机位示例](../config/examples/town10hd_rt_lens.yaml) 用一个 YAML 锚点定义镜头模型、内参、畸变和视场。每个安装点的 RGB、距离、实例共用同一变换，按需选择挂载的通道。单独挂载某种传感器也可正常录制和核验，无需组成三路。镜头属性以[发行包属性表](../config/sensor_attributes_1_0.json)和实机蓝图为准。

| 通道 | 保存格式 | 读取约定 |
| --- | --- | --- |
| `sensor.camera.rt_lens` | 无损 BGRA8 PNG | `rgb` 为 H×W×3、RGB 顺序的 uint8。高质量 RGB 默认 64 spp、降噪和 AutomotiveHDR。 |
| `sensor.camera.rt_lens_distance` | [单帧无损 ZST](RT_DISTANCE_STORAGE_CN.md)，读取为 float32，兼容旧 NPY | `distance_m` 为沿镜头射线的欧氏距离，单位米。用 `valid` 过滤未命中。三维点等于光心加单位射线乘距离。禁止按针孔前向深度 Z 解算。 |
| `sensor.camera.rt_lens_instance` | 无损 BGRA8 PNG | `semantic` 为 uint8，`instance` 为 uint16，`sky` 从语义和实例两通道独立判断。不能直接拿实例键匹配车辆世界 ID。 |

[官方距离定义](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#ray-traced-lens-distance-camera)和[实例定义](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#ray-traced-lens-instance-camera)均按主射线测量。项目要求几何通道 1 spp 且不降噪。配置中不要把 RGB 的后处理选项传给几何相机。像素坐标系原点在左上方，光学坐标轴向右、向下、向前。显式标定中 `fx,cx` 按宽度换算，`fy,cy` 按高度换算，`fy` 为自动值时沿用像素 `fx`。自动视场模式保留标定来源。

```python
from core.recording_reader import RecordingReader
from core.rt_lens import RTLens

run = RecordingReader(recording_directory)
ego = "ego_vehicle"
lens = RTLens(run, ego, "fisheye_front", "distance_front", "instance_front")
print(lens.camera_info)
for frame in run.frames(ego, lens.names, world=False):
    image = lens.read(frame.observations)
    print(image.frame, image.timestamp, image.rgb.shape, image.distance_m[image.valid].size)
```

[联合读取器](../core/rt_lens.py) 在绑定时检查镜头和安装位姿，读取时检查文件、帧号、时间和三路实测外参。按 `RecordingReader.frame_groups()` 遍历多个机位时可以复用同一组索引和世界对象。相机配对显式指定，不要求使用示例中的名称。预览时可以给 `tools/preview_recording.py` 传 `--primary distance_front --secondary instance_front`。对数色标和伪彩只用于显示。

## 复跑与证据

按 [AGENTS.md](../AGENTS.md) 配置发行包。使用新的输出目录和空闲的连续四端口，一次只启动一个渲染服务。仅需采集 19 路原始数据时，直接运行 `.venv/bin/python data_recorder.py --config config/examples/town10hd_rt_lens.yaml --launch-server`。以下命令用于 A/B 实验、物理参考和全传感器回归。

```sh
set -e
py=.venv/bin/python
out="raw_data/rt-lens-$(date +%Y%m%d-%H%M%S)"
"$py" tests/smoke_rt_lens.py "$out" --port 3710
"$py" tests/smoke_rt_reference.py "$out/reference" --port 3720
"$py" tests/smoke_all_sensors.py --port 3710 --output "$out/all"
```

[Town10HD 脚本](../tests/smoke_rt_lens.py) 从同一份请求生成两组输入，A 只移除新加的几何流。可以分别执行 `--stage capture` 和 `--stage audit`。后者从可信本地归档回读，对照请求哈希、传感器清单和帧号，生成每段 `verified.json`、逐帧 `triplets/pixels.json` 和总表 `report.json`。用相同代码和配置重新检查该批次。[物理参考脚本](../tests/smoke_rt_reference.py) 独立构建静态标靶，复用正式写入器并保存 `result.json`。全传感器脚本另有[逐项说明](SENSOR_ACCEPTANCE_CN.md#全传感器一秒回归)。

### 像素核对方法

- [逐帧几何检查](../tests/validate_rt_lens.py) 在全部像素上比较距离未命中标记与实例天空标记。用同帧实例图的语义类别变化位置到 RGB Canny 边缘的最近像素距离检查结构对齐。该指标包含纹理、阴影、抗锯齿和遮挡边界的影响，不能当作相机标定误差。
- 对每个机位按 4 像素网格逆解 Kannala–Brandt 射线。距离乘单位射线得到的点经光学位姿变换到下一相邻机位，在共同视场且实例键一致的表面计算距离残差。正投影与反投影都采用像素中心。相邻视角按前、左前、左后、后、右后、右前循环。
- 用实测位姿将 HSS 点变换到前视镜头坐标，按镜头光心重新计算射线距离。仅取完整 3×3 邻域，要求类别和实例键不变、没有未命中、距离极差不超过 0.20 米与中心距离 6% 的较大值。主统计按最近像素计算，保留视点差异和遮挡产生的离群点，不按残差大小删点。另对其中道路标签像素做双线性插值，评估连续表面上的亚像素量化影响。
- 同一像素可能接收多个 HSS 投影点。另取每像素最近的投影回波作可见性近似。视点不同，仍可能存在仅激光可见的表面。原始样本、最近回波与道路子集分别报告。

## Town10HD 结果

2026-12-22 在 GeForce RTX 4090 上用 CARLA 客户端与服务端 1.0 实录。两段和一秒全传感器回归均来自干净的本地提交 `2cc5756`。保留了[实录前标准](#evidence-1)和[输入校验和](#evidence-2)。额外的道路与最近回波统计只用于定位误差。下列实录与 JSON 存放在本机 `raw_data/`，不进入版本库。

- A 段 8615–8674，7 路 420 条。B 段 9258–9317，19 路 1,140 条。两段均完整解码，未发现缺帧、重复、乱序或时间偏移。按相对采样序号比较两次运行，自车位置最大差值为 0 m。两段各自独立启动，绝对帧号不同。
- B 段 360 组三路图像，实测三路外参最大差值为 0。共 110,592,000 个像素，1,457,611 个天空像素，距离与实例未命中标记不一致数为 0。10,621,868 个类别边界像素中，91.68% 在 RGB 边缘 3 px 内，最差单机位单帧中位数 1 px。
- 相邻机位累计 1,873,935 个同实例重投影样本。各机位逐帧中位绝对误差最大 5.63 mm，最差 P95 为 9.17 cm。该结果验证重叠区内几何的一致性。未验证所有镜头模型及所有物体逐像素等价。

[两段报告](#evidence-3) · [逐帧逐机位指标](#evidence-4) · [第 9288 帧六机位对照](#evidence-5) · [距离和实例预览](#evidence-6)

### HSS 与相机视点差异

| 前视投影取样 | 样本总数 | 最少每帧 | 最差帧中位绝对误差 | 最差帧 P95 | 15 cm 内占比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全部通过内部区域筛选的投影点 | 1,727,901 | 27,228 | 6.76 cm | 15.87 m | 65.57% |
| 仅最近投影回波 | 1,208,838 | 19,265 | 4.30 cm | 10.44 m | 70.35% |
| 道路，最近像素 | 237,762 | 2,698 | 6.30 cm | 13.75 cm | 98.16% |
| 同一批道路点，双线性插值 | 237,762 | 2,698 | 1.02 mm | 2.55 mm | 99.98% |

全部内部样本合并的中位数为 **4.56 cm，P95 为 10.08 m**。60 帧都满足原定样本数和中位数门槛。3×3 区域筛选只能排除可见的局部突变，不能保证两传感器同时看见同一物体。两个光心相距约 2.49 m。[按目标标签与世界包围框复核](#evidence-7)发现，汽车和卡车区域内 HSS 比相机远 1 m 以上的 92,082 个样本中，92,015 条相机射线先穿过了世界对象的包围框。包围框仅提示可能的遮挡。HSS 比相机近 1 m 以上的 194,287 个样本中，181,680 个投在建筑标签上。材质、玻璃、植被和碰撞面与渲染面的差异还需要更细的独立对照。

用于稠密监督时，建议以同机位 RT 距离和实例为主，保留原始 HSS。将 HSS 投影到图像时应独立处理遮挡和表面可见性。不能把全部 HSS 残差归因于标定或时钟。

### 受控物理参考

[固定支架结果](#evidence-8)覆盖第 50–53 帧。对距相机前方 5 m 的平面先用 `world.cast_ray` 核对中心及左右离轴位置，再按射线方向预测每个 9×9 区域内各像素的距离。中心附近、15.30°、24.37° 的参考距离分别约为 5.000、5.184、5.489 m。各区域各帧中位绝对误差最大 0.0012 mm。此数值反映仿真几何和浮点计算的一致性。两辆同款车的 9×9 车尾区域逐帧 100% 为各自的实例，键保持 1627 和 1710，对应的世界车辆 ID 为 50 和 51。每帧 20×20 天空区域 400 个像素均符合两种未命中编码。

### 渲染与存储预算

以下是 2026-12-22 使用未压缩 NPY 的历史测量。当前默认采用[无损 ZST 存储](RT_DISTANCE_STORAGE_CN.md)，同配置重新实录的 19 路数据占盘约 498 MB。

| 20 Hz，640×480，每段 60 帧 | A · 六路 RGB 与 HSS | B · 另加六路距离和六路实例 |
| --- | ---: | ---: |
| 启动至退出墙钟时间 | 114.85 s | 120.19 s |
| tick 中位数 / P95 | 22 / 24 ms | 22 / 24 ms |
| 等待回调与保存中位数 / P95 | 1,060.14 / 1,116.11 ms | 1,122.46 / 1,184.52 ms |
| tick 与保存合计中位数 / P95 | 1,082.90 / 1,137.56 ms | 1,144.39 / 1,209.04 ms |
| 按 tick 与保存合计平均耗时计算的吞吐 | 0.905 帧/秒 | 0.854 帧/秒 |
| 采集期间整卡显存中位数 / 峰值 | 14,164 / 14,338 MiB | 16,126 / 16,154 MiB |
| 包含启动的整卡显存峰值 | 18,464 MiB | 20,371 MiB |
| 录制目录实际磁盘占用 | 298.67 MB | 746.59 MB |
| 按 20 Hz 线性外推每仿真小时 | 358.4 GB | 895.9 GB |

单帧合计中位耗时增加 5.68%，吞吐下降 5.64%。计时包含阻塞回读、编码和写盘，无法从中单独分离纯 GPU 渲染时间。显存每 0.5 s 采样，采集期间取已存 1–59 帧时的样本，包含同卡其他进程。[A 计时](#evidence-9) · [B 计时](#evidence-10)

B 段六路距离文件及其元数据约 442.48 MB，六路实例约 22.70 MB。两段 RGB PNG 压缩后分别约 214.78 和 195.17 MB，因此新增目录大小与两种新模态的字节数之和有差别。六路未压缩 float32 距离图本身每仿真小时约 530.84 GB。大批量作业可按需挂载几何通道。预算基于一次 3 秒短测，PNG 压缩率、场景、文件系统和同卡负载会改变实际成本。

### 自动化回归

为使四角射线都落在有效视场内，本轮[短测配置](../tests/fixtures/all_sensors.yaml)与 Town10HD 示例共用相同的镜头参数，像素焦距为 256、主点为 (320, 240)，FOV 为 170°。其余内置 profile 保持原标定。`--verify-only` 对照当前短测配置的哈希。旧版 15 类录制仍可用 `tools/verify_recording.py` 及其归档配置核验。

[Town02_Opt 一秒实录](#evidence-11)第 10079–10098 帧，17/17 类、20 路、400 条观测均通过。20 组三路光追图像共 6,144,000 个像素，无天空标记冲突，时间与位姿最大差值均为零。[离线复验](#evidence-12)与实录报告扣除启动返回码和报告位置后的内容完全一致。另有 11 种发行包蓝图尚未接入。

分别向副本注入 float64 距离、NaN、错一帧时间戳、天空掩码冲突、3 mm 外参偏移、主点错误和实例通道元数据错误。[七个反例](#evidence-13)全部被拒绝，源目录 492 个文件的校验和保持不变。[全量单元测试](#evidence-14)通过 432 项。

[原有多配置实录入口](../tests/smoke_sensor_profiles.py)也已复跑。四张地图共 13 份配置通过检查，四组短录制共解码 17 类、106 条观测。旧鱼眼和针孔对拍的重投影误差中位数为 1.45 px。[实录日志](#evidence-15) · [此前 15 类、360 条观测离线复验](#evidence-16)

## 本地验证资料

以下路径相对于采集机上的仓库根目录。实录数据和生成的报告未纳入 Git。

- <a name="evidence-1"></a>实录前标准 — `raw_data/audits/rt_lens_20261222/criteria.md`
- <a name="evidence-2"></a>输入校验和 — `raw_data/audits/rt_lens_20261222/final.sha256`
- <a name="evidence-3"></a>两段报告 — `raw_data/audits/rt_lens_20261222/comparison/report.json`
- <a name="evidence-4"></a>逐帧逐机位指标 — `raw_data/audits/rt_lens_20261222/comparison/triplets/pixels.json`
- <a name="evidence-5"></a>第 9288 帧六机位对照 — `raw_data/audits/rt_lens_20261222/triplets.png`
- <a name="evidence-6"></a>距离和实例预览 — `raw_data/audits/rt_lens_20261222/preview.mp4`
- <a name="evidence-7"></a>按目标标签与世界包围框复核 — `raw_data/audits/rt_lens_20261222/diagnose/town10hd.json`
- <a name="evidence-8"></a>固定支架结果 — `raw_data/audits/rt_lens_20261222/reference/result.json`
- <a name="evidence-9"></a>A 计时 — `raw_data/audits/rt_lens_20261222/comparison/baseline/metrics.json`
- <a name="evidence-10"></a>B 计时 — `raw_data/audits/rt_lens_20261222/comparison/triplets/metrics.json`
- <a name="evidence-11"></a>Town02_Opt 一秒实录 — `raw_data/audits/rt_lens_20261222/all/report.json`
- <a name="evidence-12"></a>离线复验 — `raw_data/audits/rt_lens_20261222/all/replay.json`
- <a name="evidence-13"></a>七个反例 — `raw_data/audits/rt_lens_20261222/controls.json`
- <a name="evidence-14"></a>全量单元测试 — `raw_data/audits/rt_lens_20261222/final_unit.log`
- <a name="evidence-15"></a>实录日志 — `raw_data/audits/rt_lens_20261222/profiles.log`
- <a name="evidence-16"></a>此前 15 类、360 条观测离线复验 — `raw_data/audits/rt_lens_20261222/replay15.json`
