# CARLA 1.0 相机原始数据验收

[English version](SENSOR_CAMERAS.md)

目标是从一个已关闭的采集目录还原 Python API 的每次观测。下表的编码定义取自 CARLA 1.0 发布源码。场景中的像素、距离、占比和样本数均为本项目的验收阈值。[CARLA 1.0 传感器参考](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md)

## 每帧可执行检查

车目录的 `sensor_index.csv` 提供世界帧号、仿真时间（秒）和各传感器的相对路径。以下用 `F` 表示补零到十位的世界帧号。PNG 用 OpenCV 的 `IMREAD_UNCHANGED` 读取，返回 H×W×4 的 uint8 数组，内存通道依次为 B、G、R、A。所有相机检查蓝图类型、传感器 ID、实际图像大小和元数据，并核对 `camera_info.csv` 与 JSON 标定数据。对针孔相机，由水平视场角计算的像素焦距为 `fx = fy = W / (2 tan(fov / 2))`，式中角度先转弧度。[离线验收实现](../core/verification/cameras.py)

DVS 的逐帧位姿及相对父级外参采用相机光学坐标（X 向右、Y 向下、Z 向前），元数据标记为 `pose_axes: x_right_y_down_z_forward`。`full_sensors_test` 的 RGB 和 DVS 共用机位、分辨率与视场角，要求两者内参一致，逐帧比较齐次变换矩阵，每个元素的绝对差不超过 10⁻⁵。早期 CARLA 1.0 录制缺少该标记和 DVS 标定文件，使用车体轴向（前、左、上）。对这些存量录制，离线验收可核对事件数据，做跨相机投影时需先转换轴向。[同机位实录检查](../tests/smoke_sensor_profiles.py)

2026-12-14 在 Town03_Opt 实录第 1586992–1586994 帧，共解码 597,466 个 DVS 事件。两机位的分辨率均为 1920 × 1080，像素焦距均为 960，主点均为 (960, 540)。逐帧位姿、相对父级外参及时间戳的最大差值均为 0。另用既有 Town02_Opt 明暗切换录制的 42 个回调离线重放，2,331,019 条事件的原始字节全部一致。[DVS 标定](#evidence-1) · [RGB 标定](#evidence-2)

| 蓝图 | 回调、磁盘内容与逐帧判定 |
| --- | --- |
| `sensor.camera.rgb` | `carla.Image` 的 BGRA8 像素无损写到 `F.png`。按蓝图宽高解码，校验通道数与类型。天气、曝光会影响颜色；亮度与色序由受控场景验收。[RGB](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#rgb-camera) |
| `sensor.camera.depth` | `carla.Image` 的 24 位深度码无损写到 `F.png`，R 是最低有效字节。逐像素按 `d_m = 1000 × (R + 256 G + 65536 B) / 16777215` 解码到 [0, 1000] 米。任何三字节组合都能落入该区间，通道顺序另以已知原始字节及实景参考面检验。[深度](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#depth-camera) |
| `sensor.camera.semantic_segmentation` | 从 `carla.Image` 保存 `raw/F.png`，R 是类别标签，范围 0–29。随后调用 `CityScapesPalette` 生成原有的 `F.png`。从 `<name>_raw_file` 与 `<name>_file` 打开两者，对每一像素以 1.0 调色板查表核对 RGB 色值。[语义分割及类别表](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#semantic-segmentation-camera) |
| `sensor.camera.instance_segmentation` | `carla.Image` 的原始 `F.png` 中，R 表示语义，G、B 区分实例。本项目将这两个字节无损解为 `G + 256 × B`，为 uint16 帧内实例码。检查类别表并解码实例码，受控测试另验证两辆同类车可区分。跨运行关联需要另行验证。[实例分割](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#instance-segmentation-camera) |
| `sensor.camera.optical_flow` | `carla.OpticalFlowImage` 的每像素 `(u,v)` 以 H×W×2 float32 原样写到 `raw/F.npy`。发行版的原始范围为 [-2, 2]。在当前像素取值，换算为左上角原点、向右向下为正的“本帧位置减上一帧位置”时，使用 `(u × W / 2, −v × H / 2)`。两个轴的符号与尺度经独立 RGB 特征实测。原有 `F.png` 每个分量用两字节量化。验收原始文件形状、精度、有限值与范围，解开 PNG 后与原始数据逐像素对比，容差为一个量化步长 `4/65535` 加浮点舍入余量。[像素换算](../core/optical_flow.py) · [光流](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#optical-flow-camera) |
| `sensor.camera.dvs` | `carla.DVSEventArray` 对每次已到达的回调写 `F.npy`。记录为无对齐填充的 13 字节结构：`x,y` 为 uint16 像素坐标，`t` 为 int64 仿真纳秒，`pol` 为布尔值，正极性表示变亮。逐条核对坐标边界、事件时间非负且单调不减、最晚事件不晚于本次测量（允许浮点时间戳舍入）、极性字节为 0 或 1。空事件回调可产生结构正确的零行文件。静止场景和首帧可以完全没有回调，单看文件无法区分静默和传输丢失。[DVS](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#dvs-camera) |
| `sensor.camera.rt_lens` | `carla.Image` 的鱼眼 RGB 以 BGRA8 写到 `F.png`。检查模型名称、畸变系数、蓝图归一化内参和标定来源。显式设置时 `fx,cx` 乘 W，`fy,cy` 乘 H，`fy` 的自动值沿用像素 `fx`；以 FOV 自动确定时保存来源与 FOV。当前投影场景覆盖项目配置的显式 Kannala–Brandt 模型。[光线追踪镜头](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#ray-traced-lens-camera) |
| `sensor.camera.rt_lens_distance` | `carla.DistanceImage` 采用[逐帧无损压缩](RT_DISTANCE_STORAGE_CN.md)写入 `F.zst`，回读为 H×W float32，并核对压缩前的原始字节摘要。保留旧归档 `F.npy` 的读取路径。保存沿射线的欧氏距离。中心和离轴平面区域的中位误差均须 ≤0.15 m。无命中天空保留 100000 m。[官方定义](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#ray-traced-lens-distance-camera) |
| `sensor.camera.rt_lens_instance` | `carla.Image` 的 BGRA8 无损写入 `F.png`。类别取 R，实例键为 B×256+G，仅在同一 episode 内关联。天空为 (11, 65535)。同类双车内部区域各有至少 99% 的像素对应同一实例，两车实例键不同且连续四帧稳定。[官方定义](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#ray-traced-lens-instance-camera) |

光追三路共用镜头标定和光学坐标。见[同机位读取、受控物理参考、六机位实录及成本](RT_LENS_CN.md)。

## CARLA 1.0 语义色表

语义相机的 R 字节、实例相机的 R 字节和语义 LiDAR 的 `ObjTag` 共用 0–29 的类别编号。项目色表按编号保存官方 Python 枚举名和 8 位 RGB 三元组。例：`Pedestrians` 是 12，对应 RGB (220, 20, 60)；`Rock` 是 29，对应 RGB (180, 130, 70)。`Any`（255）是查询通配符。离线验收遇到范围外的传感器标签会报错。[项目色表](../core/semantic_palette.py) · [官方类别定义](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/LibCarla/source/carla/rpc/ObjectLabel.h) · [官方 RGB 值](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/LibCarla/source/carla/image/CityScapesPalette.h)

运行 `.venv/bin/python -m unittest discover -s tests -p test_semantic_palette.py` 可核对 30 个枚举名、整表 RGB 校验和、查看器着色及 BEV 接缝。语义 BEV 在重叠区取权重最大的源瓦片像素，权重相同时按网格顺序取第一块。用四块 Town02_Opt 实录瓦片重算后，416 × 416 像素的拼图中色表以外的像素从 4,147 个降为 0。[回归测试](../tests/test_semantic_palette.py)

## 受控场景与判定

运行时固定地图、车和相机位置、曝光、天气与仿真步长，记录蓝图属性、分辨率、预热帧数和用于计算的帧号。除光流与 DVS 的运动/亮度切换外，静态指标在预热后连续三个采样帧均须达标。保留参考平面、物体位置或手工标定的 ROI 像素范围，使第二次采集能重复计算。单帧文件检查与下列实景测量分别记录结论。

| 相机 | 布置、正例门槛与反例 |
| --- | --- |
| RGB | 镜头正对红、绿、蓝三块漫反射色板，每块取不含边缘的 20×20 像素。各自目标通道中位数应比另外两个至少高 20（8 位色阶）。交换 R/B 后，红、蓝两块必须失败。 |
| 深度 | 在光轴正前方 5 m 和 15 m 分别放置正对相机的平面，用相机光心到平面的距离作真值。中心 20×20 像素的中位深度绝对误差均 ≤0.10 m。对调 R/B 后同一测量应失败。编码单测另外覆盖零、满量程及已知混合字节。 |
| 语义 | 选择明确属于道路（1）和小汽车（14）的两个可见区域，剔除边界 3 像素。每区至少 100 像素，预期类别占比均 ≥99%。将一个像素的预览色改成其他类别颜色，文件校验必须失败；调色板一致性本身无法判断场景物体是否标错类。 |
| 实例 | 同帧拍摄两辆可分辨的小汽车，各取至少 100 个内部像素。每区 ≥99% 像素须具备类别 14 和该区同一实例码，两区实例码须不同。复制第一辆的实例码覆盖第二辆应失败。 |
| 光流 | 锁定相机并先拍完全静止的高对比平面，其内部 ROI 中位位移模应 <0.5 px。随后分别做横向、纵向单轴移动，使独立 RGB 特征对应点的连续帧位移为 5–20 px；选至少 12 个非遮挡内部特征，按 CARLA 帧配对与方向计算分量，和特征位移的中位误差应 <2 px。交换 u/v 或颠倒运动方向应失败。首帧缺少上一帧参照，排除于运动门槛。 |
| DVS | 固定相机、阈值、曝光，关闭正负阈值噪声。在标出的高对比 ROI 内重复“暗→亮→暗”三次，每次变亮、变暗的对应时间窗分别至少有一个 ON、OFF 事件。静止阶段记录回调和事件数；把两个窗口的极性对调应失败。未收到回调时记录时间窗状态；写入空文件只适用于确实收到空包的情况。 |
| 鱼眼 RGB | 使用 `fisheye_hss` 的显式标定，同时采集同位置同朝向的针孔参考图和鱼眼图，使用静止、有纹理、无遮挡的视角。将参考特征经 Kannala–Brandt 投影到鱼眼像面，要求至少 12 对特征误差 <3 px，全部有效匹配的中位误差 <3 px；将鱼眼主点人为偏移 20 px 后沿用同一批匹配应触发失败。场景脚本已自动计算正例。[几何验收脚本](../tests/smoke_sensor_profiles.py) |

## 执行与证据

从项目根目录运行。第二条命令的参数指向含本轮 `capture.yaml`、索引与传感器文件的真实录制目录。第三条需要独占一个已启动的 CARLA 1.0 实例，会实际创建传感器并运行投影验证。

```sh
.venv/bin/python -m unittest -v tests.test_camera_acceptance
.venv/bin/python tests/validate_sensor_recording.py /path/to/recording
.venv/bin/python tests/smoke_sensor_profiles.py --port 2000
.venv/bin/python tests/smoke_sensor_reference.py --port 2000
```

编码回归覆盖写入器、重新解码、已知颜色/位序/实例码、语义预览和光流量化损坏、DVS 空包及无效事件。[相机回归测试](../tests/test_camera_acceptance.py)

第四条命令同样独占 CARLA，使用 Town01_Opt 的第 1 号出生点。通过 `world.cast_ray` 检查中心和四周共五处的道路类别及高差，把静态支架放在中心路面上方 6 m。生产 CLI 录六帧，通用验收逐帧解码全部九路数据。几何验收使用最后三帧的中心 20×20 像素，每帧要求深度中位误差 ≤0.10 m，语义和实例同时判为道路的占比 ≥99%，主实例占比 ≥99%，静态光流中位位移 <0.5 px。另检查旋转 LiDAR、语义 LiDAR 和混合固态 LiDAR（HSS）的路面高程，语义 LiDAR 的类别，GNSS 对地图坐标投影的误差以及水平固定 IMU 的重力、角速度和东向航向。脚本输出每帧误差与录制目录。[受控参考场景](../tests/smoke_sensor_reference.py) · [世界射线](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/python_api.md#carla.World.cast_ray) · [地图地理投影](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/python_api.md#carla.Map.transform_to_geolocation)

2026-11-30，以上 6 m 道路场景在本机 CARLA 1.0 通过。录制目录为 `raw_data/record_2026_1130_2256`，九路共 54 条索引观测全部成功解码。世界帧 3437785、3437786 和 3437787 的深度中位误差均为 0.315 mm，语义与实例的道路占比、主实例占比均为 100%，静止光流中位位移为 0 px。三种 LiDAR 路面高程绝对误差 P95 均为 0.000954 mm。HSS 使用 30° 水平视场、32 通道、0.25° 水平分辨率和垂直向下安装，三帧各有 3840 个回波。每帧 2044 个回波落在中心半径 0.9 m 内，使用传感器局部 +X 轴计算与参考路面的距离。三帧的 GNSS 水平误差均为 0 m、高程误差小于 0.001 mm，IMU 重力误差小于 0.000001 m/s²、陀螺读数范数为 0 rad/s。这些数值衡量同一次仿真中几种数据输出与地图参考的一致性。

本机既有样本 `raw_data/record_2026_1130_2203_1` 与 `raw_data/record_2026_1130_2203` 各抽取相应传感器三帧，RGB、深度、实例、DVS 和鱼眼通过文件与标定检查。旧样本中的语义只有调色板 PNG，光流只有量化 PNG，两者在新增原始文件索引门槛下均为缺失。旧全量配置中同位置的语义色与实例 R 类别逐像素核对过一帧，不能借此补回原始观测。后续 Town10HD_Opt 实录已逐帧核对三色色板与 5 m、15 m 平面。双车完全遮挡后的首帧在默认 Low 渲染下漏画，独立配置下连续两次通过。[实录与渲染配置](CONTROLLED_TARGETS_CN.md) 动态光流与 DVS 明暗切换已通过独立 RGB 对照。[实录与复跑](CONTROLLED_MOTION_CN.md)

## 动态光流实录

在 Town02_Opt 第 25 号出生点上方用同位姿针孔 RGB 和光流相机俯拍路面与标线。分辨率为 640 × 480，仿真步长为 0.05 s。前后静止，中间用一次同步批命令同时平移两个相机，依次产生向左、向右、向下、向上的约 10 px 位移，各四帧。仅根据 RGB 选择内部角点与双向追踪误差小于 0.5 px 的匹配，再在当前帧对应像素采样原始光流。每个点的参考位移为当前 RGB 坐标减去上一帧坐标，端点误差取两个位移向量之差的欧氏距离。

2026-12-05 实录覆盖 514389–514411，共 23 帧，两路各 23 条观测。首尾 7 个静止帧的 ROI 中位位移为 0 px。16 个运动帧各有 171–177 对特征，合计 2,803 对。每帧的中位端点误差均小于 2 px，最大为 0.6051 px。交换两个像素分量时，每帧中位误差至少 13.66 px，整体反号时至少 19.32 px。初次逐台设置相机位姿时，一帧发生约 10 px 误差。正式样本改用同一批命令提交移动，并保留每个连续帧。录制和离线重算分别使用以下命令。逐帧结果在运行目录的 `motion_flow_acceptance.json`，逐特征坐标、光流和端点误差在 `motion_flow_tracks.csv`。

```sh
.venv/bin/python tests/smoke_motion_flow.py --port 2960 --output-root raw_data/flow_reference
.venv/bin/python tests/smoke_motion_flow.py --verify raw_data/flow_reference/record_YYYY_MMDD_HHMM
```

<a name="surround-view-and-ipm"></a>

## 环视鱼眼与地面 IPM 验收

以 `surround_demo` 录制的 Tesla Model 3 为基准。六路连续 180 个同步帧，逐路核对 PNG、内外参、位姿与 master 的绝对帧号、仿真时间（容差 1 µs）。相邻光轴方位间隔 60°；每台相机的图像内容须随车移动。

在车辆坐标的 z=0 平面、20 m × 20 m 范围内逆投影。图像上方为车头，左方为车左，每像素 4 cm；车身轮廓和无观测地面设为透明。在距车辆原点 3–8 m 的环带要求 ≥98% 面积有视野、≥70% 被至少两路同时观测。用独立同步俯拍针孔相机检查可辨识的地面纹理，跨起中末段至少 3 帧各有 ≥12 个双向匹配地标，地标水平位置差中位数 ≤0.15 m。另查相邻鱼眼在纹理重合区的接缝。地面模型适用于局部平路；路沿、车辆和建筑的高度会引入视差。参考相机只用于对照。

检查光追输入图时，四个角的像素中心都必须落在标定镜头的有效角度内。发布包实测，显式焦距搭配蓝图默认的 90° 视场会在图像外圈重复径向纹理。环视配置把蓝图视场设为 170°，半角上限设为 85°，像素焦距为 256 px。IPM 在这个域内按光轴夹角和图像边界加权。单路无效像素在重叠区的计数和融合权重均为零。[官方镜头参数](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#ray-traced-lens-camera)

从起点到终点均匀抽取 19 个帧号。在独立俯拍深度距参考平面不超过 5 cm 的区域，选角点进行双向归一化相关匹配，搜索半径 88 cm，整数像素测量分辨率 4 cm。分三个时间段各要求至少一个合格帧；每个有 ≥12 个匹配的抽样帧均须满足 15 cm 的中位误差上限。六对相邻鱼眼各要求全片抽样累计 ≥3 个双向匹配，按接缝分别计算的中位误差也须 ≤15 cm。对每台鱼眼再独立检查偏离光轴至少 60° 的有效区域，与俯拍图至少匹配 3 次，地面位置差的中位数须 ≤15 cm。低纹理区在报告中保留实际匹配数。

```sh
.venv/bin/python tests/validate_sensor_recording.py raw_data/record_YYYY_MMDD_HHMM
.venv/bin/python tests/validate_surround_recording.py raw_data/record_YYYY_MMDD_HHMM
```

2026-12-02，CARLA 1.0、RTX 4090、Epic、Town10HD_Opt 的本机样本为 `raw_data/record_2026_1202_0138`。数据由干净提交 `06c8b71` 产生，帧号 710266–710445。车辆行驶 40.53 m，六路鱼眼的 1080 个时间戳与主时钟逐项相等。3–8 m 环带的几何覆盖率为 100%，至少双路覆盖率为 76.63%。

19 个抽样帧共得到 649 次俯拍匹配。17 帧达到每帧 12 个地标，逐帧中位误差最高 8.94 cm；另两帧各有 9 个匹配。六对接缝共得到 691 次匹配，各对中位误差为 0–4 cm。六台相机在离轴角 ≥60° 的区域分别与俯拍参考核对，共 121 次匹配，各相机中位误差为 4.0–5.7 cm。数值为零表示两点落在同一像素。原始录制目录内有 `surround_acceptance.json`、`preview.mp4` 和 `ipm/index.csv`。

## 本地验证资料

以下路径相对于采集机上的仓库根目录。实录数据和生成的报告未纳入 Git。

- <a name="evidence-1"></a>DVS 标定 — `raw_data/record_2026_1214_2348_1/ego_vehicle/camera_dvs/sensor_metadata.json`
- <a name="evidence-2"></a>RGB 标定 — `raw_data/record_2026_1214_2348_1/ego_vehicle/camera_rgb/sensor_metadata.json`
