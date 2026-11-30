# CARLA 1.0 相机原始数据验收

目标是从一个已关闭的采集目录还原 Python API 的每次观测。下表的编码定义取自 CARLA 1.0 发布源码。场景中的像素、距离、占比和样本数均为本项目的验收阈值。[CARLA 1.0 传感器参考](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md)

## 每帧可执行检查

车目录的 `sensor_index.csv` 提供世界帧号、仿真时间（秒）和各传感器的相对路径。以下用 `F` 表示补零到十位的世界帧号。PNG 用 OpenCV 的 `IMREAD_UNCHANGED` 读取，返回 H×W×4 的 uint8 数组，内存通道依次为 B、G、R、A。所有相机检查蓝图类型、传感器 ID、实际图像大小和元数据。六种稠密相机另核对 `camera_info.csv` 与 JSON 标定数据。对针孔相机，由水平视场角计算的像素焦距为 `fx = fy = W / (2 tan(fov / 2))`，式中角度先转弧度。[离线验收实现](../tests/sensor_acceptance_cameras.py)

| 蓝图 | 回调、磁盘内容与逐帧判定 |
| --- | --- |
| `sensor.camera.rgb` | `carla.Image` 的 BGRA8 像素无损写到 `F.png`。按蓝图宽高解码，校验通道数与类型。天气、曝光会影响颜色；亮度与色序由受控场景验收。[RGB](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#rgb-camera) |
| `sensor.camera.depth` | `carla.Image` 的 24 位深度码无损写到 `F.png`，R 是最低有效字节。逐像素按 `d_m = 1000 × (R + 256 G + 65536 B) / 16777215` 解码到 [0, 1000] 米。任何三字节组合都能落入该区间，通道顺序另以已知原始字节及实景参考面检验。[深度](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#depth-camera) |
| `sensor.camera.semantic_segmentation` | 从 `carla.Image` 保存 `raw/F.png`，R 是类别标签，范围 0–29。随后调用 `CityScapesPalette` 生成原有的 `F.png`。从 `<name>_raw_file` 与 `<name>_file` 打开两者，对每一像素以 1.0 调色板查表核对 RGB 色值。[语义分割及类别表](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#semantic-segmentation-camera) |
| `sensor.camera.instance_segmentation` | `carla.Image` 的原始 `F.png` 中，R 表示语义，G、B 区分实例。本项目将这两个字节无损解为 `G + 256 × B`，为 uint16 帧内实例码。检查类别表并解码实例码，受控测试另验证两辆同类车可区分。跨运行关联需要另行验证。[实例分割](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#instance-segmentation-camera) |
| `sensor.camera.optical_flow` | `carla.OpticalFlowImage` 的每像素 `(u,v)` 以 H×W×2 float32 原样写到 `raw/F.npy`。官方给出归一化范围 [-2, 2]，分量乘相应图像宽高得到像素单位。原有 `F.png` 每个分量用两字节量化。验收原始文件形状、精度、有限值与范围，解开 PNG 后与原始数据逐像素对比，容差为一个量化步长 `4/65535` 加浮点舍入余量。[光流](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#optical-flow-camera) |
| `sensor.camera.dvs` | `carla.DVSEventArray` 对每次已到达的回调写 `F.npy`。记录为无对齐填充的 13 字节结构：`x,y` 为 uint16 像素坐标，`t` 为 int64 仿真纳秒，`pol` 为布尔值，正极性表示变亮。逐条核对坐标边界、事件时间非负且单调不减、最晚事件不晚于本次测量（允许浮点时间戳舍入）、极性字节为 0 或 1。空事件回调可产生结构正确的零行文件。静止场景和首帧可以完全没有回调，单看文件无法区分静默和传输丢失。[DVS](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#dvs-camera) |
| `sensor.camera.rt_lens` | `carla.Image` 的鱼眼 RGB 以 BGRA8 写到 `F.png`。检查模型名称、畸变系数、蓝图归一化内参和标定来源。显式设置时 `fx,cx` 乘 W，`fy,cy` 乘 H，`fy` 的自动值沿用像素 `fx`；以 FOV 自动确定时保存来源与 FOV。当前投影场景覆盖项目配置的显式 Kannala–Brandt 模型。[光线追踪镜头](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#ray-traced-lens-camera) |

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

本机既有样本 `raw_data/record_2026_1130_2203_1` 与 `raw_data/record_2026_1130_2203` 各抽取相应传感器三帧，RGB、深度、实例、DVS 和鱼眼通过文件与标定检查。旧样本中的语义只有调色板 PNG，光流只有量化 PNG，两者在新增原始文件索引门槛下均为缺失。旧全量配置中同位置的语义色与实例 R 类别逐像素核对过一帧，不能借此补回原始观测。上表中独立色板、测距平面、双车 ROI、受控光流运动和 DVS 亮度切换均需记录实景测试证据后才能宣告通过。
