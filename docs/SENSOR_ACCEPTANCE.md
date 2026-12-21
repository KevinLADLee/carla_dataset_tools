# CARLA 1.0 传感器原始数据验收

验收对象是一份由正式录制入口生成、可移交给另一位研究者离线解析的运行目录。以 Linux 发行包配套 Python 3.12 wheel 和服务端的实际蓝图库为版本依据。本机枚举到 28 个蓝图，当前录制器实现其中 15 个。官方手册定义测量物理量、单位和编码，本仓库定义测试场景、容差及通过条件。[发行版传感器手册（固定提交）](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md) · [官方同步时钟说明](https://carla-ue5.readthedocs.io/en/latest/core_synchrony/)

## 全传感器一秒回归

从项目根目录运行以下命令，环境要求见[本地安装](../AGENTS.md)。测试会自动启动和关闭独占的 CARLA 1.0 Linux 服务，使用 Epic 离屏渲染、64 spp 鱼眼和阻塞回读。默认端口为 3700–3703，`--port` 可更换起始端口。

```sh
.venv/bin/python tests/smoke_all_sensors.py
```

每次在 `raw_data/` 下创建新的 `all-sensors-*` 目录，包含 `capture.log`、原始录制目录和 `report.json`。标准输出也是 JSON。自动化任务用退出码 0 和顶层 `passed=true` 判定通过。录制失败或数据不合格时退出 1，查看 `error`、`failure_reason` 和 `last_verified_frame`。

需要指定输出目录和离线复验时可执行以下命令。只回读可信的本地录制。

```sh
set -e
out="raw_data/all-sensors-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python tests/smoke_all_sensors.py --output "$out" --port 3700
.venv/bin/python tests/smoke_all_sensors.py --verify-only "$out"/record_* > "$out/replay.json"
```

`--output` 拒绝已有目录。`--verify-only` 不启动服务，要求录制时使用的 YAML 与仓库里的[短测配置](../tests/fixtures/all_sensors.yaml)逐字节一致。其他配置用 `tools/verify_recording.py` 核验。

### 短测通过条件

- Town02_Opt、ClearNoon、种子 42。两辆车和一个路侧单元共用 20 Hz 的世界时钟，连续录 20 帧。自车挂载当前注册的全部 15 类传感器，对车加装两种电台，路侧单元加装自定义电台。共 18 路、360 条观测。新增注册类型漏配、重复挂载同类自车传感器或缺少解码器时，启动前即失败。
- 录制成功退出，新目录只有一份录制，清单为 `complete`。用正式核验器按请求 SHA-256、清单、世界快照、位姿、标定和索引逐帧解码，每路 20 条，时间戳容差 1 微秒。缺文件、数据损坏或索引错帧均失败。
- 每帧检查针孔和鱼眼 RGB 的灰度变化、深度变化、语义类别和实例码的多样性。三种 LiDAR 每帧均须有点。光流至少一帧有绝对值大于 `1e-5` 的归一化分量。整段须有 DVS 事件和雷达检测。IMU 与 GNSS 每帧数值合法，整段各至少一次有非零加速度分量和非零经纬度分量。
- CAM 每辆车至少两帧收到唯一对车的消息。自定义 V2X 的每个接收端须收到另两端的消息。检查站号、正文名称和角色，虚拟路侧单元的站号取自电台元数据。允许单帧无消息，收包数与文件数分别统计。

### 读取报告

用 `coverage` 了解注册数、通过数、失败和未核验的类型。按 `streams["ego/hss"]` 等路径查询各路观测数、有效帧数、相对主时钟的最大位姿时间差。按 `unit` 解读 `total`，单位为点、事件、检测、消息或有效帧。电台另列 `messages_from`。通用核验失败时，尚未执行的内容检查标为 `unverified`。某一路内容异常时继续检查其余流，同类型的全部接收端都通过才计入通过类型数。

`unregistered_1_0` 列出本页 Linux 发行包清单中尚未接入的蓝图，不参与通过率。短测检查多传感器同步采集和基本信号。物理精度、通信极限与持续稳定性由受控场景和长录分别验证。

## 离线渲染与同步时间戳

默认 profile 的 `frame_step=1`。世界和 Traffic Manager 同步运行，按 `fixed_delta_seconds` 推进。每次保存前核对 `world.tick()` 返回的绝对帧号与快照帧号，再将周期传感器的原生 `frame` 和 `timestamp` 与快照对齐，时间容差为 1 µs。录制器等待所有应到的观测写完后才请求下一步。渲染和周期回调各有 120 秒的墙钟故障时限。显式降采样的配置按其保存周期验收。DVS 包内各事件的纳秒时刻、CAM 正文内的生成时间均原样保留。[官方同步时钟](https://carla-ue5.readthedocs.io/en/latest/core_synchrony/)

正式实景使用 Epic 离屏渲染。光追鱼眼使用 `sensor.camera.rt_lens`，每像素默认 64 次采样，移动平台开启降噪，采用 AutomotiveHDR。自定义 YAML 可覆盖这些渲染属性。服务端需将每帧路径追踪的采样次数上限设为至少 64，并将 `carla.RTLens.SyncModeBlockingReadback` 设为 1。配对的 HSS 在 120° 视场内以 0.1° 角距扫描。验收逐帧检查镜头重投影和点云，测量图、类别图等模态按照各自原生编码验收。[服务启动命令](../AGENTS.md) · [官方光追镜头属性](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#ray-traced-lens-camera)

同步录制要求 `synchronous_mode: true`。慢速周期传感器的 `sensor_tick` 必须是世界步长的整数倍，且该倍数必须整除 `frame_step`。录制器用预热回调确定各路首个共同采样帧，忽略预热和未选中的帧。没有公共相位或回调队列溢出时，录制失败并保留失败原因。V2X 按事件接收，不参与周期相位计算。[混合采样复跑与边界](CARLA_1_0_REVIEW.md)

## 已接入的 15 种

| 责任与入口 | 每种数据的标准 |
| --- | --- |
| 相机组，7 种 | 针孔 RGB、光追鱼眼 RGB、深度、语义分割、实例分割、光流、DVS。逐种列出原始通道、标定、正例、反例和物理参考。[相机验收表](SENSOR_CAMERAS.md) |
| 点云、导航与通信组，8 种 | 旋转、语义和混合固态 LiDAR，Radar、IMU、GNSS、CAM 和自定义 V2X。逐种列出字段类型、单位、允许的空观测和场景判据。[非相机验收表](SENSOR_LIDAR_NAV_V2X.md) |
| 采集与集成组 | 校验 YAML、运行结果和完整帧组，从归档配置遍历到实际字节。真实服务检查 13 个配置并执行四组短录制，另测混合周期、静态物理参考场景和 Town12 雨夜 200 帧样例。[全类型采集](../tests/smoke_sensor_profiles.py) · [混合采样](../tests/smoke_multirate.py) · [物理参考场景](../tests/smoke_sensor_reference.py) · [离线核验库](../core/verification/) · [集成验收脚本](../tests/validate_sensor_recording.py) |

### 通用通过条件

1. 同一专用服务由一个客户端推进同步世界，使用固定步长。写盘前将原生测量的帧号和时间与当步快照对照，有回调的传感器使用测量自带的世界位姿。完整运行须记录双方版本 1.0、原始或生效配置归档、SHA-256、成功状态以及请求和实生车辆数。显式 YAML 的车辆数必须满足请求。
2. 设世界步数为 N、每 k 步保存一次，从第一个世界步开始保存。完整组数为 ⌈N/k⌉。主索引的绝对帧号每次增加 k，仿真时间差与 k 倍固定步长的偏差 ≤10 µs；车辆、传感器索引及位姿与主索引的时间差 ≤1 µs。最后完整帧和每路计数须与磁盘数据一致。20 Hz、200 步共 10 秒仿真时间，首末样本时间差应为 9.95 秒。
3. 以父演员和传感器名定位观测。核对蓝图、显式属性、位姿有限值，解码每个被索引文件或聚合表对应的绝对帧。语义类别及光流的原始文件也必须可解码；将别帧文件改名、错帧、截断、元数据与内容矛盾等故障在相应可检测的字段上应使验收失败。纯静态场景可能连续产生相同像素，文件名与内容不能单独证明回调时序，录制时还需比对原生测量帧号。
4. 事件数与帧组数分开统计。DVS 静止时或 V2X 无接收方时可能安静；以触发正例另验数据链。当前严格同步录制在 DVS 整帧无回调时会报告超时并保留部分结果；已收到的零事件包则可保存为零行数组。异步事件流的长时汇聚列入 S1。CAM 双车用例要求两端各有至少两个实收帧且每端可辨认唯一对端。公式、范围、同帧关联、对照参考场景分别留证。专表中尚待执行的移动、刺激或故障场景保持待验收。

## 本机实测记录

本机使用配套 1.0 客户端和服务端、RTX 4090、Linux 离屏渲染。以下目录名位于项目的 `raw_data/` 下；原始数据保留在开发机。用归档 YAML 可在另一实例重新生成并独立验收。

| 场景 | 证据和结果 |
| --- | --- |
| Town12、HardRainNight、20 Hz | `record_2026_1130_2250`，1 辆主车、5 辆背景车。200 个连续帧组共解码 400 个文件。大地图加载超时的首次失败记录保留在 `record_2026_1130_2249`。 |
| 模态、校准与通信 | `record_2026_1130_2253` 及同名的 `_1`、`_2`、`_3` 目录，四组共 97 个传感器帧记录、覆盖 15 种蓝图。光追鱼眼 30 对匹配中 19 对误差 <3 px，中位数 1.15 px。两辆车各收到 13 条对车 CAM；175 个静态目标雷达回波均在速度对照容差内。 |
| Town01_Opt、6 m 固定支架 | `record_2026_1130_2256`，9 路 × 6 帧共 54 条。最后三帧深度中位误差均为 0.315 mm，道路类别一致率 100%；HSS 每帧有 2044 个点落在参考路面区域，高程绝对误差 P95 <0.001 mm。误差衡量同一仿真中独立数据接口的一致性。[参考场景细则](SENSOR_CAMERAS.md) |

最终写入器增加了原生测量时钟检查、测量位姿的相机光学坐标转换和无线回调等待。再次完整运行四组采集（`record_2026_1130_2304` 及 `_1` 至 `_3`）后，15 类、97 条观测再次通过；鱼眼重投影中位误差 1.46 px，两个 CAM 接收端各有 15 个非空帧。117 项离线回归也已通过。

2026-11-30，改用 Epic 离屏和每像素 64 次采样后，在 `Town01_Opt` 连续录制 100 个 0.05 秒的仿真步。目录 `raw_data/record_2026_1130_2335_1` 中 100 张鱼眼 PNG 和 100 份 HSS PLY 全部解码，两路原生测量时间与主索引的最大差均为 0 秒。绝对帧为 1377991–1378090，首末时间差 4.95 秒，点云每帧 46461–50522 点。逐帧日志中 tick 和写盘的墙钟耗时之和中位数为 131 毫秒，全部 100 帧均超过仿真步长的 50 毫秒。同配置独立对拍得到 32 对有效匹配，其中 25 对重投影误差小于 3 px，中位数 1.06 px。在一次 tick 返回后等待两路图像，再人为暂停 0.10 秒，期间世界帧号和仿真时间均保持原值。

受控实录另覆盖动态光流、DVS 明暗切换、运动靶雷达、RGB 色板、双距离深度、同类双车遮挡和 V2X 通信距离。[运动与明暗切换](CONTROLLED_MOTION.md) · [色板、平面、实例和通信距离](CONTROLLED_TARGETS.md)

## 本机其余 13 个蓝图的接入门槛

下表为待开发项。每个新写入器均需使正常 CLI、离线解码、受控场景和反例回归一起通过，再加入支持清单。数值阈值为本项目首版受控场景门槛。

| 完整蓝图 | 最小实景与判据 |
| --- | --- |
| `sensor.camera.normals` | 保存原始 BGRA。俯拍已知水平路面，对 RGB 作 2v/255−1 解码；中心 9×9 像素的法向模长中位数距 1 ≤0.03，竖直分量中位数 >0.95。[法线](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#normals-camera) |
| `sensor.camera.rgb_fisheye` | 保存原始像素与光栅镜头参数。固定 Kannala–Brandt 镜头同位姿对拍，至少 12 对特征重投影误差 <3 px，匹配误差中位数 <3 px；再用红绿蓝目标逐块核对主色通道。当前 Linux Low 光栅样本发现颜色和纹理异常，需在目标渲染设置重验。[鱼眼家族](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#fisheye-cameras) |
| `sensor.camera.depth_fisheye` | 用无损原始 RGB24 解码米值。在镜头中心用已知平面与射线测距，中位误差 ≤0.15 m；在两个离轴角度额外对照射线与平面，记录实测深度定义、投影和有效掩码。[鱼眼家族](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#fisheye-cameras) |
| `sensor.camera.semantic_segmentation_fisheye` | 记录原始类别。与同一镜头同位姿的实例通道比较，避开轮廓的路面及车辆 ROI 中 ≥99% 的像素与各自已知类别一致。[鱼眼家族](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#fisheye-cameras) |
| `sensor.camera.instance_segmentation_fisheye` | 同画面两辆同类车各取内部 ROI。每个 ROI ≥99% 同一实例码，两车实例码不同，连续静止三帧保持关联；用已知字节样本验证 G 为低位、B 为高位。[鱼眼家族](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#fisheye-cameras) |
| `sensor.camera.rt_lens_distance` | 保存 H×W float32 沿射线的欧氏距离。中心和离轴目标的内部像素对照各自射线，误差 ≤0.15 m；朝天空无命中处验证 100000 m 哨兵。[光追距离](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#ray-traced-lens-distance-camera) |
| `sensor.camera.rt_lens_instance` | 同类双车内部 ROI 分开识别，保存 GPU 实例键，按 episode 关联。无命中天空校验类别 11、实例 65535。将轮廓及玻璃像素从双渲染器内部 ROI 比较排除。[光追实例](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#ray-traced-lens-instance-camera) |
| `sensor.other.collision` | 同一仿真场景先停车，再低速接触已知固定障碍。静止隔离段零事件，触碰时返回双方身份、绝对帧和有限且模长大于零的冲量（N·s）。同帧多对象碰撞逐条保留，以双事件回放测试防覆盖。[碰撞](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#collision-detector) |
| `sensor.other.lane_invasion` | 沿车道行驶一段、随后越过已知车道线。前段零事件，跨线段至少一条，穿越标线类型与该路段 OpenDRIVE 标线一致，保留同事件中所有标线。[车道越界](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#lane-invasion-detector) |
| `sensor.other.obstacle` | 设有限探测距离与已知半径，用同一静止目标测试范围内、外两处。范围内事件须记录正确目标、米制距离（与沿程目标表面真值差 ≤0.2 m），范围外及空路段零事件。[障碍物检测](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#obstacle-detector) |
| `sensor.other.autoware_gnss` | 零噪声与普通 GNSS 同位姿采三帧，对照地图投影，经纬误差 ≤10⁻⁶ 度、高程误差 ≤0.10 m。Python 输出按地理坐标验收；ROS 2 的 MGRS 主题属独立接口。[Autoware GNSS](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#autoware-gnss-sensor) |
| `sensor.other.vehicle_status` | Python 回调仅提供帧、时间和变换，做三帧挂载几何与时钟检查。需要车辆运动和控制量时对照同帧 `carla.Vehicle` 与已有 `vehicle_status.csv`。ROS 2 六类报告若另行接入，分别验证消息类型、时间及字段。[车辆状态](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#vehicle-status-sensor) |
| `sensor.other.rss` | 本机列出蓝图，随包 wheel 未导出 `RssSensor` 和 `RssResponse`。先用同版本客户端和服务端收到可解码的有效响应，再以空路、前方近距离慢车两段验证约束随风险改变，保存响应有效性、帧号和施加约束；本发行组合标为能力不可用。 |

## 本地复跑

先启动独立的 CARLA 1.0 渲染服务，按顺序使用该端口。最后一条命令也可脱离服务运行，输入换成实际录制目录；损坏时返回非零并指出文件或传感器、帧与原因。

```sh
.venv/bin/python -m unittest discover -s tests
.venv/bin/python tests/smoke_sensor_profiles.py --port 2000
.venv/bin/python tests/smoke_sensor_reference.py --port 2000
.venv/bin/python data_recorder.py --config config/examples/capture.yaml --port 2000
.venv/bin/python tests/validate_sensor_recording.py raw_data/record_YYYY_MMDD_HHMM --config config/examples/capture.yaml
```
