# CARLA 1.0 原始传感器验收

[English version](SENSOR_ACCEPTANCE.md)

Linux Python 3.12 wheel 支持 **17/28 类**。按[发行版编码](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md)、[同步时钟](https://carla-ue5.readthedocs.io/en/latest/core_synchrony/)与项目阈值验收。

<a name="all-sensor-smoke-test"></a>

## 全传感器一秒回归

[安装](../AGENTS.md)后在仓库根目录运行。自动启停独占 Epic 离屏服务，端口 3700–3703，`--port` 改起点。

```sh
.venv/bin/python tests/smoke_all_sensors.py
```

`raw_data/all-sensors-*` 含 `capture.log`、实录及 `report.json`。须退出 0 且输出 `passed=true`。退出 1 查 `error` 及可用的 `failure_reason` 与 `last_verified_frame`。

另可指定新目录离线复验可信实录。YAML 须逐字节匹配[短测配置](../tests/fixtures/all_sensors.yaml)，否则用 `tools/verify_recording.py`。

```sh
set -e
out="raw_data/all-sensors-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python tests/smoke_all_sensors.py --output "$out" --port 3700
.venv/bin/python tests/smoke_all_sensors.py --verify-only "$out"/record_* > "$out/replay.json"
```

### 短测通过条件

Town02_Opt，ClearNoon，种子 42。仅一份完整录制，**20 Hz 连续 20 帧 × 20 路 = 400 条**。启动前查自车每类一路、对车两种电台、路侧自定义电台及各类解码器。

| 范围 | 信号要求 |
| --- | --- |
| 每帧 | 旋转、语义、HSS 点云非空，针孔灰度、深度、类别和实例码各有变化。 |
| 每帧[光追三路](RT_LENS_CN.md) | 核对标定、实测位姿。未命中与天空一致率 ≥99.9%，命中区灰度、距离、类别、实例各有变化。 |
| 全段 | 至少各一次归一化光流分量绝对值 >1e-5、DVS 事件、雷达回波、非零加速度分量和非零经纬分量。逐帧验 IMU、GNSS。 |
| 通信 | 各车 ≥2 帧收到对车 CAM。各站收齐另两站自定义消息。查站号、名称、角色。路侧站号取电台元数据。可静默。 |

### 读取报告

- `rt_lens` 汇总帧、像素、天空冲突及最大位姿差。[结果与反例](RT_LENS_CN.md#自动化回归)
- `coverage` 按类统计。通用核验失败标 `unverified`。单路失败继续查，全接收端通过才算该类通过。`unregistered_1_0` 不计。
- `streams["ego/hss"]` 含观测数、有效帧及最大时差。按 `unit` 读 `total`，电台 `messages_from` 分站计数。

## 录制要求

1. 单客户端[推进时钟](https://carla-ue5.readthedocs.io/en/latest/core_synchrony/)，`synchronous_mode: true`，同步 Traffic Manager。写前核对 `world.tick()`、快照与原生帧，采用实测位姿，写完再推进。渲染与周期回调各限墙钟 120 s。
2. [启动](../AGENTS.md) Epic 离屏，路径追踪上限 ≥64，`carla.RTLens.SyncModeBlockingReadback=1`。[光追 RGB](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#ray-traced-lens-camera) 默认 64 spp、降噪和 AutomotiveHDR，YAML 可覆盖。配对 HSS 扫 120°，间隔 0.1°。
3. [慢速采样](CARLA_1_0_REVIEW_CN.md)的 `sensor_tick / fixed_delta_seconds` 须为 `frame_step` k（默认 1）的正因数。预热对相（V2X 除外），忽略预热和跳帧。无共同相位或队列溢出即失败。
4. N 步从零存 ⌈N/k⌉ 组，主索引帧差 k、时差 k 步 ±10 µs。车、传感器、位姿对主时钟 ≤1 µs。20 Hz、200 步共 10 s，k=1 首末差 9.95 s。
5. 查两端 1.0、请求归档及 SHA-256、完整性、车数（须符合显式 YAML）、末帧和各路计数。按主体、传感器、帧解码索引文件与表行，含原始语义和光流。查属性与有限位姿。静态像素不能证明对时。
6. 事件单计，保留 DVS 纳秒与 CAM 生成时刻。DVS 空包可存零行，严格同步缺回调则超时并留部分结果。物理精度、通信边界和耐久性另验。

## 已支持类型与测试

- [9 种相机](SENSOR_CAMERAS_CN.md)含针孔与鱼眼 RGB、光追距离与实例、深度、语义、实例、光流和 DVS。
- [其余 8 类](SENSOR_LIDAR_NAV_V2X_CN.md)为旋转、语义、HSS 点云，雷达、IMU、GNSS、CAM 和自定义 V2X。
- [13 配置 4 组](../tests/smoke_sensor_profiles.py) · [混采](../tests/smoke_multirate.py) · [参考](../tests/smoke_sensor_reference.py) · [核验](../core/verification/) · [集成](../tests/validate_sensor_recording.py)

## 本机结果

Linux RTX 4090 样本前缀 `raw_data/record_2026_1130_`。

| 后缀 | 证据 |
| --- | --- |
| `2250` | Town12 HardRainNight，20 Hz，一主五背景车，200 组 400 文件。`2249` 加载超时。 |
| `2253`、`_1`–`_3` | 15 类 97 条。鱼眼 19/30 <3 px，中位 1.15 px。每车收 13 CAM，175 静物回波全过。 |
| `2256` | [Town01_Opt 6 m](SENSOR_CAMERAS_CN.md)九路六帧。末三帧深度中位差 0.315 mm，道路 100%，HSS 每帧区内 2,044 点，高差 P95 <0.001 mm。 |
| `2304`、`_1`–`_3` | 时钟、光学轴、无线等待修正后过 15 类 97 条、117 测试。鱼眼中位 1.46 px，CAM 各 15 帧。 |
| `2335_1` | Town01_Opt Epic，64 spp，帧 1377991–1378090。100 对 PNG/PLY 同步，跨度 4.95 s，各 46,461–50,522 点。步进加写盘中位 131 ms，均 >50 ms。鱼眼 25/32 <3 px，中位 1.06 px。暂停 0.10 s 时钟不变。 |

[运动与亮度](CONTROLLED_MOTION_CN.md) · [色板、平面、遮挡、通信](CONTROLLED_TARGETS_CN.md)

## 未接入的 11 类

注册前验 CLI、离线解码、受控场景及反例。蓝图前缀 `sensor.`。

| 蓝图 | 拟验要求 |
| --- | --- |
| [camera.normals](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#normals-camera) | 原始 BGRA，平路 RGB 按 2v/255−1 解。中心 9×9 模长中位 1±0.03，竖直中位 >0.95。 |
| [camera.rgb_fisheye](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#fisheye-cameras) | 存原图标定。同位 Kannala–Brandt ≥12 对 <3 px，中位 <3 px。Low 纹理色异常，复查三原色。 |
| [camera.depth_fisheye](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#fisheye-cameras) | 原始 RGB24，中心平面比射线中位误差 ≤0.15 m，另查两离轴角、深度定义、投影和掩码。 |
| [camera.semantic_segmentation_fisheye](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#fisheye-cameras) | 原始标签比同位实例，路、车内部各 ≥99% 正确。 |
| [camera.instance_segmentation_fisheye](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#fisheye-cameras) | 同类两车异码，静止三帧稳定，各 ≥99% 纯度。验 G 低 B 高。 |
| [other.collision](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#collision-detector) | 隔离零事件，慢碰存双方 ID、帧及有限非零冲量 N·s。同帧双碰不得丢失。 |
| [other.lane_invasion](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#lane-invasion-detector) | 车道内零事件，越线 ≥1，全部标线匹配 OpenDRIVE。 |
| [other.obstacle](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#obstacle-detector) | 已知半径量程，目标正确，表面距差 ≤0.2 m。超距或空路零事件。 |
| [other.autoware_gnss](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#autoware-gnss-sensor) | 同位 GNSS 无噪三帧，地图差 ≤1e-6°、≤0.10 m。ROS 2 MGRS 另验。 |
| [other.vehicle_status](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#vehicle-status-sensor) | Python 仅帧、时间、位姿，验三帧。运动与控制查 `carla.Vehicle` 和 `vehicle_status.csv`。ROS 2 六报告另验。 |
| `other.rss` | wheel 缺 `RssSensor` 与 `RssResponse`，不可用。须先解码有效响应，再比空路和近距慢车逐帧约束。 |

## 本地复跑

独占服务串行运行。末条改路径离线复验。损坏报非零并标明帧、文件或传感器、原因。

```sh
.venv/bin/python -m unittest discover -s tests
.venv/bin/python tests/smoke_sensor_profiles.py --port 2000
.venv/bin/python tests/smoke_sensor_reference.py --port 2000
.venv/bin/python data_recorder.py --config config/examples/capture.yaml --port 2000
.venv/bin/python tests/validate_sensor_recording.py raw_data/record_YYYY_MMDD_HHMM --config config/examples/capture.yaml
```
