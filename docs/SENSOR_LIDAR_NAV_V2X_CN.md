# CARLA 1.0 点云、雷达、惯导、定位与 V2X 验收

[English version](SENSOR_LIDAR_NAV_V2X.md)

八种格式见[发行版参考](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md)，以下容差适用于指定的项目测试。

## 离线检查

按世界帧号解码 `sensor_index.csv` 各项。点云、雷达文件名为十位帧号，须匹配位姿。IMU、GNSS、V2X 每采样帧一条，含零消息，仿真时差 ≤1 µs。数值须有限。

点云 PLY 用局部 float32 XYZ（米，前左上，原生 Y 取反）。点数须符合同帧索引，可空。两种强度点云无噪时上限为量程 + 0.02 m。

| 蓝图 | 存储与检查 |
| --- | --- |
| [sensor.lidar.ray_cast](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#lidar-sensor) | float32 强度 ∈ [0,1]，容差 1e-6。转速、发射率、遮挡与丢点影响点数。 |
| [sensor.lidar.hss_lidar](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#hybrid-solid-state-lidar-sensor) | 同为 XYZI，每步重扫前向扇区。核对 `sensor_metadata.json` 中量程、通道、`horizontal_resolution` 和视场。无噪时方位限于 ±半水平视场，俯仰限于上下视场，容差 0.01°。 |
| [sensor.lidar.ray_cast_semantic](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#semantic-lidar-sensor) | float32 `cos_angle` ∈ [−1,1]，容差 1e-6。须有元数据及 uint32 `obj_idx,obj_tag`。未注册对象 [ID](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Unreal/CarlaUnreal/Plugins/Carla/Source/Carla/Sensor/RayCastSemanticLidar.cpp#L223-L258) 可为 0，标签 0–29。仅历史单文件可读非负 int32 ID。 |
| [sensor.other.radar](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#radar-sensor) | CSV `x,y,z,depth,velocity,azimuth,altitude` 可仅表头。原生斜距 0 至量程 + 0.02 m，径向速度 m/s，两角分别限于 ±π、±π/2 rad。 |
| [sensor.other.imu](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#imu-sensor) | `imu_data.csv` 存原生局部加速度（m/s²）、角速度（rad/s）、罗盘 [0,2π] ±1e-6 rad。加速度无通用上限。 |
| [sensor.other.gnss](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#gnss-sensor) | `gnss_data.csv` 按 OpenDRIVE 存纬度 ±90°、经度 ±180°、海拔（米）。坐标可近零。 |

取原生方位 a、仰角 e、斜距 d，重算 XYZ 为 `(d cos(a) cos(e), −d sin(a) cos(e), d sin(e))`，绝对容差 1e-4 m，相对 1e-5。[径向速度](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Unreal/CarlaUnreal/Plugins/Carla/Source/Carla/Sensor/Radar.cpp#L197-L207)为 `dot(v_target − v_sensor, unit(sensor→target))`，接近为负。

## 无线观测

逐帧 JSON 存 `frame,timestamp,observation,message_count,messages`。保留各站功率、头与正文。核对协议、uint32 站号、条数和 `v2x_summary.csv` 或 `v2x_custom_summary.csv` 的功率均值、极值（容差 1e-5 dBm）。

- [sensor.other.v2x](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#cooperative-awareness-message) 由运动与时间触发。从 `CAMMessage.get()['Message']` 取 Header 和 Message。查 CAM 标识、16 位生成时差及 Basic Container 内站型和经纬度编码（1e-7°）。
- [sensor.other.v2x_custom](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#custom-v2x-message) 用 `Sensor.send(CustomV2XBytes)`。标识 CUSTOM，解码 ≤100 字节。用无损 UTF-8，否则标 `encoding=base64`。

`callback` 与 `no_callback_before_save` 均可零消息。后者落盘前最多等 100 ms 墙钟时间，S1 计入耗时。缓存未来事件，跳过预热和未采样步。后续保存发现已发布帧迟到事件则报错并保留部分结果。文件不能证明静默或推断末次保存后的迟报。

## 受控测试

同步定步，归档参数、地图、出生点和独立测量。以受击表面为准，结构通过不代表物理精度。

| 传感器 | 通过条件 |
| --- | --- |
| 旋转与 HSS | 静止无噪无丢点，10 帧均命中平面内部，垂距 p95 ≤0.10 m。转速同仿真 FPS，+Y 落盘为负。HSS 前视 120°，核对离轴方向，后靶零命中，注入后点须拒绝。 |
| 语义 | 裁出 10–20 m 轿车，内部须命中且 ID 匹配、标签 14，路面至少一点标签 1。 |
| 雷达 | 无额外交通时用 `verify_static_radar(rig_directory, sensor_name)` 从连续位姿预测静物径向速度。绝对值 ≥0.005 m/s 的回波至少 10 个。该子集及全集各 ≥95% 误差 ≤0.002 m/s。 |
| 固定雷达 | 20 帧至少命中静靶一次，距差 ≤0.25 m，速率 ≤0.10 m/s。接近与远离各命中，速差 ≤0.25 m/s。空天帧另计。 |
| IMU | 零噪零偏，水平静稳 20 帧，各轴距 (0,0,9.81) ≤0.30 m/s²，角速度模 ≤0.03 rad/s。朝北（−Y，0）、东（+X，π/2）罗盘圆周误差 ≤0.02 rad。 |
| GNSS | 零噪零偏，两个静点及 20 个行驶帧用传感器位置调 `map.transform_to_geolocation`，经纬误差各 ≤1e-6°，高度 ≤0.02 m。在坡地或高支架复测。 |
| CAM | Town02_Opt 出生点 60/76，`fixed_rate=true`，`filter_distance=500` m，20 × 0.1 s。各站至少解码对方一次，查 ID、功率与 Basic Container。单接收端分别统计两类空观测。 |
| 自定义 | 20 帧内两站分别发送文本及含 `0xff,0x00` 的二进制负载，均须逐字节收到。接收可晚于发送。 |

## 复现与证据

在仓库根目录运行离线测试。

```sh
uv run -m unittest tests.test_nonvisual_acceptance tests.test_carla1_sensors
```

如需实录，准备光追显卡和空闲端口 3700–3703。以下命令自动启停服务，录制一秒，核对[配置](../tests/fixtures/all_sensors.yaml)并离线复验所有传感器。已有可信实录时，可按[用户指南](USER_GUIDE_CN.md#全传感器测试)直接复验。

```sh
bash docs/examples/sensors.sh all
```

解析样本共用前缀 `raw_data/record_2026_1130_`。回归含跨帧、多发方、空雷达、重复摘要、非法标签和高位 ID。

- `2203`、`2203_1`、`2203_2` 中非无线各三次。HSS 23,524–23,773 点，旋转 65,115–65,438 点，雷达 101–118 回波。两车和路侧站共九次自定义观测，每次收到另两站。
- `2302_2` 因迟报中断。`2253_3` 中 12244、12245 各 20 次观测，13 条对方 CAM 通过，7 帧保存时无回调。`2253`、`2253_1`、`2253_2` 另有 27 条通过，含无符号 ID。`2250` 通过 200 帧旋转点云。
- [雷达](CONTROLLED_MOTION_CN.md) `2253_1` 帧 2453765–2453766 共 97+78 回波全过（112 达阈值），p95 误差 0.000019/0.000007 m/s。固定雷达三组各 20 帧 400 回波，静距最大误差 0.1241 m，速差均 <0.000001 m/s。
- [Town10HD_Opt](CONTROLLED_TARGETS_CN.md) 等高 WINNER 阈值 35 m，两种消息在 34 m 双向可达，36 m 连续 24 帧为零，退回 34 m 恢复。阈值升至 37 m 后在 36 m 各收 14 条 CAM 和 24 条自定义消息，四路后续回调已核实。
