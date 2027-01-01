# CARLA 1.0 点云、雷达、惯导、定位与通信验收

[English version](SENSOR_LIDAR_NAV_V2X.md)

本页覆盖项目目前注册的 8 类非图像蓝图。官方语义固定到本地 1.0 Linux 发行包 `VERSION` 的提交 `3ea166118d2c3c094b13b15c5b7a66a9a279998d`。以下阈值属于本项目，适用于表中指定的噪声和场景条件。[CARLA 1.0 传感器参考](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md)

## 每次录制的离线门槛

通过父智能体 `sensor_index.csv` 的绝对 CARLA 帧号定位数据。每个索引引用都必须可解码，时间为 episode 起点后的仿真秒。IMU、GNSS 和 V2X 的数据时间与该行索引的绝对差最多 `1e-6 s`。点云与雷达按十位补零的绝对帧号命名并关联同帧位姿。接收器的事件允许稀疏。对每个已采帧形成接收观测，供离线区分数据缺件与零个报文。

| 蓝图与官方依据 | 本项目存储 | 自动通过条件与可检测的错误 |
| --- | --- | --- |
| `sensor.lidar.ray_cast`，每个返回点为传感器局部 `XYZ` 米和强度。转速、发射速率、遮挡和丢点配置共同决定每帧返回数。[旋转 LiDAR](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#lidar-sensor) | 每帧 PLY，`x,y,z,intensity` 均为 float32。落盘时对 native Y 取反，轴向为前、左、上。 | 顶点数等于索引，四列均有限，强度在 `[0,1]` 内，容差 `1e-6`。无测距噪声时距离最多 `range + 0.02 m`。少点、强度丢失、NaN 或错误列型失败。无回波场景允许空云。 |
| `sensor.lidar.hss_lidar`，每步重扫以车载传感器前轴为中心的固定扇区，水平采样由 `horizontal_resolution` 控制。[混合固态 LiDAR](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#hybrid-solid-state-lidar-sensor) | `LidarMeasurement` 同样落盘为 `XYZI` PLY。`sensor_metadata.json` 记录生效的量程、通道、水平分辨率与视场。 | 同旋转 LiDAR。无测距噪声时，水平角绝对值最多 `horizontal_fov/2 + 0.01°`，俯仰角在 `[lower_fov − 0.01°, upper_fov + 0.01°]` 内。对 120° 前视配置，插入后方点须失败。 |
| `sensor.lidar.ray_cast_semantic`，每点含 `XYZ`、入射角余弦、对象 ID、语义类 ID。无已注册 CARLA actor 的命中可得到对象 ID 0。[语义 LiDAR](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#semantic-lidar-sensor) · [服务端 ID 写入](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Unreal/CarlaUnreal/Plugins/Carla/Source/Carla/Sensor/RayCastSemanticLidar.cpp#L223-L258) | 每帧 PLY，`x,y,z,cos_angle` 为 float32，`obj_idx,obj_tag` 为 uint32，Y 取反。 | 点数等于索引，四个浮点字段有限，余弦在 `[-1,1]` 内，容差 `1e-6`。发行包中的语义标签为 0 至 29。非法标签或把高位 ID 写成负数须失败。较早的本项目 1.0 样本曾缺少元数据并把 ID 写为 int32，单文件检查可读取非负历史值。本次新录制需完整元数据和无符号 ID。 |
| `sensor.other.radar`，每检测的 native 顺序为速度、方位、仰角、斜距，单位分别为 m/s、rad、rad、m。[雷达输出](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#radar-sensor) | 每帧 CSV，`x,y,z,depth,velocity,azimuth,altitude`。极坐标和相对径向速度保留 native 值。 | 允许仅有七列表头。每个值有限，深度在 `[0, range + 0.02 m]`，方位角绝对值最多 π，仰角绝对值最多 π/2。由极坐标重建局部前、左、上坐标，绝对容差 `1e-4 m`、相对容差 `1e-5`。改错 Y 符号或把角度当成度数须失败。 |
| `sensor.other.imu`，传感器局部加速度 m/s²、角速度 rad/s、罗盘 rad。UE 北向为世界 `−Y`，东向为 `+X`。[IMU](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#imu-sensor) | `imu_data.csv`，保留 native `acc_x/y/z, gyro_x/y/z, compass`，各行含 `frame,timestamp`。 | 每个索引帧唯一匹配，七字段为有限数，罗盘在 `[0,2π]` 内，容差 `1e-6 rad`。以度写入 90、错帧或重复行须失败。普通行驶不设通用加速度上限。 |
| `sensor.other.gnss`，按地图 OpenDRIVE 地理参考输出经纬度（度）和海拔（米），可以配置经纬高偏置与噪声。[GNSS](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#gnss-sensor) | `gnss_data.csv`，`frame,timestamp,latitude,longitude,altitude`。 | 每个索引帧唯一匹配，三值有限，纬度绝对值最多 90°，经度绝对值最多 180°。单位误写为地图坐标、错时或 NaN 可用地理范围、关联与定标场景识别。接近零的经纬度在部分地图是有效值。 |
| `sensor.other.v2x`，`CAMEvent` 包含零个或多个 `CAMMessage`。发包受位置、速度、航向变化和时间控制。经纬度编码单位为 `1e-7°`，接收功率为 dBm。[CAM 报文和触发条件](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#cooperative-awareness-message) | 每帧 JSON，存 `frame,timestamp,observation,message_count,messages`。`messages[]` 含 `power,header,message`，后二者来自 `CAMMessage.get()['Message']` 内的 `Header` 和 `Message`。`v2x_summary.csv` 存每帧条数及功率统计。 | header 含 `Message ID=CAM`、协议版本、uint32 站号。消息含 16 位 `Generation Delta Time`、`CAM Parameters/Basic Container` 以及站型和符合编码范围的位置。数量和功率均值/最小/最大值与汇总逐一核对，绝对功率容差 `1e-5 dBm`。空 header、错帧或把整层包装当作消息正文须失败。 |
| `sensor.other.v2x_custom`，由 `Sensor.send(CustomV2XBytes)` 显式发送，接收侧 `CustomV2XEvent` 返回字节负载及功率。[自定义 V2X](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#custom-v2x-message) | 每帧 JSON 和 `v2x_custom_summary.csv`。UTF-8 可无损解码的字节写为文本，其余字节写 base64 并标记 `encoding=base64`。 | `Message ID=CUSTOM`、可解码负载、字节数最多 100（本地 1.0 wheel 的 `max_data_size()`）。同帧保留所有发方记录，并检查功率、站号与摘要。错误 base64、错误摘要和越界负载须失败。 |

雷达原始速度按 `dot(v_target − v_sensor, unit(sensor→target))` 计算，目标接近时为负。项目的雷达笛卡尔坐标为 `x=d cos(a) cos(e)`、`y=−d sin(a) cos(e)`、`z=d sin(e)`，其中 `a`、`e` 是保留的原始方位角与仰角。[CARLA 1.0 径向速度实现](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Unreal/CarlaUnreal/Plugins/Carla/Source/Carla/Sensor/Radar.cpp#L197-L207)

## 受控场景的验收标准

以下为场景测试目标。使用同步固定时步，将参数、地图、出生点及对照观测随运行归档。点云和雷达均以目标**受击表面**作为几何参考。普通道路录制的结构检查不能给出这些物理误差的结论。

| 传感器 | 场景与通过门槛 |
| --- | --- |
| 旋转 LiDAR | 静止传感器面向已知平面，零测距噪声、关闭丢点。设置转速与仿真 FPS 相同，采 10 帧，每帧在平面内侧 ROI 至少一个命中。到平面的垂距 95 分位 ≤0.10 m。用表面位于 CARLA `+Y` 的独立靶点验证落盘均值 Y 为负。 |
| 混合固态 LiDAR | 固定前向扇区 120°，保持静止，关闭噪声、丢点，前方有已知平面、后方有独立靶。10 帧均有前方靶点，前靶垂距 95 分位 ≤0.10 m，后靶命中为 0。用已知离轴点验证左右方向与扇区中心。 |
| 语义 LiDAR | 在 10–20 m 处放置一辆有独立 actor ID 的普通轿车，同时保留可见路面。用几何边界裁切目标内部命中，至少 1 点，目标内 `obj_idx` 与该车 ID 相同，`obj_tag=14`。路面至少 1 点 `obj_tag=1`。 |
| 雷达 | 对未生成额外交通车辆的短录制，运行 `verify_static_radar(rig_directory, sensor_name)`。要求连续世界 tick，以位姿差计算雷达运动，至少 10 个静态回波的视线投影速度绝对值 ≥0.005 m/s。所有回波及这些有辨别力的回波中，各至少 95% 与预计径向速度相差 ≤0.002 m/s。另作固定靶测距和运动靶实验，静止雷达与静止靶 20 帧内至少 1 个靶 ROI 回波，表面斜距误差 ≤0.25 m，速度绝对值 ≤0.10 m/s。运动靶分别沿视线接近、远离，各至少 1 个靶回波，速度投影误差 ≤0.25 m/s。朝无人天空的零回波帧另计。 |
| IMU | 水平、无加速度及角速度噪声和偏置的静止车，悬架稳定后测 20 帧。加速度各轴与 `(0,0,9.81)` 的偏差 ≤0.30 m/s²，角速度模 ≤0.03 rad/s。分别朝世界 `−Y`、`+X`，罗盘与 0、π/2 的圆周误差 ≤0.02 rad。 |
| GNSS | 零噪声、零偏置。选择分离的两个静止位置，另取 20 个行驶帧，逐帧将**传感器位姿**的世界坐标传给当前 `map.transform_to_geolocation`。经纬误差各 ≤`1e-6°`，高度误差 ≤0.02 m。在坡地或非零安装高度复测，可识别误用了车体原点。 |
| V2X CAM | Town02_Opt 的两辆车，出生点 60、76，同类无线设备在接收范围内。调试样本设 `fixed_rate=true`，`filter_distance=500 m`，时步 0.1 s，采 20 帧。两侧各至少收到 1 个来自对车的 `CAM`。用当次已知站号确认发送方，读取实际 `Basic Container` 和功率。另以单接收端记录零消息样本，分别统计显式空回调及保存时无回调的帧数。 |
| 自定义 V2X | 两个可识别发送站分别在范围内向接收站发送约定文本与含 `0xff,0x00` 的二进制负载。运行 20 帧，每个发送站至少 1 条成功接收，解码负载逐字节一致。无发送时允许零消息；不要求接收帧号等于调用 `send()` 的帧号。 |

`observation=callback` 表示已处理该帧回调。`no_callback_before_save` 表示落盘时队列中尚无该帧回调。两种情况均可有零条消息。未来帧回调保留到目标帧；已发布帧的回调在后续保存时被发现会报错。预热帧和按 `frame_step` 跳过的帧不参与写入。最后一帧保存之后的迟到回调无法由本次文件验证推断，单端零消息样本不能证明物理信道静默。计入正例的条件是实际收到并解码至少一个报文。

## 复现与已核对的证据

```sh
.venv/bin/python -m unittest tests.test_nonvisual_acceptance tests.test_carla1_sensors
.venv/bin/python tests/validate_sensor_recording.py /path/to/recording --config /path/to/recorded-capture.yaml
```

在本工作区已有的 CARLA 1.0 样本中，按帧载入了 3 次混合固态观测（每帧 23,524 至 23,773 点）、3 次旋转点云观测（65,115 至 65,438 点）、3 次语义点云、3 次雷达（101 至 118 个回波）、各 3 次 IMU 和 GNSS。两车加 RSU 的自定义 V2X 另有 9 次观测，每帧每站收到来自另外两站的两条消息。对应目录为 `raw_data/record_2026_1130_2203`、`..._2203_1`、`..._2203_2`。这组短录制用于检验解析器。固定几何、速度对照、跨地图和长时运行分别验收。

CARLA 的无线消息回调可以晚于同步 tick 的返回。本机双车复跑曾出现一次已写静默记录才收到报文的情况，输出以 partial 状态保存在 `raw_data/record_2026_1130_2302_2`。接收端现对尚无报文的帧最多等待 100 ms 墙钟时间，然后写 `no_callback_before_save`。遇到已经发布的帧还有迟到报文时仍报告错误并保留部分结果。该等待会影响稀疏无线场景的墙钟吞吐，应纳入 S1 压测。

在新写入器生成的 `raw_data/record_2026_1130_2253_3` 中，两辆车各有 20 条 CAM 观测。按双方 `vehicle_metadata.json` 的 `carla_actor_id` 核对发送者，车辆 12244 收到 13 条站号为 12245 的报文，车辆 12245 收到 13 条站号为 12244 的报文。两端各有 7 帧保存时尚无回调。26 条实收报文均通过协议、站号、经纬度编码、接收功率与汇总复核。`..._2253`、`..._2253_1`、`..._2253_2` 另有 27 条其余七类观测通过检查，含新语义元数据和无符号 ID。`..._2250` 的另一次 200 帧旋转 LiDAR 录制也通过了解码。

在 `..._2253_1`（`other_vehicles.count=0`，地图自带的静态物体仍在场）中，对雷达连续位姿按仿真时差求速度，在同一坐标系代入静止物体的径向速度 `−dot(v_sensor, direction)`。帧 2453765、2453766 分别有 97、78 个回波，实测速度的符号分别为 97/97、78/78 一致，绝对误差 95 分位分别为 0.000019、0.000007 m/s。自动门槛统计 175 个回波，其中 112 个达到投影速度门槛，175 个都在容差内。另以固定雷达录制静止、接近、远离的单车靶，各 20 帧、各 400 个回波。静止表面斜距最大误差 0.1241 m，全部靶回波的径向速度最大误差小于 0.000001 m/s。[实录与复跑](CONTROLLED_MOTION_CN.md)

在 Town10HD_Opt 的同高双站实验中，WINNER 模型将原生阈值设为 35 m。34 m 两端均收到对方的 CAM 和自定义负载，36 m 连续 24 帧均为零，返回 34 m 后恢复双向收包。单独将阈值提高到 37 m，同一 36 m 位置两端各收到 14 条 CAM 和 24 条自定义消息。四个接收流的后续原生回调均已验证。[逐帧收发与阈值对照](CONTROLLED_TARGETS_CN.md)

自动回归覆盖跨帧事件、同帧多个发送端、空雷达、汇总表重复帧、点云标签越界及 uint32 高位对象 ID。
