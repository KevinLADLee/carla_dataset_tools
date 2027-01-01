# CARLA 1.0 相机验收

[English version](SENSOR_CAMERAS.md)

按[发行版编码](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md)从实录复原 Python 回调，阈值由项目制定。

## 逐帧解码

`sensor_index.csv` 给出十位帧号 F、仿真秒和路径。[核对](../core/verification/cameras.py)蓝图、传感器 ID、尺寸、元数据、`camera_info.csv` 与 JSON。`IMREAD_UNCHANGED` 读 PNG 为 H×W×4 uint8 BGRA。针孔 `fx = fy = W / (2 tan(fov / 2))`，水平视场用弧度。

[full_sensors_test](../tests/smoke_sensor_profiles.py) 同位 DVS、RGB 须同分辨率、视场及内参，位姿矩阵逐元素差 ≤1e-5。DVS 用 `pose_axes: x_right_y_down_z_forward`。旧版缺标记与标定，仍可验事件，投影前须转换前左上车体系。

2026-12-14 Town03_Opt 帧 1586992–1586994 解出 597,466 事件。[DVS](#evidence-1) 与 [RGB](#evidence-2) 均为 1920×1080、焦距 960 px、主点 (960,540)，位姿、外参与时差均零。Town02_Opt 重放 42 回调，2,331,019 事件逐字节一致。

| `sensor.camera.` 后缀 | 文件与检查 |
| --- | --- |
| [rgb](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#rgb-camera) | 无损 `F.png`，验通道类型与数量。曝光与天气影响颜色。 |
| [depth](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#depth-camera) | `F.png` 24 位。米值 = `1000 × (R + 256 G + 65536 B) / 16777215`。任意字节序均落入 0–1000，另验已知字节和平面。 |
| [semantic_segmentation](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#semantic-segmentation-camera) | `raw/F.png` 存 R 标签，再用 `CityScapesPalette` 生成 `F.png`。由 `<name>_raw_file` 和 `<name>_file` 逐像素核对。 |
| [instance_segmentation](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#instance-segmentation-camera) | `F.png` 用 R 表类，uint16 键 `G + 256 × B`。跨段关联须另验。 |
| [optical_flow](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#optical-flow-camera) | `raw/F.npy` 存 H×W×2 float32 (u,v)，须有限且在 [−2,2]。当前像素[换算](../core/optical_flow.py)本帧减上帧为 `(u × W / 2, −v × H / 2)`，右下为正。`F.png` 每分量两字节，容差 `4/65535` 加舍入。 |
| [dvs](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#dvs-camera) | 每回调一份 `F.npy`。紧排 13 字节，uint16 x,y 不越界，int64 t 为仿真纳秒，布尔 pol 亮 1 暗 0。时间非负不减，除舍入外不晚于测量。空包零行，静止或首帧无回调不能排除丢包。 |
| [rt_lens](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#ray-traced-lens-camera) | `F.png`。验模型、畸变与标定来源。fx,cx 乘 W，fy,cy 乘 H，自动 fy 用像素 fx。按视场标定时保留视场。 |
| [rt_lens_distance](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#ray-traced-lens-distance-camera) | [无损](RT_DISTANCE_STORAGE_CN.md) `F.zst` 查原始摘要，兼容旧 `F.npy`。H×W float32 米制射线长，中心及离轴平面中位误差 ≤0.15 m。未命中 100000 m。 |
| [rt_lens_instance](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#ray-traced-lens-instance-camera) | `F.png` 同样编码类别和键，仅段内有效。天空 (11,65535)。两辆同类车键须不同且四帧稳定，各占内部 ≥99%。 |

[光追三路](RT_LENS_CN.md)共用标定与光学轴。[色表](../core/semantic_palette.py)按相机 R 和点云 ObjTag 映射[类别](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/LibCarla/source/carla/rpc/ObjectLabel.h) 0–29 与 [RGB](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/LibCarla/source/carla/image/CityScapesPalette.h)。Pedestrians 12 = (220,20,60)，Rock 29 = (180,130,70)。越界含查询通配符 Any 255 均拒绝。

[回归](../tests/test_semantic_palette.py)验 30 枚举、RGB 校验和、查看器与 BEV。重叠取最大权瓦片，同权按网格顺序。Town02_Opt 四块拼成 416×416，非法色从 4,147 降至 0。

## 受控场景

固定地图、位姿、曝光、天气、步长，存属性、分辨率、预热、帧号及参考区。静态项预热后连过三帧，与文件分验。

| 相机 | 门槛与反例 |
| --- | --- |
| RGB | 三原色漫反射板各取内部 20×20，目标通道中位须高出另两路 ≥20 级。换 R/B 须拒红蓝。 |
| 深度 | 正对 5、15 m 平面，中心 20×20 中位误差 ≤0.10 m。拒 R/B 互换。测零、满量程和混合字节。 |
| 语义 | 道路 (1)、汽车 (14) 去边 3 px，各 ≥100 像素且正确 ≥99%。改错一个预览色须拒。色表一致不能证明分类正确。 |
| 实例 | 两车各 ≥100 内点，≥99% 为类 14 且同键。两车同键须拒。 |
| 光流 | 静止高对比内部中位 <0.5 px。排首帧，横纵分别移 5–20 px，对照 ≥12 个无遮挡 RGB 匹配，矢量误差中位 <2 px。拒分量交换或反号。 |
| DVS | 固定阈值无噪，暗亮暗三轮，各窗依次须有 ON、OFF。极性反转须拒。分记静止事件、回调与无回调窗。 |
| [鱼眼](../tests/smoke_sensor_profiles.py) | `fisheye_hss` 与针孔同位姿拍静止无遮挡纹理。Kannala–Brandt 投影 ≥12 对误差 <3 px，总中位 <3 px。主点偏 20 px 须拒。 |

## 复跑

[编码测试](../tests/test_camera_acceptance.py)与含 `capture.yaml` 的实录复验。末两条独占 CARLA 服务。

```sh
.venv/bin/python -m unittest discover -s tests -p test_semantic_palette.py
```

```sh
.venv/bin/python -m unittest -v tests.test_camera_acceptance
.venv/bin/python tests/validate_sensor_recording.py /path/to/recording
.venv/bin/python tests/smoke_sensor_profiles.py --port 2000
.venv/bin/python tests/smoke_sensor_reference.py --port 2000
```

[路面测试](../tests/smoke_sensor_reference.py)在 Town01_Opt 出生点 1 查五条[射线](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/python_api.md#carla.World.cast_ray)。高 6 m 录九路六帧，末三帧中心 20×20 按深度和静态光流门槛，双掩码道路与主实例各 ≥99%。验点云高度与类别、GNSS [投影](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/python_api.md#carla.Map.transform_to_geolocation)和水平朝东 IMU。

- `raw_data/record_2026_1130_2256` 通过 54 条。3437785–3437787 深度误差 0.315 mm，道路及主实例 100%，光流零，三种点云高差 P95 均 0.000954 mm。下视 HSS（30°、32 线、0.25°）沿局部 +X 用半径 0.9 m 内 2,044/3,840 点。GNSS 水平差 0、垂直 <0.001 mm，重力差 <0.000001 m/s²，陀螺模 0 rad/s。仅衡量仿真一致性。
- 旧 `raw_data/record_2026_1130_2203` 及同名 `_1` 抽三帧，RGB、深度、实例、DVS、鱼眼通过。色板和量化 PNG 不能补语义与光流原始值。Town10HD_Opt 色板和平面通过。Low 漏画遮挡后首帧，[修正配置](CONTROLLED_TARGETS_CN.md)两次通过。[光流与 DVS](CONTROLLED_MOTION_CN.md) 通过 RGB 对照。

## 动态光流实录

Town02_Opt 出生点 25 俯视，640×480，步长 0.05 s。双机同步批移，分发曾误差约 10 px。左、右、下、上各四帧，每步约 10 px。仅选 RGB 内部往返误差 <0.5 px 的匹配。

2026-12-05 帧 514389–514411，七静帧中位零。16 动帧各 171–177 对（共 2,803），最差端点误差中位 0.6051 px。换轴 ≥13.66 px，反号 ≥19.32 px。见 `motion_flow_acceptance.json`、`motion_flow_tracks.csv`。

```sh
.venv/bin/python tests/smoke_motion_flow.py --port 2960 --output-root raw_data/flow_reference
.venv/bin/python tests/smoke_motion_flow.py --verify raw_data/flow_reference/record_YYYY_MMDD_HHMM
```

<a name="surround-view-and-ipm"></a>

## 环视鱼眼与地面 IPM 验收

- `surround_demo` 用 Tesla Model 3，六路间隔 60°，随车移动 180 帧。验 PNG、标定、位姿、绝对帧和主时钟（≤1 µs）。四角像素中心须在镜头域内。[视场 170°](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#ray-traced-lens-camera)，半角 85°，焦距 256 px。显式焦距配默认 90° 会重复外圈纹理。
- 车体系 z=0 投影 20×20 m，车头朝上、左侧朝左，4 cm/px。车身与盲区透明。按角度和边界加权，无效像素不计。3–8 m 环带覆盖 ≥98%、多路 ≥70%。高物有视差。
- 等距采 19 帧，独立同步俯视针孔深度距平面 ≤5 cm。双向归一化相关搜索 88 cm，分辨率 4 cm。首、中、末段各至少一帧 ≥12 对，达标帧位移中位均 ≤15 cm。各相邻缝及各机离轴 ≥60° 区域累计各 ≥3 对，同限。保留稀疏计数。

```sh
.venv/bin/python tests/validate_sensor_recording.py raw_data/record_YYYY_MMDD_HHMM
.venv/bin/python tests/validate_surround_recording.py raw_data/record_YYYY_MMDD_HHMM
```

`raw_data/record_2026_1202_0138`，`06c8b71`，RTX 4090 Epic，Town10HD_Opt 帧 710266–710445。行驶 40.53 m，1,080 时间戳吻合。覆盖 100%，多路 76.63%。俯视 649 对，17 帧达标（最差中位 8.94 cm），另两帧各九对。接缝 691 对中位 0–4 cm，离轴 121 对 4.0–5.7 cm。零即同像素。见 `surround_acceptance.json`、`preview.mp4`、`ipm/index.csv`。

## 本地验证资料

以下路径相对于采集机上的仓库根目录。实录数据和生成的报告未纳入 Git。

- <a name="evidence-1"></a>DVS 标定 — `raw_data/record_2026_1214_2348_1/ego_vehicle/camera_dvs/sensor_metadata.json`
- <a name="evidence-2"></a>RGB 标定 — `raw_data/record_2026_1214_2348_1/ego_vehicle/camera_rgb/sensor_metadata.json`
