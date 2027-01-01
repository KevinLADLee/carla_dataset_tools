# CARLA 1.0 光追镜头联合采集

[English version](RT_LENS.md)

## 实录前的验收标准

Town10HD_Opt 独立两次行驶，带交通，ClearNoon，种子 17，Epic 离屏阻塞回读。各 20 Hz 连录 60 步。A 用六路 640×480 Kannala–Brandt RGB 和 HSS，B 各机位加距离与实例。

- 退出 0、清单完整，解码 420/1,140 条。世界、车辆、索引、位姿与文件帧序一致，无缺失、重复，时差 ≤1 µs。逐帧各机位尺寸、内参与畸变一致，平移差 ≤1 mm，旋转元素差 ≤0.0001。
- B 逐帧各机位天空一致率 ≥99.9%，类别边界至 RGB 边缘中位距 ≤3 px。前视 HSS 每帧 ≥100 点，中位绝对误差 ≤0.15 m。报告邻视角与成本，不限速度，保留失败证据。

## 配置和数据读取

可单挂。按[六机位示例](../config/examples/town10hd_rt_lens.yaml)共用标定和安装位姿，实机核对[属性](../config/sensor_attributes_1_0.json)。像素从左上起，光轴系右下前。fx,cx 乘宽，fy,cy 乘高，自动 fy 使用以像素计的 fx。保留 FOV 标定来源。

| 蓝图 | 存储与解码 |
| --- | --- |
| `sensor.camera.rt_lens` | BGRA8 PNG → uint8 RGB。64 spp、降噪、AutomotiveHDR。 |
| `sensor.camera.rt_lens_distance` | [ZST](RT_DISTANCE_STORAGE_CN.md) 或旧 NPY → H×W float32。[射线长度](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#ray-traced-lens-distance-camera)单位米，未命中 100000。按 `valid` 筛选，用光心加单位射线乘距离，勿作前向 Z。 |
| `sensor.camera.rt_lens_instance` | BGRA8 PNG → uint8 类别 R 和 uint16 [实例](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#ray-traced-lens-instance-camera) B×256+G。键仅段内有效，区别于主体 ID。天空 (11,65535)。 |

几何用 1 spp，禁降噪和 RGB 后处理。向[读取器](../core/rt_lens.py)指定名称，核对标定、位姿、文件和时间。跨机位共用 `frame_groups()`。伪彩仅供预览。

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

## 复跑

按[环境说明](../AGENTS.md)准备新目录和连续四端口，串行启服。仅录 19 路并预览时，`RUN` 填录制路径。

```sh
.venv/bin/python data_recorder.py --config config/examples/town10hd_rt_lens.yaml --launch-server
.venv/bin/python tools/preview_recording.py "$RUN" --primary distance_front --secondary instance_front
```

[对照](../tests/smoke_rt_lens.py)可分 `--stage capture` 和 `--stage audit`，同版同配置复验可信归档，查请求哈希、清单、帧与 `verified.json`。[静态测试](../tests/smoke_rt_reference.py)复用正式写入器。另见[全传感器](SENSOR_ACCEPTANCE_CN.md#全传感器一秒回归)。

```sh
set -e
py=.venv/bin/python
out="raw_data/rt-lens-$(date +%Y%m%d-%H%M%S)"
"$py" tests/smoke_rt_lens.py "$out" --port 3710
"$py" tests/smoke_rt_reference.py "$out/reference" --port 3720
"$py" tests/smoke_all_sensors.py --port 3710 --output "$out/all"
```

## Town10HD 结果

2026-12-22 RTX 4090 [像素检查](../tests/validate_rt_lens.py)，`2cc5756`。[标准](#evidence-1) · [校验和](#evidence-2)

- A 8615–8674、B 9258–9317 全过，时差 0 µs，同步序自车位置相同。360 组三路外参差及天空冲突均 0（天空 1,457,611/110,592,000 像素）。10,621,868 个边界点中 91.68% 距 Canny 边缘 ≤3 px，最差中位 1 px，受纹理阴影影响。
- 每 4 px 按像素中心从前、左前、左后、后、右后、右前循环重投影。重叠区同实例 1,873,935 点，最差中位 5.63 mm，P95 9.17 cm，仅验证重叠面。

[报告](#evidence-3) · [像素](#evidence-4) · [9288 帧](#evidence-5) · [预览](#evidence-6)

### HSS 与相机视点差异

用实测位姿转入前视光轴系，重算光心距离。完整 3×3 同类同实例，无空值，极差 ≤max(0.20 m, 中心距离 6%)。默认取最近像素，不按误差剔除异常点。

| 子集 | 点数 | 每帧最少 | 最差中位 | 最差 P95 | 15 cm 内 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 内部 | 1,727,901 | 27,228 | 6.76 cm | 15.87 m | 65.57% |
| 每像素最近回波 | 1,208,838 | 19,265 | 4.30 cm | 10.44 m | 70.35% |
| 道路 | 237,762 | 2,698 | 6.30 cm | 13.75 cm | 98.16% |
| 道路双线性 | 237,762 | 2,698 | 1.02 mm | 2.55 mm | 99.98% |

全帧通过，总中位 4.56 cm，P95 10.08 m。两光心相隔 2.49 m。在 HSS 比相机远 >1 m 的车辆样本中，92,015/92,082 条相机射线先穿[世界包围框](#evidence-7)，仅提示可能遮挡。在 HSS 比相机近 >1 m 的样本中，181,680/194,287 落在建筑上。材质与碰撞面须另验。稠密标注宜用同位几何，保留 HSS 原始值。

### 物理参考

[50–53 帧](#evidence-8)用 `world.cast_ray` 核验 5 m 平面 9×9 区。中心、15.30°、24.37° 预测 5.000、5.184、5.489 m，最差中位误差 0.0012 mm，仅反映模拟计算。两车 9×9 全程键 1627/1710（主体 50/51），20×20 天空区域所有像素均符合两种未命中编码。

### 成本

历史 3 秒 NPY 数据，现用 [ZST](RT_DISTANCE_STORAGE_CN.md) 的 B 约 498 MB。[A](#evidence-9) · [B](#evidence-10)

| 指标 | A | B |
| --- | ---: | ---: |
| 冷启动全程 s | 114.85 | 120.19 |
| 步进中位/P95 ms | 22 / 24 | 22 / 24 |
| 等待写盘 ms | 1,060.14 / 1,116.11 | 1,122.46 / 1,184.52 |
| 合计 ms | 1,082.90 / 1,137.56 | 1,144.39 / 1,209.04 |
| 帧/秒 | 0.905 | 0.854 |
| 显存中位/峰值 MiB | 14,164 / 14,338 | 16,126 / 16,154 |
| 含启动峰值 MiB | 18,464 | 20,371 |
| 占盘 MB / 仿真每小时 GB | 298.67 / 358.4 | 746.59 / 895.9 |

含回读写盘，中位 +5.68%，吞吐 −5.64%。帧 1–59 每 0.5 s 采整卡显存。距离 442.48 MB（原始 530.84 GB/h），实例 22.70 MB，RGB 214.78/195.17 MB。

### 自动化回归

[短测](../tests/fixtures/all_sensors.yaml)焦距 256 px，主点 (320,240)，视场 170°。[Town02_Opt](#evidence-11) 10079–10098 与[复验](#evidence-12)一致，17 类 20 路 400 条，6,144,000 像素，时差、位姿差和天空冲突均零。`--verify-only` 查当前配置哈希，旧版用 `tools/verify_recording.py` 加归档配置。

[拒绝](#evidence-13) float64、NaN、错帧、天空冲突、偏移 3 mm、主点及实例元数据错误。492 文件未变。[432 项单测](#evidence-14)通过。[多配置测试](../tests/smoke_sensor_profiles.py)覆盖 13 份配置、四张地图、106 条观测，鱼眼与针孔重投影误差中位 1.45 px。[日志](#evidence-15) · [15 类 360 条](#evidence-16)

## 本地验证资料

路径相对 `raw_data/audits/rt_lens_20261222/`，不入 Git。

- <a name="evidence-1"></a>实录前标准 — `criteria.md`
- <a name="evidence-2"></a>输入校验和 — `final.sha256`
- <a name="evidence-3"></a>两段报告 — `comparison/report.json`
- <a name="evidence-4"></a>逐帧逐机位指标 — `comparison/triplets/pixels.json`
- <a name="evidence-5"></a>第 9288 帧六机位对照 — `triplets.png`
- <a name="evidence-6"></a>距离和实例预览 — `preview.mp4`
- <a name="evidence-7"></a>按目标标签与世界包围框复核 — `diagnose/town10hd.json`
- <a name="evidence-8"></a>固定支架结果 — `reference/result.json`
- <a name="evidence-9"></a>A 计时 — `comparison/baseline/metrics.json`
- <a name="evidence-10"></a>B 计时 — `comparison/triplets/metrics.json`
- <a name="evidence-11"></a>Town02_Opt 一秒实录 — `all/report.json`
- <a name="evidence-12"></a>离线复验 — `all/replay.json`
- <a name="evidence-13"></a>七个反例 — `controls.json`
- <a name="evidence-14"></a>全量单元测试 — `final_unit.log`
- <a name="evidence-15"></a>实录日志 — `profiles.log`
- <a name="evidence-16"></a>此前 15 类、360 条观测离线复验 — `replay15.json`
