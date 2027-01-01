# 匿名主体与动态传感器实录验收

[English version](CONTROLLED_MOTION.md)

用 CARLA 1.0 配套客户端与服务端，以同步固定步长录制。保存生效配置、世界帧、仿真时间、独立参考及逐帧测量。下列标准在本轮采集前确定。

| 项目 | 通过条件 |
| --- | --- |
| 默认配置清单 | 用正常录制入口保持 `default` 的主体、传感器、地图和采样配置，将录制缩为三帧。仅以运行目录和 `dataset_info.json` 为入口，通过登记的主体、传感器及索引找到 6 个不同主体、7 路不同观测流。连续三帧共解码 21 条观测，逐路验证类型、载荷、位姿、同帧关联与时间戳（≤1 µs）。同名传感器不能覆盖其他主体。 |
| 动态光流 | 固定高对比纹理参照，保留静止段和两个方向的单轴相对运动。静止内部 ROI 的中位位移模 <0.5 px。横向、纵向各用至少 12 个非遮挡内部 RGB 特征，参考位移 5–20 px。逐帧比较原始光流与 RGB 对应点位移，运动帧中位向量误差 <2 px；交换分量、翻转方向的负例必须失败。 |
| DVS 明暗切换 | 固定机位、曝光和阈值，关闭正负阈值噪声。在同一 ROI 内重复三次暗→亮→暗。独立 RGB 验证刺激方向，每次亮窗须有 ON 事件，每次暗窗须有 OFF 事件。保留事件原生像素、纳秒时间、极性，以及每个静止帧的回调状态。逐个报告六次刺激的两种极性计数，反转极性必须使判定失败。 |
| 运动目标雷达 | 固定雷达，保留车辆身份、实际速度和位姿。车辆分别沿视线接近、远离，各段至少一个可确认属于靶车的回波，逐帧报告靶回波数和实测、参考径向速度。按 CARLA 1.0 原生速度符号与每个回波的视线方向比较，靶回波速度投影误差 ≤0.25 m/s，翻转速度符号必须失败。 |

光流、DVS 和雷达的原始格式、坐标与独立对照方法见[相机验收](SENSOR_CAMERAS_CN.md)和[雷达验收](SENSOR_LIDAR_NAV_V2X_CN.md)。

## 2026-12-05 实录结果

本次使用 CARLA 1.0 服务端和配套 Python wheel。每项实录均从本地原始文件离线复算。下列链接相对于本机仓库，原始数据由 Git 忽略。

| 实录 | 逐项核对结果 |
| --- | --- |
| 默认配置，Town02_Opt，68801–68803 | 保留默认的五辆采集车、一个路侧单元和 63 辆背景车，63 辆全部生成。读取器只接收运行目录，以清单和索引找到六路 RGB 和一路旋转 LiDAR。18 张 PNG 和 3 份非空 PLY 均成功解码，21 条观测的位姿与世界帧最大时间差为 0。修复前的缺项清单回放时仍能检出错误。[逐条文件清单](#evidence-1) |
| 动态光流，Town02_Opt，514389–514411 | 静止 7 帧的 ROI 位移中位数均为 0 px。向左、右、下、上各 4 帧，共 2,803 对独立 RGB 特征，每帧 171–177 对。逐帧中位端点误差最大 0.6051 px。交换分量和整体反号各使 16/16 个运动帧失败。原始浮点场转成右、下为正的像素位移使用 `(u × W / 2, −v × H / 2)`。[逐帧误差](#evidence-2) |
| DVS，Town02_Opt，41–82 | 固定机位看向 OpenDRIVE 465 号灯，同位姿 RGB 独立测量中间灯面的亮度。42 帧均收到原生 DVS 回调。6 个切换窗及其首帧的主要极性均与 RGB 方向一致。在临时副本反转 42 个原始事件包的极性，RGB 检查仍全部通过，6 个窗口的极性检查全部失败。[逐帧计数](#evidence-3) · [反转对照](#evidence-4) |
| 运动目标雷达，Town10HD_Opt，275463–275522 | 固定雷达，单辆靶车关闭重力，在高于路面的水平路径上静止、以 4 m/s 接近、以 4 m/s 远离，各 20 帧。每个波束用世界射线和靶车包围盒独立确认归属，再用同帧靶车速度计算视线投影。各段各有 400 个靶回波，全部通过。最大径向速度误差 2.40 × 10⁻⁷ m/s，最大静止斜距误差 0.1241 m。运动段 800 个回波反号后均超差。另把一条回波反号或将一帧位姿错开一个 tick，均检出。[逐回波对照](#evidence-5) · [单点负例](#evidence-6) |

### DVS 六次切换

每次切换保持 6 帧，步长 0.05 s。下表的亮度是固定 ROI 的灰度第 95 百分位，取切换前一帧和窗口末帧。即使关闭阈值噪声，开始的 6 个静止暗帧在同一 ROI 中仍有 40,581 个事件。两种极性计数均保留，用主要极性与独立 RGB 比较。[完整窗口报告](#evidence-7)

| 世界帧 | 刺激 | RGB 灰度 | 窗口 ON / OFF | 首帧 ON / OFF |
| --- | --- | --- | --- | --- |
| 47–52 | 亮 | 114 → 255 | 24,237 / 18,084 | 14,942 / 7,029 |
| 53–58 | 暗 | 255 → 113 | 24,340 / 31,841 | 6,831 / 14,283 |
| 59–64 | 亮 | 113 → 255 | 25,194 / 17,783 | 15,825 / 6,708 |
| 65–70 | 暗 | 255 → 112 | 25,337 / 31,382 | 7,438 / 14,425 |
| 71–76 | 亮 | 112 → 255 | 24,314 / 18,104 | 14,840 / 6,798 |
| 77–82 | 暗 | 255 → 113 | 24,999 / 31,465 | 6,840 / 14,545 |

## 复跑

从仓库根目录使用配套虚拟环境。实录脚本使用独立 CARLA 服务。单卡显存有限时可顺序运行，各项输出使用新目录。DVS 和雷达实验由 Python API 控制刺激，并使用项目的传感器写入器。雷达使用服务当前的空场景，以下命令在该项录制前加载本次使用的 Town10HD_Opt。

```sh
.venv/bin/python -c "from pathlib import Path; import yaml; p = yaml.safe_load(Path('config/profiles/default.yaml').read_text()); p['recording']['frame_total'] = 3; Path('raw_data/default-three.yaml').write_text(yaml.safe_dump(p, sort_keys=False))"
.venv/bin/python data_recorder.py --port 2000 --config raw_data/default-three.yaml --output-root raw_data/default-three
.venv/bin/python tests/smoke_motion_flow.py --port 2000 --output-root raw_data/controlled-flow
.venv/bin/python tests/smoke_dvs_stimulus.py raw_data/controlled-dvs --port 2000
.venv/bin/python -c "import carla; c = carla.Client('127.0.0.1', 2000); c.set_timeout(90); c.load_world('Town10HD_Opt')"
.venv/bin/python tests/smoke_moving_radar.py raw_data/controlled-radar --port 2000 --record
```

复核本次实录只需要落盘数据和虚拟环境。

```sh
audit=raw_data/audits/manifest-motion-qh0clu
.venv/bin/python tests/smoke_default_manifest.py "$audit/manifest/recordings/record_2026_1205_2245"
.venv/bin/python tests/smoke_motion_flow.py --verify "$audit/flow/record_2026_1205_2244"
.venv/bin/python tests/smoke_dvs_stimulus.py "$audit/dvs/record02" --check-only
.venv/bin/python tests/smoke_moving_radar.py "$audit/radar/recording"
```

## 本地验证资料

以下路径相对于采集机上的仓库根目录。实录数据和生成的报告未纳入 Git。

- <a name="evidence-1"></a>逐条文件清单 — `raw_data/audits/manifest-motion-qh0clu/manifest/acceptance.json`
- <a name="evidence-2"></a>逐帧误差 — `raw_data/audits/manifest-motion-qh0clu/flow/record_2026_1205_2244/motion_flow_acceptance.json`
- <a name="evidence-3"></a>逐帧计数 — `raw_data/audits/manifest-motion-qh0clu/dvs/record02/measurements.csv`
- <a name="evidence-4"></a>反转对照 — `raw_data/audits/manifest-motion-qh0clu/dvs/inverted-control.json`
- <a name="evidence-5"></a>逐回波对照 — `raw_data/audits/manifest-motion-qh0clu/radar/recording/per_hit.csv`
- <a name="evidence-6"></a>单点负例 — `raw_data/audits/manifest-motion-qh0clu/radar/negative_faults.json`
- <a name="evidence-7"></a>完整窗口报告 — `raw_data/audits/manifest-motion-qh0clu/dvs/record02/acceptance.json`
