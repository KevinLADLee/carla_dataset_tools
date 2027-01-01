# 匿名主体与运动验收

[English version](CONTROLLED_MOTION.md)

2026-12-05，CARLA 1.0 同步定步长，存配置、世界帧、时钟、独立参考及测量。离线复算。[相机](SENSOR_CAMERAS_CN.md) · [雷达](SENSOR_LIDAR_NAV_V2X_CN.md)

## 验收

除雷达外均为 Town02_Opt。

| 世界帧 | 要求 | 实测 |
| --- | --- | --- |
| [默认 68801–68803](#evidence-1) | 仅缩时。凭 `dataset_info.json` 和索引查 6 主体 7 路的类型、载荷、位姿和帧，时差 ≤1 µs，同名不覆盖。 | 五车一路侧，背景 63/63。六路 RGB 18 PNG、三份非空 PLY 时差零。拒缺项旧清单。 |
| [光流 514389–514411](#evidence-2) | 固定纹理。静止位移中位数 <0.5 px。逐帧匹配 ≥12 个无遮挡内部 RGB 特征，单轴位移 5–20 px，向右下换算 `(u × W / 2, −v × H / 2)`，矢量误差中位数 <2 px。 | 七静帧为零，四向各四帧，2,803 对（每帧 171–177），最大中位数 0.6051 px。换轴、双反号均拒 16 帧。 |
| [DVS 41–82](#evidence-3) | 固定机位、曝光和阈值，阈值无噪声。记回调、像素、纳秒和极性。同位 RGB 核验灯 465 中灯三次明暗，亮须 ON，暗须 OFF。 | 42 帧均回调，整窗和首帧主极性吻合。[反转极性](#evidence-4)六窗全拒，RGB 通过。 |
| [雷达 275463–275522](#evidence-5) | Town10HD_Opt，固定雷达。无重力车静止、以 4 m/s 接近和远离各 20 帧。射线和框每段确认 ≥1 回波，同帧速度逐束按原生符号投影，误差 ≤0.25 m/s。 | 每段通过 400 回波。最大速度误差 2.40 × 10⁻⁷ m/s，静距误差 0.1241 m。800 个动态反号全拒，[单点反号和位姿错一步](#evidence-6)也检出。 |

## 六次 DVS 变化

[窗口](#evidence-7)步长 0.05 s，灰度 P95 取固定区域变化前和窗末。前六暗帧仍有 40,581 事件。

| 帧 | 刺激 | RGB 灰度 | 窗口 ON/OFF | 首帧 ON/OFF |
| --- | --- | --- | --- | --- |
| 47–52 | 亮 | 114 → 255 | 24,237 / 18,084 | 14,942 / 7,029 |
| 53–58 | 暗 | 255 → 113 | 24,340 / 31,841 | 6,831 / 14,283 |
| 59–64 | 亮 | 113 → 255 | 25,194 / 17,783 | 15,825 / 6,708 |
| 65–70 | 暗 | 255 → 112 | 25,337 / 31,382 | 7,438 / 14,425 |
| 71–76 | 亮 | 112 → 255 | 24,314 / 18,104 | 14,840 / 6,798 |
| 77–82 | 暗 | 255 → 113 | 24,999 / 31,465 | 6,840 / 14,545 |

## 复跑

根目录串行，独占服务和新目录。DVS、雷达用正式写入器，雷达需空场景。

```sh
.venv/bin/python -c "from pathlib import Path; import yaml; p = yaml.safe_load(Path('config/profiles/default.yaml').read_text()); p['recording']['frame_total'] = 3; Path('raw_data/default-three.yaml').write_text(yaml.safe_dump(p, sort_keys=False))"
.venv/bin/python data_recorder.py --port 2000 --config raw_data/default-three.yaml --output-root raw_data/default-three
.venv/bin/python tests/smoke_motion_flow.py --port 2000 --output-root raw_data/controlled-flow
.venv/bin/python tests/smoke_dvs_stimulus.py raw_data/controlled-dvs --port 2000
.venv/bin/python -c "import carla; c = carla.Client('127.0.0.1', 2000); c.set_timeout(90); c.load_world('Town10HD_Opt')"
.venv/bin/python tests/smoke_moving_radar.py raw_data/controlled-radar --port 2000 --record
```

离线核验原件。

```sh
audit=raw_data/audits/manifest-motion-qh0clu
.venv/bin/python tests/smoke_default_manifest.py "$audit/manifest/recordings/record_2026_1205_2245"
.venv/bin/python tests/smoke_motion_flow.py --verify "$audit/flow/record_2026_1205_2244"
.venv/bin/python tests/smoke_dvs_stimulus.py "$audit/dvs/record02" --check-only
.venv/bin/python tests/smoke_moving_radar.py "$audit/radar/recording"
```

## 本地证据

采集机目录 `raw_data/audits/manifest-motion-qh0clu/`，数据和报告均未入库。

- <a name="evidence-1"></a>`manifest/acceptance.json`
- <a name="evidence-2"></a>`flow/record_2026_1205_2244/motion_flow_acceptance.json`
- <a name="evidence-3"></a>`dvs/record02/measurements.csv`
- <a name="evidence-4"></a>`dvs/inverted-control.json`
- <a name="evidence-5"></a>`radar/recording/per_hit.csv`
- <a name="evidence-6"></a>`radar/negative_faults.json`
- <a name="evidence-7"></a>`dvs/record02/acceptance.json`
