# Town10HD 行人遮挡

[English version](PEDESTRIAN_OCCLUSION.md)

## 场景与复跑

Town10HD_Opt 离屏[阻塞回读](https://carla-ue5.readthedocs.io/en/latest/core_rt_lens/)，单客户端推进。仓库根目录替换路径复跑。

```sh
.venv/bin/python data_recorder.py --profile pedestrian_occlusion
.venv/bin/python tests/validate_occlusion_recording.py raw_data/record_YYYY_MMDD_HHMM
.venv/bin/python tools/preview_recording.py raw_data/record_YYYY_MMDD_HHMM --occlusion --full
```

- [交通](https://carla-ue5.readthedocs.io/en/latest/core_actors/)含停靠厢车、两辆具名行驶车和两辆背景车。Traffic Manager 目标 8 km/h（`tm_speed_kmh`），实速查各车状态表。两名受控行人同侧异点异速出发，同蓝图按 ID 区分。
- [六机位](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/)各含 640×480 Kannala–Brandt 鱼眼（64 样本/像素）和 1200×900 针孔实例相机（水平125°）。HSS 逐帧存 PLY 和位姿。

## 验收

连续≥400步，步长0.05 s（20 s），自车≥10 m，一辆背景车≥5 m。至少两人过横道及车道，距对侧目标≤1.5 m，每步≤速度×Δt+0.15 m。图像和点云全解码。传感器、世界对象、自车、行人逐帧唯一对齐（1 µs），核对ID、位姿和外参。

查 `occlusion_acceptance.json`。

| 字段 | 判据 |
| --- | --- |
| `events` | 同镜头同身份事件≥1。可见、全遮、重现各连续≥3帧，含两端。单侧不确定≤10帧。出视野终止，覆盖或证据不足另记。 |
| `frames` | 存世界坐标、投影框、可见性、像素数、占比、遮挡车及PLY行。无歧义投票一对一绑码。共同视野内实例≥5像素且鱼眼框内投影≥80%算可见。全遮须目标零像素、车框挡住躯干、投影处3×3内车辆≥5像素。 |
| `joint_before` / `joint_after` | 遮前末次、重现后首次可见且HSS≥3点。按帧位姿计有向框内点，排除底部18 cm。视角不同，遮挡中也计数。 |
| `rgb_boundary_alignment` | 各镜头语义边界投影到亮度边缘的距离中位数及3像素内占比，仅验几何。 |

交付原始数据、报告和已核验MP4。同步六路图、世界轨迹、预测框、RGB放大窗和橙色框内点，标镜头、行人及阶段。

## 实录

2026-12-04 `raw_data/record_2026_1204_2240`，CARLA 1.0 `001a5cd`。清单含离线脚本变动及 YAML SHA-256。

- 480帧1495574–1496053跨23.95 s（20 Hz播24.00 s）。6240条全解码，最大偏差0 s。自车、轿车、SUV各走44.63、98.79、124.83 m，另两车生成成功。
- 行人306/308走16.56/18.30 m，横道车道重叠116/131帧，终点误差0.45/0.48 m，均未超速。
- 前、左前共五起，含重叠时段。最长为左前厢车288遮住行人308（36768），1495655–1495725共71帧（3.55 s）。HSS 63帧无点，另8帧最多68点。1495730（7.80 s）同码重现，385像素，框内84.42%，81点。
- 六路各480帧均测得边界，3像素内均值91.61%–96.67%。`occlusion_preview.mp4` 解码576帧H.264，1440×810，24 fps。已清场并恢复异步。
