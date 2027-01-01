# Town10HD 行人过街

[English version](PEDESTRIAN_CROSSING.md)

## 复跑

[Epic 离屏启动](../AGENTS.md)后在根目录替换路径复跑。

```sh
.venv/bin/python data_recorder.py --profile pedestrian_crossing
.venv/bin/python tests/validate_pedestrian_recording.py raw_data/record_YYYY_MMDD_HHMM
.venv/bin/python tools/preview_recording.py raw_data/record_YYYY_MMDD_HHMM --crossing --full
```

Town10HD_Opt 自车停车（`parked: true`），无背景车。设过街概率和种子。`pedestrians.crossings` 指定名称、蓝图、两侧可步行端点（右手系，米）、速度（m/s）。距终点0.5 m即停。

同步生成[行人](https://carla-ue5.readthedocs.io/en/latest/core_actors/#walkers)和 `controller.ai.walker`，失败报错。退出或失败时停控制器并清场。行人可选。

## 验收

- `dataset_info.json` 行人/控制器ID、蓝图、横道与 `pedestrian_tracks.csv` 位姿、车道、到达状态及世界标注互核。同一行人两端误差≤1.5 m，行程≥5 m，入车道≥1帧，每步≤速度×Δt+0.15 m。
- 核标定。六路BGRA鱼眼、实例、HSS PLY、轨迹及世界对象对齐主帧（1 µs）。首次唯一匹配锁定16位实例码。
- 连续≥10帧实例≥5像素、鱼眼框内投影≥80%、前景灰度差中位数≥8、HSS有向框内去底部18 cm后≥3点。背景取等距11帧逐像素中位数。HSS仅证几何，记录零回波。
- 按源帧同步原图、橙点、绿轨迹并验片。

## 实录

2026-12-04 CARLA 1.0 RTX 4090 `381bd16` `raw_data/record_2026_1204_2206`

| 项 | 结果 |
| --- | --- |
| 帧 | 517846–518055，0.05 s。鱼眼1260、实例210、HSS 210全解码，偏差0 s。 |
| 行人/控制器/实例 | 58/59/1769。16.43 m，横道与车道重叠74帧，终点差0.47 m。 |
| 210帧同码 | 框内≥89.95%，43–156点。通过181帧，连续138帧，29帧亮度不足。 |
| `crossing_preview.mp4` | 252帧，1440×810，24 fps，10.5 s。清场恢复异步。 |
