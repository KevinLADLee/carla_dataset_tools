# CARLA 1.0 复查

[English version](CARLA_1_0_REVIEW.md)

2026-12-14，Linux、CPython 3.12 均为 1.0，4090 Epic 离屏。四图均 `_Opt`，13 配置 88 组，四轮解码 15 类 97 条。[其余 13 类](SENSOR_ACCEPTANCE_CN.md)

## 实测

| 修复 | 结果 |
| --- | --- |
| 仅静态框转局部。 | Town10HD 143 框原偏移 >1 cm，最大 2.463 m。角点现 ≤0.00787 mm（限 1 mm）。 |
| 首包对齐，队列超 8 报错。 | Town02 97×50 ms。RGB/激光/GNSS/路侧 RGB 周期 100/150/200/50 ms。多预热六步，间隔 12 步，9 组 36 条零时差。 |
| 路侧全矩阵连乘。 | 9 帧位置误差 ≤0.0142 mm，旋转元素误差 <1e-7。 |
| 修复接管、覆盖、循环、步长、换道及单位。 | 路线 14.51 m，`mode: disabled` 由 TM 接管，4.02 m 后制动。Town02/04 匹配 88/657 边。 |
| [DVS](SENSOR_CAMERAS_CN.md) 共用 RGB 光轴和内参。 | Town03 三帧 597,466 事件零偏差。42 个旧回调字节一致。 |
| BEV 移机预热查时钟位姿，仅融合 RGB，深度语义同源。 | Town02 四片 173,056 像素，消除 13,934 个伪深度和 4,956 个零值。 |
| KITTI 按光学系长轴求偏航及观测角。 | Town10HD 三帧 27 直立框误差 <1e-12 m，仅偏航差达 0.138 m。Town01 三空帧均有空标签。 |

P0 两轮通过。默认三帧 6 主体 7 路 21 条、道路六帧通过。[Town10HD 三段](TOWN10HD_CORRECTED_BATCH_CN.md)仅查 7,200 帧索引和 93,600 位姿，均对齐。长压与恢复待测。

## 复跑

标签右手系，路线及路侧元数据原生系。旧 DVS 查 `pose_axes`，静态偏移查地图，BEV 重拼。

`dataset_info.json` 存原 `capture.yaml` 和内联版 `capture.resolved.yaml` 摘要。`ConfigManager.load_recording` 核验，免外部路线。仓库根目录用[独占服务](../AGENTS.md)复跑，会切图。

```sh
.venv/bin/python -m unittest discover -s tests
.venv/bin/python tests/smoke_recording.py --port 2000
.venv/bin/python tests/smoke_sensor_profiles.py --port 2000
.venv/bin/python tests/smoke_multirate.py --port 2000
.venv/bin/python tests/smoke_sensor_reference.py --port 2000
.venv/bin/python tests/test_sensor_data_format.py --data-dir /path/to/recording_or_batch -v
```
