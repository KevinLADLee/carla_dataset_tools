# YOLO 同帧多交通灯验收

[English version](YOLO_TRAFFIC_LIGHTS.md)

本项验收针对 CARLA 1.0 中可见、彼此分开的灯头。沿用项目训练类别，红灯为 82，绿灯为 81，黄灯、熄灭或证据不足时为通用交通灯 9，交通标志为 80。

| 检查 | 通过条件 |
| --- | --- |
| 录制和换相 | 用同位置、同内参的针孔 RGB、语义和实例相机连续录制至少 40 个世界帧。画面至少包含两个可单独控制的交通灯，前后两阶段交换红绿，每阶段至少 20 帧。对每个保留帧读取两个 actor 的实际状态，记录 ID、世界帧号和仿真时间。 |
| 对时 | 每帧 RGB、语义、实例和 actor 状态都有唯一对应。世界帧连续，时间戳差不超过 1 µs。正式录制前先预热，正式录制期间的任何渲染与状态错位均计为失败。 |
| 逐框判定 | 使用独立的实例掩码和 actor 空间位置确定可见目标框。从正式 YOLO CLI 写出的 TXT 反算像素框，与参考框做一对一匹配。每个合格目标的 IoU ≥ 0.90，类别与该帧 actor 状态完全一致。逐帧检查全部导出框，无漏框、多框、重复框或越界框。交通标志如有出现，同样核对框与类别。 |
| 回归 | 交换红绿灯的图像位置、改变轮廓遍历顺序后，分类仍跟随各自灯头。黄灯及无颜色证据的灯头保留通用类别。运行仓库全套单元测试。 |

参考框取同一实例中每个可见连通区域的紧包围框，坐标采用左闭右开。按导出器的最小框面积 150 px² 验收完整入镜的目标。逐框结果保留帧号、时间戳、actor ID、参考框、导出框、两种类别与 IoU。

## 昼夜四态验收标准

沿用同一固定机位与三路 2560 × 600 相机。在 `ClearNoon` 和 `ClearNight` 各录一段，20 Hz，每段 108 个连续世界帧。每相持续 12 帧，下表从左到右，每次只改变一盏灯。首次录制前预热，换相后的第一帧直接纳入验收。

| OpenDRIVE ID | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 477 | 红 | 黄 | 黄 | 熄灭 | 熄灭 | 绿 | 绿 | 红 | 红 |
| 465 | 绿 | 绿 | 熄灭 | 熄灭 | 黄 | 黄 | 红 | 红 | 绿 |

两段单独判定，须同时达到以下条件。

- 每帧以 tick 后两盏灯读回的实际状态为真值，与计划逐项一致。红灯导出 82，绿灯导出 81，黄灯和熄灭灯都保留独立框并导出 9。每段应有 216 个灯框，其中黄灯 48 个、熄灭灯 48 个。类别错误、漏框、多框、重复框和越界框均为 0，单框 IoU ≥ 0.90，世界与状态、传感器的时间差 ≤ 1 µs。
- 每次换相单独核对前一帧、首帧和后一帧。每段共 8 个换相首帧，改变状态的灯和保持状态的灯均须正确；逐框明细标记灯的 OpenDRIVE ID、换相位置、实际状态与导出类别。
- 黄灯与熄灭共用类别 9，另用原始 RGB 核实实际换相。按天气、灯头分别在实例框中部三分之一内选取黄灯与熄灭亮度差最大的 32 个实例像素。各相后半段的稳定帧提供参考，按帧奇偶交叉验证，每一帧只与另一组的参考比较。8 位灰度下两种参考平均亮度至少相差 15 级。所有黄灯观测必须亮于两参考的中点，所有熄灭观测必须暗于中点，包括黄灯直接切熄灭和熄灭直接切黄灯的首帧。保存每帧亮度与阈值。

## 复现与实录结果

在独占的 CARLA 1.0 服务上运行以下命令。录制脚本加载 Town02_Opt，冻结交通灯的自动周期，按 OpenDRIVE ID 找到 477 和 465 两盏灯，并在第 41 帧前交换状态。状态取自每个世界 tick 后的 `get_state()`。验收器把 `get_light_boxes()` 返回的灯头中心投影到独立实例图，关联 actor 与可见框。YOLO 导出仅使用 RGB 与语义色板。[CARLA 1.0 TrafficLight API](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/python_api.md#carla.TrafficLight)

```sh
.venv/bin/python tests/record_yolo_traffic_lights.py --port 2940 --output-root raw_data/yolo_lights
# RUN 取录制脚本最后输出的目录名，例如 record_2026_1205_2215
RUN=record_2026_1205_2215
.venv/bin/python label_tools/yolo_label.py -r "raw_data/yolo_lights/$RUN" -v junction -c rgb -s semantic
.venv/bin/python tests/validate_yolo_traffic_lights.py "raw_data/yolo_lights/$RUN" \
    "dataset/yolo_lights/$RUN/junction/yolo" --output "raw_data/yolo_lights/$RUN/evaluation"
```

2026-12-05，Town02_Opt、ClearNight、固定机位、20 Hz 的录制覆盖世界帧 1832659–1832738。两个灯头在帧 1832699 同时交换状态，前后阶段各 40 帧。三路相机与 actor 状态的最大时差为 0。用相同输入分别运行旧提交 `fcabebb` 和修复后的导出器，160 个框中的类别错误由 122 个降至 0。修复后红、绿各 80 框，全部与实例参考框逐像素重合。原图还包含两个交通标志连通区域，框面积分别为 140 和 85 px²，均低于导出门槛。

### 昼夜四态实录

| 天气 | 世界帧范围 | 黄灯导出 9 | 熄灭导出 9 | 红灯导出 82 | 绿灯导出 81 | 换相首帧正确框 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ClearNoon | 138141–138248 | 48/48 | 48/48 | 60/60 | 60/60 | 16/16 |
| ClearNight | 245045–245152 | 48/48 | 48/48 | 60/60 | 60/60 | 16/16 |

两段的 RGB、语义、实例相机各通过 108 帧原始数据检查。432 个导出框与参考框逐像素重合，最大时差为 0，192 个黄灯和熄灭观测均通过中灯亮度检查。477 号灯从黄灯切到熄灭的前一帧和首帧，白天亮度为 139.2 → 49.2，夜间为 255.0 → 46.5。465 号灯从熄灭切到黄灯时，白天为 52.5 → 138.4，夜间为 18.8 → 255.0。单位是 8 位灰度级。对照实验在内存中用前一帧 RGB 代替白天首个黄转熄灭帧（138177）。导出类别仍为 9，亮度检查准确报出该帧该灯的一处错误。

使用独占服务依次录制。每次录制后，`RUN` 填录制脚本输出的目录名，`WEATHER` 与该次录制一致。

```sh
.venv/bin/python tests/record_yolo_traffic_lights.py --port 2940 --four-state ClearNoon --output-root raw_data/yolo_four/day
.venv/bin/python tests/record_yolo_traffic_lights.py --port 2940 --four-state ClearNight --output-root raw_data/yolo_four/night

# 白天示例。夜间将 PERIOD 和 WEATHER 改为 night 和 ClearNight，并使用夜间录制的 RUN。
PERIOD=day
WEATHER=ClearNoon
RUN=record_2026_1205_2222
RUN_PATH="yolo_four/$PERIOD/$RUN"
.venv/bin/python tests/validate_sensor_recording.py "raw_data/$RUN_PATH"
.venv/bin/python label_tools/yolo_label.py --record "raw_data/$RUN_PATH" -v junction -c rgb -s semantic
.venv/bin/python tests/validate_yolo_traffic_lights.py "raw_data/$RUN_PATH" "dataset/$RUN_PATH/junction/yolo" \
    --four-state "$WEATHER" --output "raw_data/$RUN_PATH/evaluation"
```

`boxes.csv` 保留每个导出框和实例参考框。`transitions.csv` 收录 8 次换相前一帧、首帧及后一帧各两盏灯的结果，`boundary_offset` 分别为 −1、0、1，`role` 标明该灯在边界换相或保持。`acceptance.json` 包含每种状态的框数、各换相帧号、最低 IoU 和亮度参考值。
