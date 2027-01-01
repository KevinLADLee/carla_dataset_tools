# YOLO 同帧多灯验收

[English version](YOLO_TRAFFIC_LIGHTS.md)

独占 CARLA 1.0 服务，冻结 Town02_Opt 中可见且分离的灯头（OpenDRIVE 477、465）。红灯 82，绿灯 81，黄灯、熄灭或不确定时用 9，交通标志 80。

| 检查 | 逐帧要求 |
| --- | --- |
| 同步 | 同位同内参的针孔 RGB、语义和实例相机先预热。世界帧连续，三路各一图。每步后读 `get_state()`，记主体 ID、状态、帧号及仿真时间，时差 ≤1 µs，渲染不得滞后。 |
| 真值 | 将 [get_light_boxes()](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/python_api.md#carla.TrafficLight) 中心投到实例掩码。完整入镜的连通域取左闭右开紧框，框面积 ≥150 px²。 |
| 导出 | YOLO 仅读 RGB 和语义色板。TXT 还原像素后须一一匹配（含标志），IoU ≥0.90，框不越界，类别不受位置或轮廓顺序影响。跑全部单测。 |

## 红绿互换

至少 40 帧，每相 ≥20 帧。每次录制后用输出目录名替换 `RUN`。

```sh
.venv/bin/python tests/record_yolo_traffic_lights.py --port 2940 --output-root raw_data/yolo_lights
# Set RUN to the directory name printed at the end of the recording script, e.g. record_2026_1205_2215.
RUN=record_2026_1205_2215
.venv/bin/python label_tools/yolo_label.py -r "raw_data/yolo_lights/$RUN" -v junction -c rgb -s semantic
.venv/bin/python tests/validate_yolo_traffic_lights.py "raw_data/yolo_lights/$RUN" \
    "dataset/yolo_lights/$RUN/junction/yolo" --output "raw_data/yolo_lights/$RUN/evaluation"
```

2026-12-05 固定机位 ClearNight，20 Hz，1832659–1832738 帧，1832699 互换。同源误分由 122（`fcabebb`）降至 0。共 160 框，红绿各 80 框完全重合，时差 0 µs。标志框 140、85 px² 均过小。

## 昼夜四态

固定机位 2560 × 600，20 Hz。每种天气按表录 108 帧，每相 12 帧。8 次换相均查两灯，含首帧。

| ID | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 477 | 红 | 黄 | 黄 | 熄 | 熄 | 绿 | 绿 | 红 | 红 |
| 465 | 绿 | 绿 | 熄 | 熄 | 黄 | 黄 | 红 | 红 | 绿 |

按灯和天气用 RGB 复核类别 9。取各相后半段异奇偶帧作参考，选框中间三分之一内黄熄亮差最大的 32 个实例像素。参考均值须相差 ≥15 级（8 位灰度）。逐帧存亮度与阈值，黄灯须高于中点，熄灭须低于中点。

```sh
.venv/bin/python tests/record_yolo_traffic_lights.py --port 2940 --four-state ClearNoon --output-root raw_data/yolo_four/day
.venv/bin/python tests/record_yolo_traffic_lights.py --port 2940 --four-state ClearNight --output-root raw_data/yolo_four/night

# Daytime example. For night, set PERIOD to night and WEATHER to ClearNight and use the nighttime RUN.
PERIOD=day
WEATHER=ClearNoon
RUN=record_2026_1205_2222
RUN_PATH="yolo_four/$PERIOD/$RUN"
.venv/bin/python tests/validate_sensor_recording.py "raw_data/$RUN_PATH"
.venv/bin/python label_tools/yolo_label.py --record "raw_data/$RUN_PATH" -v junction -c rgb -s semantic
.venv/bin/python tests/validate_yolo_traffic_lights.py "raw_data/$RUN_PATH" "dataset/$RUN_PATH/junction/yolo" \
    --four-state "$WEATHER" --output "raw_data/$RUN_PATH/evaluation"
```

`boxes.csv` 存两框、类别、ID、时间与 IoU。`transitions.csv` 的 `boundary_offset` 取 −1、0、1，`role` 标明换相或保持。`acceptance.json` 汇总框数、换相帧、最小 IoU 与亮度参考。

| 天气 | 世界帧 | 黄、熄各 | 红、绿各 | 换相首帧框 |
| --- | --- | --- | --- | --- |
| ClearNoon | 138141–138248 | 48/48 | 60/60 | 16/16 |
| ClearNight | 245045–245152 | 48/48 | 60/60 | 16/16 |

三路全过，时差 0 µs，每段 216 框完全重合，192 次亮度检查全过。477 黄转熄昼夜分别为 139.2→49.2、255.0→46.5，465 熄转黄为 52.5→138.4、18.8→255.0。138177 帧换用上一帧 RGB，仍为 9，准确报出一处亮度错误。
