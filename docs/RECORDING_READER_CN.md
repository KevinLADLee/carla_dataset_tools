# 离线读取 CARLA 1.0 实录

[English version](RECORDING_READER.md)

在仓库根目录逐段打开可信实录。批次用 `core.recording_index.discover_recordings(batch)` 枚举。示例路径按需替换。

```python
from core.recording_reader import RecordingReader

run = RecordingReader("raw_data/audits/s1_20261215/check/record_2026_1215_0255")  # Use your recording directory.
actor = "ego_vehicle"
print(run.config["recording"], run.manifest["server_version"])
print(run.first_frame, run.last_frame, run.count, run.sensors[actor])
print(run.calibration(actor, "rgb_front")["camera_info"])
ego_id = run.actor_metadata(actor)["carla_actor_id"]

first = run.read(run.first_frame, actor, ["rgb_front", "lidar"])
for group in run.frames(actor, ["rgb_front", "lidar"],
                        start_time=first.timestamp, end_time=first.timestamp + 1):
    ego = next(obj for obj in group.objects if obj.carla_id == ego_id)
    rgb = group.observations["rgb_front"]
    points = group.observations["lidar"]
    print(group.frame, group.timestamp, ego.transform.location,
          group.vehicle_status["throttle"], rgb.pose, rgb.path, points.path)
```

- `read` 从头查绝对帧号，跳采或未发布帧触发 `KeyError`。连续读取用 `frames`。帧号（`first_frame`、`last_frame`）与仿真秒数（`start_time`、`end_time`）取闭区间交集。
- 按名称或列表选传感器，省略则全选。`run.frames(actor, [], world=False)` 仅读轨迹。`run.frames(None)` 或 `run.read(frame, None)` 仅读世界标签，无主体也可用。

## 多主体同步

以下选取 `v2x_test` 的车和路侧单元。把 `None` 换成传感器列表可限制数据流。省略选择即全选，`{}` 仅读世界。各主体共享主索引行和目标，预检后索引与位姿只遍历一次。

```python
run = RecordingReader("raw_data/record_2026_1220_1545")  # Use your v2x_test recording directory.
selection = {"vehicle_01": None, "infrastructure_rsu": None}
for group in run.frame_groups(selection):
    for parent, actor in group.actors.items():
        for sensor, obs in actor.observations.items():
            print(group.frame, group.timestamp, parent, sensor, obs.path, obs.data)
```

| 字段 | 内容 |
| --- | --- |
| `sensor_index` | 文件名和计数，无选中传感器时为 `None`。 |
| `vehicle_status` | 状态和控制量，路侧为 `None`。CSV 字符串须转数值。 |
| `path`、`raw_path`、`pose` | 主文件、语义或光流原值文件、世界位姿。 |
| `data` | IMU、GNSS 行或 V2X 统计。消息见 `path` 的 JSON。 |

缺文件、缺行、错帧或与主时钟偏差超过 1 µs 会报错。自行解码图像和点云或[按 YAML 全量核验](CAPTURE_HANDOFF_CN.md)。[RTLens](RT_LENS_CN.md#配置和数据读取) 核对 RGB、距离和实例三路标定、帧号、时间及位姿，逐帧解压[距离图](RT_DISTANCE_STORAGE_CN.md#数据格式与读取)并核对摘要。

```sh
.venv/bin/python tools/verify_recording.py RECORDING_DIR --config REQUEST.yaml
```

## 读取中断录制

默认只读 `complete`。读取 `running` 或 `partial` 加 `allow_partial=True`。[只读快照](S1_CAPTURE_CN.md)校验已有检查点摘要，每表最多读 `complete_frame_groups` 行，忽略残尾。重新打开可见新提交。
