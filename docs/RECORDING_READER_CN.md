# 离线流式读取 CARLA 1.0 实录

[English version](RECORDING_READER.md)

在仓库根目录运行 Python，传入单段录制目录。读取器使用录制时的配置、绝对帧号和仿真时间，不需要连接服务端。批次可用 `core.recording_index.discover_recordings(batch)` 找出完整录制，再逐段打开。

同机位的光追 RGB、射线距离和实例图可用 [`RTLens` 联合读取](RT_LENS_CN.md#配置和数据读取)。读取器会核对三路标定、文件帧号、时间戳和实测位姿。距离图按单帧解压，自动比对原始数据摘要。只需要单路距离时见[单帧读取示例](RT_DISTANCE_STORAGE_CN.md#数据格式与读取)。

```python
from core.recording_reader import RecordingReader

run = RecordingReader("raw_data/audits/s1_20261215/check/record_2026_1215_0255")  # 替换为实际目录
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

## 多主体共用一条时间轴

`frame_groups()` 每次给出一组同步数据。各主体共用 `master` 和 `objects`。每份主索引、主体索引和传感器位姿 CSV 只解析一次。完整性预校验独立执行。省略选择参数读取全部主体，传入空字典只读世界。以下示例从 `v2x_test` 实录中选择一辆车和一个路侧单元。

```python
run = RecordingReader("raw_data/record_2026_1220_1545")  # 替换为 v2x_test 的实际目录
selection = {"vehicle_01": None, "infrastructure_rsu": None}
for group in run.frame_groups(selection):
    for parent, actor in group.actors.items():
        for sensor, obs in actor.observations.items():
            print(group.frame, group.timestamp, parent, sensor, obs.path, obs.data)
```

把 `None` 换成传感器名列表可限制数据流。`actor.sensor_index` 保留该主体当前行的文件名和计数，未选择任何传感器时为 `None`。车辆状态在 `actor.vehicle_status`，路侧单元没有车辆状态。帧号和时间窗沿用 `frames()` 的闭区间规则。

## 读取约定

- 只读取世界标签时用 `run.frames(None)` 或 `run.read(frame, None)`。这也适用于 `actors: []`。帧组的 `objects` 保存世界对象，`vehicle_status` 为 `None`，`observations` 为空。
- 需要核对原始 YAML 并实际解码所有观测时，用 `.venv/bin/python tools/verify_recording.py 录制目录 --config 请求.yaml`。结果与批次用法见[交接验收](CAPTURE_HANDOFF_CN.md)。
- `read(frame, actor, sensors)` 用 CARLA 绝对帧号精确读取。跳采或未提交的帧抛出 `KeyError`。单帧查询从头扫描索引，连续处理宜使用一次 `frames()` 迭代。
- `frames(actor, sensors, first_frame=..., last_frame=..., start_time=..., end_time=...)` 按时间顺序返回帧组。帧号和仿真秒范围均含两端，同时提供时取交集。`sensors` 可传一个名字、一组名字或省略，省略时读取该主体的所有传感器。只读车体轨迹可用 `run.frames(actor, [], world=False)`。
- 每个帧组只读当前行和当帧目标。`vehicle_status` 是车体状态及控制量的 CSV 字典，路侧单元返回 `None`。`objects` 是该帧的 `ObjectLabel` 列表，`world=False` 跳过世界快照并返回空列表。
- `Observation.path` 指向索引指定的主文件。语义和光流的 `raw_path` 指向保留原始数值的文件。IMU 和 GNSS 的 `data` 是当帧数据行，V2X 的 `data` 是当帧统计行，消息在 `path` 的 JSON 中。`pose` 是传感器世界位姿。CSV 字典保留原始字符串，数值计算前按物理量转换类型。
- 时间戳须与主时钟相差不超过 1 µs。遇到缺行、错帧、文件丢失或世界标签时间不匹配即报错。读取器只检查选中观测的路径与帧号，图像和点云由调用方按需解码。需要验证原始文件内容时运行 `.venv/bin/python tools/verify_recording.py 录制目录`。

## 读取中断录制

默认仅接受 `complete`。显式使用 `RecordingReader(directory, allow_partial=True)` 可以读取 `running` 或 `partial` 的已发布前缀。打开时如有检查点，先校验已提交索引的摘要。所有表最多读取清单中的 `complete_frame_groups` 行，忽略未发布的尾部文件或残行。读取期间发布的新段在再次打开后可见。读取过程不修改录制目录。详见 [S1 验收](S1_CAPTURE_CN.md)。
