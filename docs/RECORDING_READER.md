# Stream CARLA 1.0 recordings offline

[Chinese version](RECORDING_READER_CN.md)

Run Python from the repository root and pass a single recording directory. The reader uses the archived configuration, absolute frame IDs and simulation time without connecting to a server. For a batch, call `core.recording_index.discover_recordings(batch)` to find complete recordings and open them individually.

Use [`RTLens`](RT_LENS.md#configuration-and-data-access) to read co-located ray-traced RGB, ray distance and instance images together. The reader checks calibration, filename frame IDs, timestamps and measured poses across all three streams. It decompresses distance images one frame at a time and automatically verifies the digest of the original data. To read a distance stream alone, see the [single-frame example](RT_DISTANCE_STORAGE.md#format-and-reading).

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

## Multiple actors on a shared timeline

Each iteration of `frame_groups()` yields one synchronized group. All actors share `master` and `objects`. Each master index, actor index and sensor pose CSV is parsed once. The integrity precheck runs separately. Omit the selection argument to read all actors or pass an empty dictionary for world data alone. The example selects a vehicle and a roadside unit from a `v2x_test` recording.

```python
run = RecordingReader("raw_data/record_2026_1220_1545")  # Use your v2x_test recording directory.
selection = {"vehicle_01": None, "infrastructure_rsu": None}
for group in run.frame_groups(selection):
    for parent, actor in group.actors.items():
        for sensor, obs in actor.observations.items():
            print(group.frame, group.timestamp, parent, sensor, obs.path, obs.data)
```

Replace `None` with a list of sensor names to restrict the streams. `actor.sensor_index` holds the filenames and counts in that actor's current row. It is `None` when no sensors are selected. Vehicles expose their state through `actor.vehicle_status`. Roadside units have no vehicle state. Frame and time windows follow the inclusive rules of `frames()`.

## Reading conventions

- For world labels alone, use `run.frames(None)` or `run.read(frame, None)`. This also works with `actors: []`. The group's `objects` contains world objects, `vehicle_status` is `None` and `observations` is empty.
- To compare the original YAML and decode all observations, run `.venv/bin/python tools/verify_recording.py RECORDING_DIR --config REQUEST.yaml`. See [handoff checks](CAPTURE_HANDOFF.md) for results and batch usage.
- `read(frame, actor, sensors)` selects an exact absolute CARLA frame ID. Skipped or uncommitted frames raise `KeyError`. Each single-frame lookup scans indices from the start. Use one `frames()` iteration for sequential processing.
- `frames(actor, sensors, first_frame=..., last_frame=..., start_time=..., end_time=...)` returns groups in chronological order. Frame and simulation time ranges include both endpoints. Specifying both selects their intersection. Pass one name or a collection of names as `sensors`, or omit it for all sensors on that actor. To read only the vehicle trajectory, use `run.frames(actor, [], world=False)`.
- Each group reads only the current rows and objects for that frame. `vehicle_status` is a CSV dictionary of vehicle state and controls. Roadside units return `None`. `objects` lists the frame's `ObjectLabel` instances. Setting `world=False` skips the world snapshot and returns an empty list.
- `Observation.path` points to the indexed primary file. For semantic segmentation and optical flow, `raw_path` points to the file preserving the original values. For IMU and GNSS, `data` holds the current measurement row. For V2X it holds the frame summary, with messages in the JSON file at `path`. `pose` is the sensor's world pose. CSV dictionaries retain strings. Convert each field to the appropriate numeric type before calculation.
- Timestamps must be within 1 µs of the master clock. Missing rows, incorrect frames, missing files or mismatched world label times raise errors. For selected observations the reader checks paths and frame IDs. The caller decodes images and point clouds as needed. Verify payload contents with `.venv/bin/python tools/verify_recording.py RECORDING_DIR`.

## Read an interrupted recording

By default the reader accepts only `complete` recordings. Use `RecordingReader(directory, allow_partial=True)` to read the published prefix of a `running` or `partial` recording. If a checkpoint exists, the reader verifies the committed index hashes when it opens the recording. It reads at most `complete_frame_groups` rows per table as specified by the manifest and ignores unpublished files and incomplete trailing rows. Reopen the recording to see segments published during a read. Reading leaves the recording directory unchanged. See [S1 acceptance](S1_CAPTURE.md).
