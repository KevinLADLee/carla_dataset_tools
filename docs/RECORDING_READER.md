# Read CARLA 1.0 recordings offline

[Chinese version](RECORDING_READER_CN.md)

From the repository root, open one trusted recording at a time. For batches, iterate over `core.recording_index.discover_recordings(batch)`. Substitute your paths below.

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

- `read` scans from the start for an absolute frame ID. Skipped or unpublished IDs raise `KeyError`. For sequences, use `frames`. Frame bounds (`first_frame`, `last_frame`) and simulation seconds (`start_time`, `end_time`) intersect, endpoints included.
- Select sensors by name or list. Omit for all. Use `run.frames(actor, [], world=False)` for trajectories without world objects, or `run.frames(None)` or `run.read(frame, None)` for world labels alone, even with no actors.

## Multiple actors

This `v2x_test` selection pairs a vehicle with a roadside unit. Replace `None` with a sensor list to restrict streams. Omit the selection for all actors or use `{}` for world data alone. Each group shares the master row and objects. After prechecks, indexes and poses stream once.

```python
run = RecordingReader("raw_data/record_2026_1220_1545")  # Use your v2x_test recording directory.
selection = {"vehicle_01": None, "infrastructure_rsu": None}
for group in run.frame_groups(selection):
    for parent, actor in group.actors.items():
        for sensor, obs in actor.observations.items():
            print(group.frame, group.timestamp, parent, sensor, obs.path, obs.data)
```

| Field | Contents |
| --- | --- |
| `sensor_index` | Filenames and counts, or `None` without selected sensors. |
| `vehicle_status` | State and controls, `None` for roadside units. Convert CSV strings before arithmetic. |
| `path`, `raw_path`, `pose` | Primary file, original semantic or flow data, world pose. |
| `data` | IMU or GNSS row, or V2X summary. Messages are in JSON at `path`. |

Missing files or rows, wrong frames and timestamps over 1 µs from the master clock raise errors. Decode images and clouds yourself or [verify all data against the YAML](CAPTURE_HANDOFF.md). [RTLens](RT_LENS.md#configuration-and-data-access) checks RGB, distance and instance calibration, frame IDs, times and poses, decompressing and hashing each [distance frame](RT_DISTANCE_STORAGE.md#format-and-reading).

```sh
.venv/bin/python tools/verify_recording.py RECORDING_DIR --config REQUEST.yaml
```

## Read an interrupted recording

Default is `complete` only. For `running` or `partial`, open with `allow_partial=True`. The [read-only snapshot](S1_CAPTURE.md) checks available checkpoint hashes, caps each table at `complete_frame_groups` and ignores incomplete tails. Reopen to see new commits.
