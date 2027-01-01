# CARLA 1.0 capture and decoding review

[Chinese version](CARLA_1_0_REVIEW_CN.md)

On 2026-12-14, the Linux server and CPython 3.12 wheel both reported version 1.0. Tests used an RTX 4090 and a dedicated offscreen server at Epic quality. The review covered 13 bundled profiles across four maps and all 15 writers available at the time. See the [acceptance matrix](SENSOR_ACCEPTANCE.md) for the remaining 13 native sensor blueprints.

## Live results

| Check | Issue and fix | Evidence |
| --- | --- | --- |
| Static map boxes | CARLA returns boxes in world coordinates. Preserve the model pose and transform the box center and orientation into the model's local frame. Dynamic actor boxes already use local coordinates. | All 143 map vehicle boxes in Town10HD_Opt previously had offsets greater than 1 cm, up to 2.463 m. After the fix, the eight corners reconstructed from labels differed from the native vertices by at most 0.00787 mm, within the 1 mm limit. |
| Mixed sampling rates | Different initial phases could make the recorder wait for a callback on a world frame with none scheduled. Warm-up retains only the first callback frame number per stream. Counting begins at a common sampling frame. Each capture queue holds at most 8 callbacks and raises an error on overflow. | Town02_Opt ran 97 ticks at 50 ms each. RGB, LiDAR and GNSS periods were 100, 150 and 200 ms. Roadside RGB sampled every tick. After 6 extra warm-up ticks, saving every 12 ticks produced 9 groups and 36 observations. Two independent checks found zero offset from the master clock in sensor poses, vehicle state and the world index. |
| Roadside camera | Multiply the full transform matrices for the virtual roadside unit and its sensor mount, retaining pitch, roll and yaw at both levels. | Against the native matrices and optical-axis conversion, the maximum position error over 9 frames was 0.0142 mm. The maximum rotation matrix element error was below 1e-7. |
| Navigation | Correct control handoff when a route is disabled, file parameter overrides, looping, controller time steps, the lane-change API and constant-speed units. | In the mixed-rate scene, the ego vehicle followed a file-based route for 14.51 m. Traffic Manager took over another vehicle using the same file with `mode: disabled`. It traveled 4.02 m before braking. Offline planning graphs for Town02 and Town04 had 88 and 657 edges respectively, each matching the release implementation. |
| DVS | Share the optical-axis conversion and camera intrinsics writer with RGB. | Town03_Opt yielded 597,466 events in three frames with zero pose or timestamp difference. Offline replay of 42 legacy callbacks reproduced the event bytes exactly. [Detailed results](SENSOR_CAMERAS.md) |
| Bird's-eye view (BEV) | Warm up after moving the camera and verify the pose and clock for the same frame. Blend only RGB. Take depth and semantics from the same source tile. | Four Town02_Opt tiles yielded 173,056 stitched pixels. Depth values absent from the source tiles fell from 13,934 to 0. Zero-depth pixels fell from 4,956 to 0. |
| KITTI | Compute yaw and observation angle from the box's longitudinal axis in optical coordinates. Write empty labels for empty frames. | The 27 reconstructed upright boxes in three Town10HD_Opt frames had corner errors below 1e-12 m. KITTI retains only yaw, so the maximum difference from original boxes with pitch and roll was 0.138 m. Three empty Town01_Opt frames each yielded a 0-byte label file. |

Both P0 short runs passed and the server continued ticking after each exit. Reducing only the default profile's step count to 3 produced a manifest with 6 actors and 7 streams. All 21 observations decoded. The review covered 88 sensor configurations across 13 profiles. Four short runs yielded 97 decoded observations across 15 sensor types. A separate six-frame road geometry reference check also passed.

We reviewed 7,200 world frames and 93,600 sensor poses in [three existing Town10HD runs](TOWN10HD_CORRECTED_BATCH.md). No frames were missing, duplicated, out of order or offset in time. This review read only indices and pose tables. It did not repeat the long captures or decode every pixel. The one-hour single-server stress test and segment recovery check were still pending at the time.

## Read and repeat a run

For file-based routes, the original `capture.yaml` stays byte-for-byte intact. New runs also save `capture.resolved.yaml` with the waypoints embedded. Both digests go into `dataset_info.json`. For offline reading, `ConfigManager().load_recording(directory)` verifies the selected file's digest before loading it. You can move the external route file after capture.

The fixes leave historical recordings unchanged. Legacy DVS events remain readable. Poses without `pose_axes` cannot be assumed to use optical axes. Recover missing static box offsets from the matching map. Restitch corrupted BEV depth from the original tiles. New vehicle and world labels use right-handed coordinates. Route files and roadside metadata use native CARLA coordinates.

Start a dedicated server using the [development workflow](../AGENTS.md). Run these commands in order from the repository root. Live tests switch maps and require exclusive use of the world.

```sh
.venv/bin/python -m unittest discover -s tests
.venv/bin/python tests/smoke_recording.py --port 2000
.venv/bin/python tests/smoke_sensor_profiles.py --port 2000
.venv/bin/python tests/smoke_multirate.py --port 2000
.venv/bin/python tests/smoke_sensor_reference.py --port 2000
.venv/bin/python tests/test_sensor_data_format.py --data-dir /path/to/recording_or_batch -v
```
