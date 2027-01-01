# Town10HD pedestrian crossing baseline

[Chinese version](PEDESTRIAN_CROSSING_CN.md)

## Acceptance criteria set before capture

1. Specify the pedestrian blueprint, starting point, destination across the road, speed and seed in YAML. The same synchronous client must spawn the pedestrian and CARLA's `controller.ai.walker`. Report any spawn failures. On exit or initialization failure, stop the controller and destroy the actors created for the run. Existing configurations without pedestrians must continue to work. [CARLA walker controls](https://carla-ue5.readthedocs.io/en/latest/core_actors/#walkers)
2. Choose walkable points on opposite sides of a road in Town10HD_Opt. Track the same dynamic actor ID from start to finish. The pedestrian must begin and end within 1.5 m of the specified endpoints and travel at least 5 m. Require at least one intermediate frame in a driving lane, with track evidence on both sides. Between consecutive world frames, displacement must stay within the configured speed × elapsed simulation time + 0.15 m.
3. Match each of the six fisheye BGRA streams, HSS PLY files, pedestrian tracks and world object records to the master index frame by frame within 1 µs. Use the actor ID throughout. Check each camera's raw images and calibration. The number of cameras that can see the pedestrian at once depends on the pedestrian's position and any occlusion.
4. For at least 10 consecutive synchronized frames, the independent instance camera must identify the pedestrian. At least 80% of the instance pixels must fall within the projected 3D pedestrian box when reprojected into the co-located fisheye view. In each of those frames, HSS must provide at least 3 above-ground returns inside the 3D box. Report observations for every frame, including frames with no returns. HSS has no instance channel, so returns inside the box provide geometric evidence of the association.
5. Generate a video from the raw recordings showing the fisheye views, HSS points and tracks synchronized by source frame ID. Decode the video to verify frame count, duration and resolution.

## Repeat the run

Follow the [offscreen server instructions](../AGENTS.md) to start CARLA at Epic quality. Run the commands below from the repository root and substitute the actual recording directory.

```sh
.venv/bin/python data_recorder.py --profile pedestrian_crossing
.venv/bin/python tests/validate_pedestrian_recording.py raw_data/record_YYYY_MMDD_HHMM
.venv/bin/python tools/preview_recording.py raw_data/record_YYYY_MMDD_HHMM --crossing --full
```

In YAML, `pedestrians.crossings` accepts a list of named pedestrians. Each entry specifies a concrete blueprint from the release, start and end points in right-handed world coordinates (meters), and speed (meters per second). The crossing probability and navigation seed apply to the scene. The controller holds the pedestrian still within 0.5 m of the destination to prevent automatic wandering. The recording vehicle uses `parked: true`. The baseline omits background traffic to simplify comparisons across the six fisheye projections, independent instance camera and HSS returns inside the box.

`dataset_info.json` records dynamic actor IDs, controller IDs, blueprints and the map's crosswalk polygons. For each sampled frame, `pedestrian_tracks.csv` records the world pose, driving lane occupancy and arrival status for independent comparison with world object labels. The first unique match from co-located projections fixes the 16-bit instance code for the rest of the track. A joint observation requires at least 5 instance pixels, the 80% in-box fraction above, a median difference of at least 8 gray levels between the fisheye instance region and the static background, and 3 returns inside the box. The background is the per-pixel median of 11 evenly spaced frames from the stationary camera. The HSS filter uses the pedestrian's actual oriented box and excludes points within 18 cm of its base. The video shows raw PLY points in orange and the recorded pedestrian track in green.
## First live recording

On 2026-12-04, an RTX 4090 and CARLA 1.0 captured `raw_data/record_2026_1204_2206` from a clean checkout of `381bd16`. Source frames 517846–518055 were consecutive at 0.05 s intervals. Pedestrian actor 58 used controller 59 and rendered instance code 1769. The pedestrian traveled 16.43 m, spent 74 frames in the overlap between the mapped crosswalk and a driving lane, and stopped 0.47 m from the destination. The server returned to asynchronous mode with no pedestrians or controllers remaining.

All 1,260 raw fisheye images, 210 instance images and 210 HSS frames decoded successfully. The maximum offset between the master index and the sensor and track timestamps was 0 s. All 210 frames contained the same instance, and at least 89.95% of projected pixels fell inside the box. HSS produced 43–156 above-ground returns inside the box per frame. The joint criteria held for 181 frames, including 138 consecutive frames. The other 29 frames fell short of the fisheye foreground-to-background brightness threshold. The decoded `crossing_preview.mp4` contained 252 frames at 1440 × 810 and 24 fps, lasting 10.5 seconds.
