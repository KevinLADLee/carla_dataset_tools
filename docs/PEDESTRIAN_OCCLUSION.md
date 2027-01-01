# Pedestrian occlusion with a moving ego vehicle in Town10HD

[Chinese version](PEDESTRIAN_OCCLUSION_CN.md)

## Acceptance criteria set before capture

1. Record Town10HD_Opt synchronously at a fixed 0.05 s step for at least 400 consecutive ticks (20 seconds). The ego vehicle must travel at least 10 m and at least one independent background vehicle must travel 5 m. At least two pedestrians driven by CARLA controllers must each cross a mapped crosswalk and driving lane and finish within 1.5 m of their destination on the opposite side. Each pedestrian's displacement between frames must stay within the configured speed times the elapsed time plus 0.15 m.
2. Join all six raw fisheye streams, their independent co-located instance references, HSS, world objects, the ego vehicle and each pedestrian by CARLA world frame. Require consecutive master frames, no missing or duplicate observations in any stream, and at most 1 µs of clock offset. Decode each image and point cloud, and check the pedestrians' world object IDs and poses and the sensor extrinsics.
3. In one fisheye view, at least one pedestrian must progress from visible to fully occluded and back to visible, with each phase lasting at least 3 consecutive frames. Visibility requires at least 5 pixels in the independent instance image and at least 80% of reprojected pixels inside the pedestrian's projected 3D box. During occlusion, the target box must lie within both cameras' valid fields of view, with zero target instance pixels. A line of sight from the camera to the pedestrian's torso must first intersect a recorded vehicle's 3D box, and the projected target location must contain vehicle-class pixels. The same dynamic actor ID and corresponding rendered instance must persist across the event. Report out-of-view frames, insufficient reference coverage and inconclusive evidence separately.
4. For each frame, use the HSS pose to transform the measured point cloud into the pedestrian's oriented 3D box. Exclude the bottom 18 cm and count points inside. Before occlusion and again after reappearance, the selected event must have at least 3 returns in a frame where the fisheye sees the target. Report actual return counts during occlusion. The HSS and fisheye have different viewpoints.
5. Show all six fisheyes, the point cloud transformed using the current pose and the world tracks for every source frame. Identify the occluded pedestrian, camera and phase. Deliver the raw recording, machine-readable per-frame results and an MP4 with verified frame count, duration and resolution.

## Scene and rerun instructions

Traffic Manager drives the ego vehicle. The YAML field `tm_speed_kmh` sets a target speed of 8 km/h. The vehicle status table records actual speeds. Two pedestrians start at different positions on the same side of the road and walk at different speeds. The scene includes a parked van, two named moving vehicles with separate status tables and background traffic at two additional map spawn points. Each pedestrian's identity comes from the dynamic actor driven by the CARLA controller. Different pedestrians can share a blueprint. [CARLA vehicles and walkers](https://carla-ue5.readthedocs.io/en/latest/core_actors/)

Each of the six Kannala–Brandt fisheyes renders 640 × 480 images at 64 samples per pixel. Each mount also records a 1200 × 900 raw pinhole instance image with a 125° horizontal field of view. Configure blocking GPU readback as described in the repository's offscreen server instructions. Only one client should advance the world. HSS records raw PLY files and its own pose for each frame. [Fisheye ray tracing and synchronous readback](https://carla-ue5.readthedocs.io/en/latest/core_rt_lens/) · [Sensor reference](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/)

After starting CARLA, run these commands from the repository root. Substitute the actual recording directory.

```sh
.venv/bin/python data_recorder.py --profile pedestrian_occlusion
.venv/bin/python tests/validate_occlusion_recording.py raw_data/record_YYYY_MMDD_HHMM
.venv/bin/python tools/preview_recording.py raw_data/record_YYYY_MMDD_HHMM --occlusion --full
```

## Read the acceptance report

In `occlusion_acceptance.json`, `events` lists events satisfying all three phases with synchronized HSS returns on both sides of the occlusion. Frame intervals include both endpoints. `joint_before` and `joint_after` identify the last joint observation before occlusion and the first after reappearance. Partial visibility or sparse raster sampling can make short intervals uncertain. The check allows up to 10 such frames on either side. Leaving the field of view ends the event. The occlusion test uses the line segment from the camera to the torso center, the named vehicle's oriented box in that frame and at least 5 vehicle-class pixels in the 3 × 3 neighborhood of the projected torso. Full occlusion means the pedestrian occupies zero pixels in the independent instance image at its recorded resolution.

`frames` stores each pedestrian's world coordinates, visibility in each fisheye, projected box, instance pixel count, fraction inside the box and potential occluding vehicle ID. It also records the source PLY row numbers of above-ground HSS points inside the box. Each frame uses the current HSS coordinate system to transform world positions. Votes from multiple unambiguous observations bind instance codes to pedestrian actors one to one. Visibility checks use only observations inside both valid fields of view.

A separate check projects semantic boundaries from each instance frame into the actual RGB image using the calibration and measures the distance to the nearest brightness edge. For each camera, `rgb_boundary_alignment` reports the median distance and the fraction of boundary samples within 3 pixels. This tests scene geometry and cannot establish pedestrian identity.

The video predicts boxes from world tracks. The inset shows the raw RGB image from the same frame, so the viewer can inspect the region where the pedestrian is hidden. Orange points show measured returns inside the selected box, and the track lines come from world ground truth. The bottom color strip always represents the camera selected for the event and displays that camera's name.

## Live results

The 2026-12-04 recording `raw_data/record_2026_1204_2240` used the capture code and configuration from local commit `001a5cd`. The working tree included an offline validation script under development, and the manifest recorded that state and the YAML SHA-256. Both CARLA client and server were version 1.0. The 480 consecutive world frames 1495574–1496053 span 23.95 seconds between the first and last timestamps, or 24.00 seconds of playback at 20 Hz. All 6,240 sensor observations decoded. The maximum offset of any stream or pedestrian track from the master clock was 0 s.

The ego vehicle traveled 44.63 m. The named sedan and SUV traveled 98.79 m and 124.83 m respectively. Both additional background vehicles spawned successfully. Pedestrians 306 and 308 traveled 16.56 m and 18.30 m, spent 116 and 131 frames in the overlap between a crosswalk and driving lane, and stopped 0.45 m and 0.48 m from their destinations respectively. Both met the per-frame speed limit from start to stop.

The front and front-left cameras recorded 5 qualifying events, including different views of the same time interval. The longest event occurred in the front-left fisheye and involved pedestrian 308, rendered instance code 36768. Van 288 fully occluded the pedestrian for 71 frames (3.55 seconds), from 1495655 through 1495725. HSS recorded zero points inside the box in 63 of those frames and up to 68 returns in the remaining 8. The same instance reappeared in frame 1495730 at 7.80 seconds in the video. The reference detected 385 instance pixels, 84.42% of which projected inside the pedestrian box in the fisheye image. HSS recorded 81 returns inside the box in that frame.

All six fisheyes yielded scene boundary measurements in all 480 frames. Across cameras, the mean fraction of projected boundaries within 3 pixels of a measured RGB edge ranged from 91.61% to 96.67%. The complete `occlusion_preview.mp4` decoded to 576 H.264 frames at 1440 × 810 and 24 fps. After capture, the server returned to asynchronous mode and all vehicles, pedestrians, controllers and sensors created for this run were removed.
