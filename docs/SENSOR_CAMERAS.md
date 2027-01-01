# CARLA 1.0 camera acceptance

[Chinese version](SENSOR_CAMERAS_CN.md)

Reconstruct Python callbacks from closed recordings using [release encodings](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md). Scene thresholds below are project requirements.

## Per-frame decoding

From `sensor_index.csv` read world frame F (ten digits), simulation seconds and relative paths. [Check](../core/verification/cameras.py) blueprint, sensor ID, dimensions, metadata and `camera_info.csv` against JSON. Load PNGs via OpenCV `IMREAD_UNCHANGED` as H×W×4 uint8 BGRA. For pinhole cameras, `fx = fy = W / (2 tan(fov / 2))` with horizontal FOV in radians.

In [full_sensors_test](../tests/smoke_sensor_profiles.py) co-located DVS and RGB must share resolution, FOV, intrinsics and poses within 1e-5 per transform element. DVS uses `pose_axes: x_right_y_down_z_forward`. Legacy files lacking this and calibration permit event checks, but convert forward/left/up body axes before projection.

On 2026-12-14 Town03_Opt frames 1586992–1586994 yielded 597,466 events. [DVS](#evidence-1) and [RGB](#evidence-2) both used 1920×1080, focal length 960 px and center (960,540), with zero pose, extrinsic or time differences. Town02_Opt replay reproduced every byte of 2,331,019 events in 42 callbacks.

| `sensor.camera.` suffix | Files and checks |
| --- | --- |
| [rgb](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#rgb-camera) | Lossless `F.png`. Verify channel type and count. Exposure and weather affect color. |
| [depth](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#depth-camera) | `F.png` stores 24 bits. Meters = `1000 × (R + 256 G + 65536 B) / 16777215`. Any byte order fits 0–1000. Check known bytes and planes. |
| [semantic_segmentation](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#semantic-segmentation-camera) | Save R labels in `raw/F.png` before applying `CityScapesPalette` to make `F.png`. Match every pixel via `<name>_raw_file` and `<name>_file`. |
| [instance_segmentation](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#instance-segmentation-camera) | `F.png` carries class R and uint16 key `G + 256 × B`. Cross-run identity needs independent validation. |
| [optical_flow](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#optical-flow-camera) | Check `raw/F.npy` for finite H×W×2 float32 (u,v) in [−2,2]. At the current pixel, [convert](../core/optical_flow.py) to current minus previous position using `(u × W / 2, −v × H / 2)`, right/down positive. Compare `F.png` (two bytes per component) within `4/65535` plus rounding. |
| [dvs](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#dvs-camera) | One `F.npy` per callback. Packed 13-byte records contain in-bounds uint16 x,y, int64 simulation ns t and Boolean pol (1 brightening, 0 darkening). Times must be nonnegative, nondecreasing and no later than measurement within rounding. Empty packets give zero rows. Silence on static or first frames cannot rule out packet loss. |
| [rt_lens](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/ref_sensors.md#ray-traced-lens-camera) | `F.png`. Verify model, distortion and calibration source. Multiply fx,cx by W and fy,cy by H. Automatic fy takes pixel fx. Record FOV if derived from it. |
| [rt_lens_distance](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#ray-traced-lens-distance-camera) | [Lossless](RT_DISTANCE_STORAGE.md) `F.zst` with raw digest, or legacy `F.npy`. H×W float32 ray lengths in meters. Require median error ≤0.15 m on central and off-axis planes. Miss 100000 m. |
| [rt_lens_instance](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#ray-traced-lens-instance-camera) | `F.png` uses the same class/key encoding within an episode. Sky (11,65535). Two same-class vehicles need distinct keys stable over four frames, ≥99% of interior pixels per vehicle. |

[RT triplets](RT_LENS.md) share calibration and optical axes. The [palette](../core/semantic_palette.py) maps camera R and LiDAR ObjTag to [classes](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/LibCarla/source/carla/rpc/ObjectLabel.h) 0–29 and [RGB](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/LibCarla/source/carla/image/CityScapesPalette.h). Pedestrians 12 = (220,20,60), Rock 29 = (180,130,70). Reject out-of-range labels including query wildcard Any 255.

[Palette tests](../tests/test_semantic_palette.py) cover 30 enum names, RGB checksum, viewers and BEV. In overlaps select maximum tile weight, breaking ties in grid order. Four Town02_Opt tiles at 416×416 combined reduced off-palette pixels from 4,147 to 0.

## Controlled scenes

Fix map, poses, exposure, weather and timestep. Save attributes, resolution, warmup, frame IDs and reference regions. Require three consecutive post-warmup samples for static checks. Record these separately from file validation.

| Camera | Pass condition and negative control |
| --- | --- |
| RGB | On each diffuse primary patch, 20×20 interior median must lead both other channels by ≥20 levels. Swapping R/B must fail red and blue. |
| Depth | Frontal planes at 5 and 15 m, central 20×20 median error ≤0.10 m. Reject swapped R/B. Test zero, full scale and mixed bytes. |
| Semantic | Trim 3 px from road (1) and car (14) boundaries. Require ≥100 pixels each, ≥99% correct. Reject one wrong preview pixel. Palette agreement alone cannot verify class. |
| Instance | Two cars, ≥100 interior pixels each. Require ≥99% class 14 with a common key per car. Reject duplicated keys. |
| Flow | Static high-contrast interior median <0.5 px. After the first frame compare 5–20 px horizontal and vertical moves separately against ≥12 unoccluded RGB matches. Median vector error <2 px. Reject swapped components or reversed sign. |
| DVS | Fixed thresholds, no threshold noise. Repeat dark→light→dark three times. Require ON then OFF in every corresponding window. Reject reversed polarities. Count static events, callbacks and missing windows separately. |
| [Fisheye](../tests/smoke_sensor_profiles.py) | Co-locate `fisheye_hss` and pinhole views of static, textured, unobstructed surfaces. Kannala–Brandt projection needs ≥12 matches under 3 px and overall median <3 px. Reject a 20 px principal point shift. |

## Reproduce

Run the [offline encoding tests](../tests/test_camera_acceptance.py) from the repository root. Use the [all-sensor test](SENSOR_ACCEPTANCE.md#all-sensor-smoke-test) to check a recording against its original `capture.yaml`.

```sh
uv run -m unittest -v tests.test_semantic_palette tests.test_camera_acceptance
```

**Terminal 1.** Reserve ports 2000–2003 and Traffic Manager port 8000. Start a dedicated server and wait for `Ready`.

```sh
uv run docs/examples/server.py
```

**Terminal 2.** Run these tests one at a time. They switch maps and need exclusive recording access. Press Ctrl+C in terminal 1 when finished.

```sh
uv run tests/smoke_sensor_profiles.py
uv run tests/smoke_sensor_reference.py
```

The [road test](../tests/smoke_sensor_reference.py) checks five [rays](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/python_api.md#carla.World.cast_ray) at Town01_Opt spawn 1. Mount 6 m above the road, record six frames across nine streams and inspect the final three central 20×20 areas. Apply depth and static flow limits, ≥99% road in both masks and the same minimum for the dominant instance. Check LiDAR height and tags, GNSS [projection](https://github.com/carla-simulator/carla/blob/3ea166118d2c3c094b13b15c5b7a66a9a279998d/Docs/python_api.md#carla.Map.transform_to_geolocation) and level east-facing IMU.

- `raw_data/record_2026_1130_2256` passed 54 observations. Frames 3437785–3437787 had 0.315 mm depth error, 100% road and dominant instance, zero flow, three LiDAR height P95s of 0.000954 mm. Downward HSS (30°, 32 channels, 0.25°) used local +X and 2,044 of 3,840 returns within radius 0.9 m. GNSS horizontal error 0, vertical <0.001 mm. Gravity error <0.000001 m/s² and gyro norm 0 rad/s. These measure simulator consistency.
- Legacy `raw_data/record_2026_1130_2203` and its `_1` sibling passed three sampled frames for RGB, depth, instance, DVS and fisheye. Palette and quantized PNGs cannot replace missing raw semantics and flow. Town10HD_Opt passed color and plane tests. Low missed first reappearance after occlusion. [Corrected settings](CONTROLLED_TARGETS.md) passed twice. [Flow and DVS](CONTROLLED_MOTION.md) passed RGB checks.

## Live optical flow

Look down from Town02_Opt spawn 25 at 640×480, step 0.05 s. Move both cameras in one synchronous batch. Separate commands once caused about 10 px error. Move left, right, down and up for four frames each at about 10 px per step. Use RGB-only interior tracks with round-trip error <0.5 px.

2026-12-05 frames 514389–514411. Seven static frames had zero median flow. The 16 moving frames had 171–177 matches each (2,803 total), worst median endpoint error 0.6051 px. Swapping axes gave ≥13.66 px and reversing signs ≥19.32 px. Inspect `motion_flow_acceptance.json` and `motion_flow_tracks.csv`.

Run in a second terminal while the dedicated server above is running. This command creates and verifies a new recording. For offline replay, replace `--output-root raw_data/flow_reference` with `--verify` followed by the directory containing the report.

```sh
uv run tests/smoke_motion_flow.py --output-root raw_data/flow_reference
```

<a name="surround-view-and-ipm"></a>

## Surround fisheye and ground IPM checks

- Use `surround_demo`, Tesla Model 3, six moving views spaced 60° apart for 180 frames. Match PNGs, calibration, poses, absolute frames and master clock within 1 µs. All corner pixel centers must lie inside the lens. Use [170° FOV](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#ray-traced-lens-camera), half-angle 85°, focal length 256 px. Default 90° repeats outer textures with explicit focal length.
- Project 20×20 m at vehicle z=0, front at the top and vehicle left on the left, 4 cm/px. Mask vehicle and unseen ground transparent. Weight by angle and image boundary. Invalid pixels cannot vote or count. In the 3–8 m annulus require ≥98% coverage and ≥70% overlap. Raised objects introduce parallax.
- Sample 19 evenly spaced frames against independent synchronized overhead pinhole images. Limit depth to within 5 cm of the plane. Use bidirectional normalized correlation over 88 cm at 4 cm resolution. Require ≥12 matches in at least one frame per third, median displacement ≤15 cm for every qualifying frame. Require ≥3 cumulative matches and the same median limit per adjacent seam and per camera ≥60° off-axis. Report sparse counts.

Run this example separately with a ray-tracing GPU and ports 3700–3703 free. It starts and stops its own server, records the surround cameras, verifies every frame and writes the IPM checks to `surround_acceptance.json`.

```sh
bash docs/examples/sensors.sh surround
```

`raw_data/record_2026_1202_0138`, `06c8b71`, RTX 4090 Epic, Town10HD_Opt frames 710266–710445. Over 40.53 m all 1,080 times matched. Coverage 100%, overlap 76.63%. Of 649 overhead matches, 17 frames qualified (worst median 8.94 cm), two had nine each. Seams yielded 691 matches at 0–4 cm, off-axis 121 at 4.0–5.7 cm. Zero means same pixel. See `surround_acceptance.json`, `preview.mp4` and `ipm/index.csv`.

## Local evidence

Paths are relative to the repository root on the capture machine. Git excludes recordings and generated reports.

- <a name="evidence-1"></a>DVS calibration — `raw_data/record_2026_1214_2348_1/ego_vehicle/camera_dvs/sensor_metadata.json`
- <a name="evidence-2"></a>RGB calibration — `raw_data/record_2026_1214_2348_1/ego_vehicle/camera_rgb/sensor_metadata.json`
