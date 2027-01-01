# CARLA 1.0 controlled targets

[Chinese version](CONTROLLED_TARGETS_CN.md)

With a matching wheel and server, fix the simulation step. Save world frames, timestamps, raw payloads, effective settings, independent references and measurements for offline replay. Require a complete camera stream and clock errors ≤1 µs. [Camera criteria](SENSOR_CAMERAS.md) · [Radio criteria](SENSOR_LIDAR_NAV_V2X.md)

## Color panels and depth planes

Fix exposure, weather and pose. After warm-up, require ≥3 consecutive passes on each predefined 20×20 interior region. Each diffuse panel's intended channel median must lead both others by ≥20 levels (8-bit). For perpendicular planes, decode [24-bit depth](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#depth-camera) from RGB, low byte first, in meters. Median center error must be ≤0.10 m. Swapping R/B must fail red, blue and both planes.

[Town10HD_Opt, 817199–817206](#evidence-1). Production writers saved 8 RGB and 16 depth PNGs. Project the three box centers from above. Check the cube face with five independent rays and two coaxial depth cameras. [Raw PNG controls](#evidence-2)

| Reference | Measured | R/B swap |
| --- | --- | --- |
| R/G/B | Minimum leads 87.5 / 91 / 85 | Red and blue failed every frame |
| 5 m | 4.999698 m, max error 0.303 mm | 661.240 m |
| 15 m | 14.999689 m, max error 0.312 mm | 22.812 m |

## Occlusion between cars of the same class

With a fixed camera and two Tesla Model 3 cars, associate distinct world IDs to [instance codes](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#instance-segmentation-camera) (G + 256 × B) by geometry at first sight. The near car crosses laterally. Require ≥3 consecutive frames per phase, visible, fully hidden, then visible with the original code. Each visible interior must contain ≥100 pixels, ≥99% with class 14 and the expected code. While hidden the actor must remain in the snapshot with zero image pixels. Save poses, regions, rays and all transitions.

[Stock Low, frame 467101](#evidence-3) missed the far car despite five center and corner hits in an exposed 10×10 region. It went from zero pixels to 1,800 one frame later. [`-ExecCmds` alone](#evidence-4) reproduced the delay at 62385. [Masks](#evidence-5)

Both corrected runs used [all three settings](../config/rendering/visibility.ini) in a dedicated Unreal user directory on Linux Shipping Low. The 17 frames covered 4 visible, 2 entering, 5 hidden, 2 emerging, 4 visible. Purity was 100% and clock skew zero. [Swapped or copied codes](#evidence-6) failed at first reappearance. IDs below are far / near. Results apply to this setup and the combined settings.

| Run | World IDs | Stable codes | First return, pixels |
| --- | --- | --- | --- |
| [78373–78389](#evidence-7) | 25 / 26 | 1606 / 1689 | 78384 · 1,278 |
| [187987–188003](#evidence-8) | 28 / 29 | 1790 / 1873 | 187998 · 1,278 |

## V2X range

[`filter_distance`](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#v2x-sensors-blueprint-attributes) sets a ceiling. Sensitivity, propagation and CAM period still matter. Save both radios' settings and measure pose separation every frame. Allow ≥20 synchronous ticks per phase and enough transmission cycles. Require confirmed CAM and custom messages in both directions before and after leaving range. Require zero during stable separation above the limit. Log crossings, packets in flight, callbacks and queue drainage. Empty files cannot prove silence.

[Town10HD_Opt log](#evidence-9). Equal-height stations, WINNER, fixed CAM interval, no fading, 24 frames per phase at 0.1 s. Check CAM station IDs and custom sender, sequence, frame and bytes. Custom packets alternate text and binary (`0xff,0x00`) every frame. Counts matched in both directions.

| Limit (m) | Distance (m) | CAM per station | Custom per station |
| --- | --- | ---: | ---: |
| 35 | 34 | 14 | 24 |
| 35 | 36 | 0 | 0 |
| 35 | 34 | 15 | 24 |
| 37 | 36 | 14 | 24 |

[35 m run](#evidence-10), frames 1857703–1857774. Out of range from 1857727 for 24 frames. All four streams delivered a callback past the end. Custom delay ≤1 tick with no carryover. [37 m control](#evidence-11) restored reception at 36 m. [Out-of-range injections](#evidence-12) of a valid CAM and a custom packet matching the send log both failed. The geometric pilot lacked in-range positives, so only WINNER supports this conclusion.

## Rerun

Replay locally from the repository root without a server.

```sh
audit=raw_data/audits/controlled-targets-ujoaPu
.venv/bin/python tests/smoke_color_depth.py "$audit/color-depth/take03"
.venv/bin/python tests/smoke_vehicle_instance_occlusion.py "$audit/occlusion/take03"
.venv/bin/python tests/smoke_vehicle_instance_occlusion.py "$audit/occlusion/take04"
.venv/bin/python tests/smoke_v2x_range.py "$audit/v2x/record02" --inject-faults
.venv/bin/python tests/smoke_v2x_range.py "$audit/v2x/widen37"
```

For live occlusion, use an isolated render directory. Keep the original template because Unreal may rewrite its copy.

```sh
render_dir=$(mktemp -d)
install -D config/rendering/visibility.ini "$render_dir/Saved/Config/Linux/Engine.ini"
../CARLA_1.0/Carla-1.0-Linux-Shipping/CarlaUnreal.sh -RenderOffScreen -quality-level=Low -nosound -carla-rpc-port=3060 "-UserDir=$render_dir"
```

In another shell, use fresh output paths. Reserve each listed port for a dedicated server or run sequentially on one port. Cameras require rendering. V2X can run without it.

```sh
.venv/bin/python tests/smoke_vehicle_instance_occlusion.py raw_data/repeat-occlusion --record --port 3060
.venv/bin/python tests/smoke_color_depth.py raw_data/repeat-color-depth --record --port 3040
.venv/bin/python tests/smoke_v2x_range.py raw_data/repeat-v2x-35 --record --inject-faults --port 3080
.venv/bin/python tests/smoke_v2x_range.py raw_data/repeat-v2x-37 --record --widen-range --port 3080
```

## Local evidence

Paths start at `raw_data/audits/controlled-targets-ujoaPu/` on the capture host. Git excludes data and reports.

- <a name="evidence-1"></a>`color-depth/take03/acceptance.json`
- <a name="evidence-2"></a>`color-depth/negative_png_controls.json`
- <a name="evidence-3"></a>`occlusion/take01/failure.json`
- <a name="evidence-4"></a>`occlusion/take02/failure.json`
- <a name="evidence-5"></a>`occlusion/reappearance-comparison.png`
- <a name="evidence-6"></a>`occlusion/take03/raw_negative_controls.json`
- <a name="evidence-7"></a>`occlusion/take03/acceptance.json`
- <a name="evidence-8"></a>`occlusion/take04/acceptance.json`
- <a name="evidence-9"></a>`v2x/record02/measurements.csv`
- <a name="evidence-10"></a>`v2x/record02/acceptance.json`
- <a name="evidence-11"></a>`v2x/widen37/acceptance.json`
- <a name="evidence-12"></a>`v2x/record02/negative_controls.json`
