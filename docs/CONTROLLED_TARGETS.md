# CARLA 1.0 checks for color panels, depth planes, vehicle occlusion and radio range

[Chinese version](CONTROLLED_TARGETS_CN.md)

## Criteria set before capture

Use the CARLA 1.0 server with its matching wheel and a fixed simulation step. For each frame, retain the world frame ID, simulation time, raw sensor payloads, effective configuration, independent ground truth and measurements. Cameras producing dense images must deliver every frame with a measurement timestamp within 1 µs of the world clock. Each result must be independently reproducible from disk. The thresholds below come from the [camera criteria](SENSOR_CAMERAS.md) and [radio criteria](SENSOR_LIDAR_NAV_V2X.md).

| Test | Independent reference and pass criteria | Negative controls |
| --- | --- | --- |
| RGB color panels | Use red, green and blue diffuse panels at known positions. Fix weather, exposure and camera pose. Sample a predefined 20×20 interior region on each panel. For at least 3 consecutive frames after warm-up, the intended channel's median on each panel must exceed both other channel medians by ≥20 levels on an 8-bit scale in every frame. | Swapping R and B must fail the red and blue checks on every frame. |
| Depth planes | Place planes perpendicular to the optical axis at independently established distances of 5 m and 15 m. At each distance, decode the raw 24-bit PNGs for at least 3 consecutive frames after warm-up. In every frame, the median depth of the central 20×20 pixels must differ from the distance from the optical center to the plane by ≤0.10 m. Save the pose, reference distance and error for each frame. | Swapping R and B must fail both distance checks. |
| Occlusion between cars of the same class | Use two cars with distinct world actor IDs. Define interior ROIs independently from known camera and vehicle geometry. Require at least 3 consecutive frames with both cars visible, 3 with the target fully occluded and 3 with both cars visible again. When visible, each car must have an ROI of ≥100 pixels. At least 99% must carry both vehicle class 14 and that car's instance code. The two codes must differ. During full occlusion, the target must remain in the world snapshot with 0 visible pixels in the instance image. The same world actor must recover the same instance code after occlusion. Retain every transition frame. | Copying the other car's code onto the target or swapping identities at reappearance must fail. |
| V2X range | Test native CAM and custom messages separately. Fix and export the effective distance threshold and radio settings at both stations. Compute separation from world poses at every frame. Run in range, out of range and back in range for at least 20 synchronized ticks per segment, allowing enough time for protocol transmission cycles. Every out-of-range frame must exceed the distance threshold. Both stations must receive identifiable peer messages in both near segments. No messages should arrive during the stable out-of-range interval. Custom senders continuously transmit identifiable payloads containing sender, sequence number and send frame. Check station IDs for CAM. Save the first frame across each boundary, transmission and reception logs, callback status and evidence that queues drained. Report packets in flight across boundaries separately. | Injecting an apparently valid peer packet into a copy of an out-of-range frame must fail. Distinguish missing reception in range, unexpected delivery out of range and packets already in flight at a crossing. Empty output files alone cannot establish a pass. |

Decode depth by combining red, green and blue from least to most significant byte into a 24-bit integer, then scaling to meters. Instance codes use G as the low byte and B as the high byte. Match codes to actors in the Python world through geometric projection. The radio test checks the upper distance limit defined by `filter_distance`. Reception inside that limit also depends on receiver sensitivity, propagation model and CAM transmission period. [Official depth encoding](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#depth-camera) · [Official instance encoding](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#instance-segmentation-camera) · [Official V2X parameters](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#v2x-sensors-blueprint-attributes)

## Live results

### Color panels and depth planes

In Town10HD_Opt, we applied pure red, green and blue diffuse textures to flat faces of three cardboard boxes using the CARLA Python API. A fixed overhead camera viewed regions selected by projecting the geometric centers. Two depth cameras faced a planar cube face along the same optical axis. Five world rays independently verified the reference plane. All three cameras used the project's production writers. We decoded 8 RGB PNGs and 16 depth PNGs frame by frame over world frames 817199–817206. [Per-frame colors, projections, depths and channel controls](#evidence-1) · [Recheck after swapping R and B in three raw PNGs](#evidence-2)

| Measurement | Result |
| --- | --- |
| Minimum lead of each target channel over the others for red, green and blue | The margins were 87.5, 91 and 85 levels, respectively. All 8 frames passed. Swapping red and blue failed the red and blue panels on every frame. |
| 5 m reference plane | Central region median of 4.999698 m, maximum error of 0.303 mm. Swapping R and B yielded 661.240 m. |
| 15 m reference plane | Central region median of 14.999689 m, maximum error of 0.312 mm. Swapping R and B yielded 22.812 m. |

### Occlusion between cars of the same class

A fixed instance camera viewed two Tesla Model 3 vehicles. The nearer car moved laterally, completely blocked the farther car and then moved clear on the other side. Each frame retained the world snapshot for both cars, camera pose, predefined interior body regions and world rays. Each 17-frame run covered 4 frames with both cars visible, 2 entering occlusion, 5 fully occluded, 2 beginning to reappear and 4 with both cars visible again. Geometry established the instance code on the first visible frame of each run. All subsequent checks used that same code.

The default Low renderer omitted the farther car at frame 467101. Rays from the center and four corners of a geometrically exposed 10×10 region all hit that car. Yet it occupied 0 pixels in the entire instance image, appearing with 1,800 pixels only on the next frame. A separate run that supplied render settings only through the `-ExecCmds` launch argument reproduced the issue at frame 62385. [Default render mismatch](#evidence-3) · [Launch argument control](#evidence-4) · [Raw instance masks under both render settings](#evidence-5)

Loading three occlusion culling settings from a dedicated Unreal user directory produced two passing runs on the same trajectory, including every transition frame. The table lists world IDs and instance codes in far / near order. Both runs achieved 100% purity in the visible interior regions and a maximum camera-to-world clock offset of 0. Swapping the cars' codes in the first reappearance PNG or copying the nearer car's code to the farther car failed verification at that frame. These results apply to the local Linux Shipping build, the Low preset and this two-car camera setup. The test evaluated all three settings together. [Configuration template](../config/rendering/visibility.ini) · [Fault injection in raw PNGs](#evidence-6)

| World frames | World IDs | Instance codes before and after occlusion in the same run | Full occlusion | First reappearance |
| --- | --- | --- | --- | --- |
| [78373–78389](#evidence-7) | 25 / 26 | 1606 / 1689 | 5 consecutive frames, 0 pixels for the far car | Frame 78384, 1,278 pixels for the far car |
| [187987–188003](#evidence-8) | 28 / 29 | 1790 / 1873 | 5 consecutive frames, 0 pixels for the far car | Frame 187998, 1,278 pixels for the far car |

### V2X communication range

Two vehicles in Town10HD_Opt were at the same elevation. Each carried a native CAM radio and a custom transceiver. We used the WINNER propagation model with a fixed CAM interval, zero fading and a 0.1 s world step. We recovered station separation from snapshots for each 24-frame segment. Custom radios transmitted every frame, alternating between text and binary data containing `0xff,0x00`. We checked each message against its station ID, send sequence number, simulation frame and original bytes. The table reports messages each station received from its peer. We checked both directions independently and obtained identical counts. [Per-frame distances and reception log](#evidence-9)

| Native distance threshold | Station separation | CAM per receiver | Custom messages per receiver |
| --- | --- | ---: | ---: |
| 35 m | 34 m, initially in range | 14 | 24 |
| 35 m | 36 m, out of range | 0 | 0 |
| 35 m | 34 m, back in range | 15 | 24 |
| 37 m | 36 m, same-position positive control | 14 | 24 |

The 35 m run covered frames 1857703–1857774. Frame 1857727 was the first out of range. All four receivers recorded no peer messages for 24 consecutive frames. Bidirectional communication resumed on returning to range. Each of the four ordered native streams received a callback beyond the final frame, closing the reception window. The maximum custom packet delivery delay was 1 tick. Neither transition carried a custom packet from the previous segment. Verification detected both a valid peer CAM and a custom message matching the transmission log when injected separately into out-of-range frames. An earlier pilot with equal station heights and the geometric propagation model failed to establish positive in-range reception. The range conclusions use the WINNER recording with confirmed reception in both directions. [Main 35 m run](#evidence-10) · [37 m positive control](#evidence-11) · [Both out-of-range fault injections](#evidence-12)

## Rerun the tests

Use the matching virtual environment from the repository root. After the server shuts down, the following commands recompute results from the complete raw recordings.

```sh
audit=raw_data/audits/controlled-targets-ujoaPu
.venv/bin/python tests/smoke_color_depth.py "$audit/color-depth/take03"
.venv/bin/python tests/smoke_vehicle_instance_occlusion.py "$audit/occlusion/take03"
.venv/bin/python tests/smoke_vehicle_instance_occlusion.py "$audit/occlusion/take04"
.venv/bin/python tests/smoke_v2x_range.py "$audit/v2x/record02" --inject-faults
.venv/bin/python tests/smoke_v2x_range.py "$audit/v2x/widen37"
```

For another two-vehicle capture, launch a rendering server with its own user directory. Retain the repository template as the launch input because Unreal may rewrite settings in the generated directory on exit.

```sh
render_dir=$(mktemp -d)
install -D config/rendering/visibility.ini "$render_dir/Saved/Config/Linux/Engine.ini"
../CARLA_1.0/Carla-1.0-Linux-Shipping/CarlaUnreal.sh -RenderOffScreen -quality-level=Low -nosound -carla-rpc-port=3060 "-UserDir=$render_dir"
```

Run the following commands in another terminal. Use a fresh output directory for each run. Set `--port` to the dedicated server's RPC port. Sequential runs can reuse that port. Camera tests require rendering. V2X can use a separate server with rendering disabled.

```sh
.venv/bin/python tests/smoke_vehicle_instance_occlusion.py raw_data/repeat-occlusion --record --port 3060
.venv/bin/python tests/smoke_color_depth.py raw_data/repeat-color-depth --record --port 3040
.venv/bin/python tests/smoke_v2x_range.py raw_data/repeat-v2x-35 --record --inject-faults --port 3080
.venv/bin/python tests/smoke_v2x_range.py raw_data/repeat-v2x-37 --record --widen-range --port 3080
```

## Local evidence

Paths are relative to the repository root on the capture machine. Git excludes recordings and generated reports.

- <a name="evidence-1"></a>Per-frame colors, projections, depths and channel controls — `raw_data/audits/controlled-targets-ujoaPu/color-depth/take03/acceptance.json`
- <a name="evidence-2"></a>Recheck after swapping R and B in three raw PNGs — `raw_data/audits/controlled-targets-ujoaPu/color-depth/negative_png_controls.json`
- <a name="evidence-3"></a>Default render mismatch — `raw_data/audits/controlled-targets-ujoaPu/occlusion/take01/failure.json`
- <a name="evidence-4"></a>Launch argument control — `raw_data/audits/controlled-targets-ujoaPu/occlusion/take02/failure.json`
- <a name="evidence-5"></a>Raw instance masks under both render settings — `raw_data/audits/controlled-targets-ujoaPu/occlusion/reappearance-comparison.png`
- <a name="evidence-6"></a>Fault injection in raw PNGs — `raw_data/audits/controlled-targets-ujoaPu/occlusion/take03/raw_negative_controls.json`
- <a name="evidence-7"></a>78373–78389 — `raw_data/audits/controlled-targets-ujoaPu/occlusion/take03/acceptance.json`
- <a name="evidence-8"></a>187987–188003 — `raw_data/audits/controlled-targets-ujoaPu/occlusion/take04/acceptance.json`
- <a name="evidence-9"></a>Per-frame distances and reception log — `raw_data/audits/controlled-targets-ujoaPu/v2x/record02/measurements.csv`
- <a name="evidence-10"></a>Main 35 m run — `raw_data/audits/controlled-targets-ujoaPu/v2x/record02/acceptance.json`
- <a name="evidence-11"></a>37 m positive control — `raw_data/audits/controlled-targets-ujoaPu/v2x/widen37/acceptance.json`
- <a name="evidence-12"></a>Both out-of-range fault injections — `raw_data/audits/controlled-targets-ujoaPu/v2x/record02/negative_controls.json`
