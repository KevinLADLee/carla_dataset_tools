# CARLA 1.0 ray-traced lens capture

[Chinese version](RT_LENS_CN.md)

## Acceptance criteria set before capture

Compare independent Town10HD_Opt drives with traffic, ClearNoon, seed 17, Epic offscreen blocking readback. Record 60 consecutive ticks at 20 Hz each. A uses six 640×480 Kannala–Brandt RGB cameras and HSS. B adds distance and instance at all six mounts.

- Require exit 0, complete manifests and 420/1,140 decoded observations. World, vehicle, indexes, poses and files must agree in order, count, frame and time (≤1 µs). Match dimensions, intrinsics and distortion at every mount and frame. Translation error ≤1 mm, rotation element error ≤0.0001.
- In B, require ≥99.9% sky agreement and median class boundary to RGB edge distance ≤3 px per view and frame. Require ≥100 front HSS samples per frame with median absolute error ≤0.15 m. Report adjacent views and costs without a speed gate. Preserve failures.

## Configuration and data access

Choose streams individually. Copy the [six-view](../config/examples/town10hd_rt_lens.yaml) calibration and mount across each triplet. Check [attributes](../config/sensor_attributes_1_0.json) against live blueprints. Optical axes point right, down and forward from top-left pixel coordinates. Scale fx,cx by width and fy,cy by height. Automatic fy uses pixel fx. Retain FOV calibration provenance.

| Blueprint | Disk and decoded observations |
| --- | --- |
| `sensor.camera.rt_lens` | BGRA8 PNG → uint8 RGB. Use 64 spp, denoising and AutomotiveHDR. |
| `sensor.camera.rt_lens_distance` | [ZST](RT_DISTANCE_STORAGE.md) or legacy NPY → H×W float32. [Ray length](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#ray-traced-lens-distance-camera) in meters, miss 100000. Use `valid` and reconstruct center + unit ray × length, never forward Z. |
| `sensor.camera.rt_lens_instance` | BGRA8 PNG → uint8 class R and uint16 [instance](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#ray-traced-lens-instance-camera) B×256+G. Keys apply within an episode only, independently of actor IDs. Sky (11,65535). |

Use 1 spp for geometry without denoising or RGB effects. Give the [reader](../core/rt_lens.py) explicit names. It checks calibration, poses, files and timing. Share `frame_groups()` across views. Use false color only for preview.

Run this in a notebook or script at the repository root. When prompted, paste the trusted [recording directory](#reproduce) containing `dataset_info.json`.

```python
from core.recording_reader import RecordingReader
from core.rt_lens import RTLens

run = RecordingReader(input("RT recording directory: ").strip())
ego = "ego_vehicle"
lens = RTLens(run, ego, "fisheye_front", "distance_front", "instance_front")
print(lens.camera_info)
for frame in run.frames(ego, lens.names, world=False):
    image = lens.read(frame.observations)
    print(image.frame, image.timestamp, image.rgb.shape, image.distance_m[image.valid].size)
```

## Reproduce

After [setup](USER_GUIDE.md#installation), run from the repository root with a ray-tracing GPU and ports 3470–3473 free. The [example](examples/scene.sh) records 19 streams, verifies all 60 frame groups and renders front distance and instance images side by side.

```sh
bash docs/examples/scene.sh lens
```

Open `preview.mp4` in the printed directory. The full regression below runs on ports 3710–3713, then 3720–3723. Run one command at a time and choose new output names when repeating.

The [A/B test](../tests/smoke_rt_lens.py) supports separate `--stage capture` and `--stage audit` on trusted archives with the same code and config. Check request hash, inventory and frames in `verified.json`. The [static test](../tests/smoke_rt_reference.py) uses the production writer. See [all-sensor checks](SENSOR_ACCEPTANCE.md#one-second-regression-for-all-supported-sensors).

```sh
uv run tests/smoke_rt_lens.py raw_data/lens-ab
```

```sh
uv run tests/smoke_rt_reference.py raw_data/lens-reference
```

```sh
uv run tests/smoke_all_sensors.py --port 3710
```

## Town10HD results

[Pixel checks](../tests/validate_rt_lens.py) on 2026-12-22, RTX 4090, `2cc5756`. [Criteria](#evidence-1) · [Checksums](#evidence-2)

- A 8615–8674 and B 9258–9317 passed with 0 µs skew and identical ego positions by relative step. Across 360 triplets, extrinsic differences and sky mismatches were both 0 (1,457,611 sky / 110,592,000 pixels). Of 10,621,868 boundaries, 91.68% lay within 3 px of a Canny edge. Worst median 1 px. Texture and shadows affect this measure.
- Reproject pixel centers every 4 px through front, left-front, left-rear, rear, right-rear, right-front and back to front. Match 1,873,935 same-instance samples in overlaps. Worst median 5.63 mm, P95 9.17 cm. This checks only overlapping surfaces.

[Report](#evidence-3) · [Pixels](#evidence-4) · [Frame 9288](#evidence-5) · [Preview](#evidence-6)

### HSS and camera viewpoints

Transform HSS into the front optical frame with measured poses. Recompute range from the lens. Require a full 3×3 same-class, same-instance neighborhood with no misses and spread ≤max(0.20 m, 6% of center range). Keep outliers. Compare nearest pixels unless noted.

| Subset | Samples | Min/frame | Worst median | Worst P95 | Within 15 cm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Interior | 1,727,901 | 27,228 | 6.76 cm | 15.87 m | 65.57% |
| Nearest return per pixel | 1,208,838 | 19,265 | 4.30 cm | 10.44 m | 70.35% |
| Road | 237,762 | 2,698 | 6.30 cm | 13.75 cm | 98.16% |
| Road, bilinear | 237,762 | 2,698 | 1.02 mm | 2.55 mm | 99.98% |

All frames passed, pooled median 4.56 cm and P95 10.08 m. At 2.49 m separation visibility differs. Where HSS measured vehicles >1 m farther than the camera, 92,015/92,082 rays crossed a [world box](#evidence-7) first. Buildings accounted for 181,680/194,287 nearer by >1 m. Boxes suggest occlusion without proving it. Materials and collision surfaces need independent checks. Prefer co-located geometry for dense labels and preserve raw HSS.

### Controlled reference

[Frames 50–53](#evidence-8) used `world.cast_ray` and 9×9 regions on a 5 m plane. Center, 15.30° and 24.37° predictions were 5.000, 5.184 and 5.489 m. Worst median error 0.0012 mm reflects simulator arithmetic. Two 9×9 car regions retained keys 1627/1710 (actors 50/51) throughout. All 20×20 sky pixels matched.

### Cost

Historical 3 s NPY measurements. Current [ZST](RT_DISTANCE_STORAGE.md) takes about 498 MB for B. [A](#evidence-9) · [B](#evidence-10)

| Metric | A | B |
| --- | ---: | ---: |
| Cold run, s | 114.85 | 120.19 |
| Tick median/P95, ms | 22 / 24 | 22 / 24 |
| Wait + save, ms | 1,060.14 / 1,116.11 | 1,122.46 / 1,184.52 |
| Combined, ms | 1,082.90 / 1,137.56 | 1,144.39 / 1,209.04 |
| Frames/s | 0.905 | 0.854 |
| VRAM median/peak, MiB | 14,164 / 14,338 | 16,126 / 16,154 |
| Peak with startup, MiB | 18,464 | 20,371 |
| Disk MB / GB per simulated hour | 298.67 / 358.4 | 746.59 / 895.9 |

Median +5.68%, throughput −5.64% including readback and I/O. Whole-card VRAM sampled every 0.5 s during frames 1–59. Distance 442.48 MB (530.84 GB/h raw), instances 22.70 MB. RGB varies (214.78/195.17 MB).

### Automated regression

[Smoke](../tests/fixtures/all_sensors.yaml) uses focal length 256 px, center (320,240), FOV 170°. [Town02_Opt](#evidence-11) 10079–10098 and [replay](#evidence-12) matched, 17 types, 20 streams, 400 observations, 6,144,000 pixels, no skew, pose or sky mismatch. `--verify-only` checks current config hashes. Use `tools/verify_recording.py` with archived configs for older runs.

[Rejected](#evidence-13) float64, NaN, one-frame skew, sky conflict, 3 mm shift, bad principal point and bad instance metadata. 492 files unchanged. [432 tests](#evidence-14) passed. [Profiles](../tests/smoke_sensor_profiles.py) covered 13 configs, four maps, 106 observations, median fisheye-to-pinhole reprojection 1.45 px. [Log](#evidence-15) · [15 types, 360 observations](#evidence-16)

## Local evidence

Local files under `raw_data/audits/rt_lens_20261222/`, excluded from Git.

- <a name="evidence-1"></a>original criteria — `criteria.md`
- <a name="evidence-2"></a>input checksums — `final.sha256`
- <a name="evidence-3"></a>Report for both runs — `comparison/report.json`
- <a name="evidence-4"></a>Metrics by frame and mount — `comparison/triplets/pixels.json`
- <a name="evidence-5"></a>Six views at frame 9288 — `triplets.png`
- <a name="evidence-6"></a>Distance and instance preview — `preview.mp4`
- <a name="evidence-7"></a>review by target label and world bounding box — `diagnose/town10hd.json`
- <a name="evidence-8"></a>fixed rig results — `reference/result.json`
- <a name="evidence-9"></a>Run A timings — `comparison/baseline/metrics.json`
- <a name="evidence-10"></a>Run B timings — `comparison/triplets/metrics.json`
- <a name="evidence-11"></a>one-second Town02_Opt recording — `all/report.json`
- <a name="evidence-12"></a>offline verification — `all/replay.json`
- <a name="evidence-13"></a>all seven negative cases — `controls.json`
- <a name="evidence-14"></a>full unit suite — `final_unit.log`
- <a name="evidence-15"></a>Live log — `profiles.log`
- <a name="evidence-16"></a>Earlier offline verification of 15 types and 360 observations — `replay15.json`
