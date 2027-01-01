# Recording ray-traced lens streams together in CARLA 1.0

[Chinese version](RT_LENS_CN.md)

## Acceptance criteria set before capture

1. Support `sensor.camera.rt_lens`, `sensor.camera.rt_lens_distance` and `sensor.camera.rt_lens_instance` in the configuration, production recorder, manifest, offline reader and per-frame checks. All three streams share lens calibration and optical coordinates. Store raw ray lengths in meters as an H×W float32 array, preserving the 100000 m miss value. Keep instance images in BGRA8 and read the semantic label from R and the instance key from B×256+G. Use the key for association only within the recording. It is distinct from the Python actor ID. Never process distance or instance data as ordinary color images.
2. Record two independent runs with a moving ego vehicle and traffic in Town10HD_Opt, using ClearNoon and seed 17. Each run spans 60 consecutive ticks at 20 Hz (3 simulated seconds). Run A uses six 640×480 Kannala–Brandt ray-traced RGB cameras and HSS. Run B adds six distance and six instance cameras at matching poses. Use 64 spp, denoising and AutomotiveHDR for RGB, and 1 spp with denoising disabled for both geometry streams. Use Epic quality, off-screen rendering and blocking readback. For each run, report elapsed time from cold start, distributions of per-frame tick and write times, throughput, GPU memory, actual disk usage and projected storage per simulated hour. There is no speed threshold.
3. Require exit code 0 and a complete manifest. Decode all 420 and 1,140 observations frame by frame. Frame numbers must match across the world, vehicles, stream indexes, poses and files. Allow at most 1 microsecond of timestamp skew and no missing, duplicate or out-of-order frames. For each of the six mounts, compare intrinsics, distortion, dimensions and extrinsics across the three streams on every frame. Allow at most 1 mm of translation error and 0.0001 difference per rotation matrix element.
4. Check every pixel at every mount on every frame of run B. Compare distance misses with the sky marker (11, 65535), report the mismatch count and require at least 99.9% agreement. For each mount and frame, the median distance from semantic boundaries in the instance image to the nearest RGB edge must be at most 3 pixels. Independently check scene geometry by projecting valid HSS points into the front lens on the same frame. Compare ray lengths inside solid objects away from occlusions and distance discontinuities. Require at least 100 samples and a median absolute error of at most 0.15 m per frame. Also reproject the distance maps between adjacent views at all six mounts and report valid sample counts and errors. Document the filters and the limitations around sky, boundaries and transparent objects.
5. Update the automated one-second test to cover all 17 registered types, 20 streams and 400 observations, including offline verification. Add negative cases for invalid distance formats, incorrect instance encoding and mismatched calibration, then run the full unit suite. Retain evidence of failures and distinguish server behavior, implementation defects and unmet criteria.

## Configuration and data access

The [six-camera example](../config/examples/town10hd_rt_lens.yaml) uses one YAML anchor for the lens model, intrinsics, distortion and field of view. At each mount the RGB, distance and instance cameras share a transform. Select only the streams you need. A single sensor can be recorded and verified independently. Check the [release attribute table](../config/sensor_attributes_1_0.json) and the live blueprints for supported lens attributes.

| Stream | Storage | Reader output |
| --- | --- | --- |
| `sensor.camera.rt_lens` | Lossless BGRA8 PNG | `rgb` is an H×W×3 uint8 array in RGB order. High-quality RGB defaults to 64 spp, denoising and AutomotiveHDR. |
| `sensor.camera.rt_lens_distance` | [Lossless per-frame ZST](RT_DISTANCE_STORAGE.md) decoded as float32, with legacy NPY support | `distance_m` is the Euclidean distance along the lens ray in meters. Filter out misses with `valid`. Recover the 3D point by adding the unit ray times the distance to the optical center. Treating the value as pinhole depth Z gives incorrect results. |
| `sensor.camera.rt_lens_instance` | Lossless BGRA8 PNG | `semantic` is uint8 and `instance` is uint16. The reader derives `sky` independently from the semantic and instance channels. Do not match instance keys directly to world vehicle IDs. |

The official definitions of [distance](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#ray-traced-lens-distance-camera) and [instance](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#ray-traced-lens-instance-camera) both use primary rays. Geometry streams require 1 spp with denoising off. Omit RGB postprocessing options from geometry cameras. Pixel coordinates start at the upper left. The optical axes point right, down and forward. For explicit calibration, scale `fx,cx` by width and `fy,cy` by height. An automatic `fy` takes the pixel value of `fx`. Automatic field-of-view mode records the source of calibration.

```python
from core.recording_reader import RecordingReader
from core.rt_lens import RTLens

run = RecordingReader(recording_directory)
ego = "ego_vehicle"
lens = RTLens(run, ego, "fisheye_front", "distance_front", "instance_front")
print(lens.camera_info)
for frame in run.frames(ego, lens.names, world=False):
    image = lens.read(frame.observations)
    print(image.frame, image.timestamp, image.rgb.shape, image.distance_m[image.valid].size)
```

The [combined reader](../core/rt_lens.py) checks the lens and mount pose at binding time, then validates files, frame numbers, timestamps and measured extrinsics for all three streams at read time. Iterate over `RecordingReader.frame_groups()` to reuse the indexes and world objects across multiple mounts. Specify camera pairs explicitly. The names in the example are optional. To preview the streams, pass `--primary distance_front --secondary instance_front` to `tools/preview_recording.py`. Log scales and false colors are for display only.

## Reproduction and evidence

Configure the release package as described in [AGENTS.md](../AGENTS.md). Use a fresh output directory and four consecutive free ports. Run one rendering server at a time. For the 19 raw streams alone, run `.venv/bin/python data_recorder.py --config config/examples/town10hd_rt_lens.yaml --launch-server`. Use the commands below for the A/B comparison, physical reference and all-sensor regression.

```sh
set -e
py=.venv/bin/python
out="raw_data/rt-lens-$(date +%Y%m%d-%H%M%S)"
"$py" tests/smoke_rt_lens.py "$out" --port 3710
"$py" tests/smoke_rt_reference.py "$out/reference" --port 3720
"$py" tests/smoke_all_sensors.py --port 3710 --output "$out/all"
```

The [Town10HD script](../tests/smoke_rt_lens.py) generates both inputs from one request. Run A omits only the new geometry streams. You can run `--stage capture` and `--stage audit` separately. The audit reads a trusted local archive, checks the request hash, sensor inventory and frame numbers, then writes `verified.json` per run, per-frame metrics in `triplets/pixels.json` and a combined `report.json`. Use the same code and configuration to recheck this batch. The [physical reference script](../tests/smoke_rt_reference.py) builds separate static targets, uses the production writer and saves `result.json`. See the [individual checks](SENSOR_ACCEPTANCE.md#one-second-regression-for-all-supported-sensors) for the all-sensor script.

### Pixel checks

- The [per-frame geometry check](../tests/validate_rt_lens.py) compares distance misses with instance sky markers across all pixels. To measure alignment, it finds the nearest RGB Canny edge for each pixel where the semantic class changes in the corresponding instance image. Textures, shadows, antialiasing and occlusion boundaries all affect this metric. It cannot isolate camera calibration error.
- Invert the Kannala–Brandt model on a 4-pixel grid at each mount. Multiply each unit ray by its distance, then use the optical poses to transform the point into the next camera. Compute distance residuals on surfaces with matching instance keys in the shared field of view. Both projection and back-projection use pixel centers. Cycle through front, front left, rear left, rear, rear right and front right.
- Transform HSS points into the front lens frame using measured poses and recompute ray lengths from the optical center. Require a full 3×3 neighborhood with a single class and instance key, no misses, and a distance range no greater than the larger of 0.20 m and 6% of the center distance. Use nearest pixels for the main statistics. Keep outliers due to viewpoint and occlusion regardless of residual magnitude. Apply bilinear interpolation separately to road pixels to estimate subpixel quantization on continuous surfaces.
- Multiple HSS points may project to one pixel. Use the nearest projected return per pixel as a separate approximation of visibility. Some surfaces may still be visible only to lidar because the viewpoints differ. Report all samples, nearest returns and the road subset separately.

## Town10HD results

The recordings used a GeForce RTX 4090 and CARLA 1.0 on both client and server on 2026-12-22. Both runs and the one-second all-sensor regression used a clean checkout of local commit `2cc5756`. The [original criteria](#evidence-1) and [input checksums](#evidence-2) were retained. The additional road and nearest-return statistics serve only to diagnose errors. Recordings and JSON reports are stored locally under `raw_data/` and excluded from Git.

- Run A covered frames 8615–8674, with 7 streams and 420 observations. Run B covered frames 9258–9317, with 19 streams and 1,140 observations. Both decoded in full without missing, duplicate or out-of-order frames or timestamp skew. At matching relative sample indexes, the maximum difference in ego position was 0 m. The independent starts produced different absolute frame numbers.
- Run B produced 360 image triplets. The maximum measured difference in extrinsics within a triplet was 0. Of 110,592,000 pixels, 1,457,611 were sky. There were 0 mismatches between the distance and instance miss markers. Of 10,621,868 semantic boundary pixels, 91.68% fell within 3 px of an RGB edge. The worst median for any mount and frame was 1 px.
- Adjacent views yielded 1,873,935 reprojection samples with matching instance keys. Across all mounts and frames the largest median absolute error was 5.63 mm and the worst P95 was 9.17 cm. This confirms geometric consistency in the overlap regions. Pixelwise agreement across all lens models and objects remains unverified.

[Report for both runs](#evidence-3) · [Metrics by frame and mount](#evidence-4) · [Six views at frame 9288](#evidence-5) · [Distance and instance preview](#evidence-6)

### HSS and camera viewpoints

| Front projection sample | Total samples | Minimum per frame | Worst frame median absolute error | Worst frame P95 | Within 15 cm |
| --- | ---: | ---: | ---: | ---: | ---: |
| All projections passing the interior filter | 1,727,901 | 27,228 | 6.76 cm | 15.87 m | 65.57% |
| Nearest projected return only | 1,208,838 | 19,265 | 4.30 cm | 10.44 m | 70.35% |
| Road, nearest pixel | 237,762 | 2,698 | 6.30 cm | 13.75 cm | 98.16% |
| Same road points, bilinear interpolation | 237,762 | 2,698 | 1.02 mm | 2.55 mm | 99.98% |

Across all interior samples, the **median was 4.56 cm and P95 was 10.08 m**. All 60 frames met the original sample count and median thresholds. The 3×3 filter excludes visible local discontinuities but cannot guarantee that both sensors see the same object. Their optical centers are about 2.49 m apart. A [review by target label and world bounding box](#evidence-7) found 92,082 samples in car and truck regions where the HSS return was more than 1 m farther away than the camera measurement. In 92,015 of these cases, the camera ray first crossed a world object's bounding box. A box intersection suggests possible occlusion. Of the 194,287 samples where the HSS return was more than 1 m closer, 181,680 projected onto building labels. Materials, glass, vegetation and differences between collision and rendered surfaces need further independent checks.

For dense supervision, use the RT distance and instance streams from the same mount as the primary reference and keep the raw HSS data. Handle occlusion and surface visibility separately when projecting HSS into images. Calibration and timing alone cannot explain all HSS residuals.

### Controlled physical reference

The [fixed rig results](#evidence-8) cover frames 50–53. For a plane 5 m in front of the camera, `world.cast_ray` first checked the center and off-axis positions on both sides. The test then predicted the distance at each pixel of each 9×9 patch from its ray direction. Reference distances near the center and at 15.30° and 24.37° were approximately 5.000, 5.184 and 5.489 m, respectively. The largest median absolute error across patches and frames was 0.0012 mm. This measures consistency between simulated geometry and floating-point calculations. For two vehicles of the same model, 100% of each 9×9 rear patch belonged to the correct instance on every frame. Keys remained 1627 and 1710 for world vehicle IDs 50 and 51. All 400 pixels in the 20×20 sky patch matched both miss encodings on every frame.

### Rendering and storage budget

These historical measurements used uncompressed NPY on 2026-12-22. The current default is [lossless ZST storage](RT_DISTANCE_STORAGE.md). A new recording with the same configuration took about 498 MB for 19 streams.

| 20 Hz, 640×480, 60 frames per run | A · Six RGB streams and HSS | B · Six additional distance and six additional instance streams |
| --- | ---: | ---: |
| Wall time from launch to exit | 114.85 s | 120.19 s |
| Tick, median / P95 | 22 / 24 ms | 22 / 24 ms |
| Callback wait and save, median / P95 | 1,060.14 / 1,116.11 ms | 1,122.46 / 1,184.52 ms |
| Tick and save combined, median / P95 | 1,082.90 / 1,137.56 ms | 1,144.39 / 1,209.04 ms |
| Throughput from mean combined time | 0.905 frames/s | 0.854 frames/s |
| Total GPU memory during capture, median / peak | 14,164 / 14,338 MiB | 16,126 / 16,154 MiB |
| Peak total GPU memory including startup | 18,464 MiB | 20,371 MiB |
| Disk space used by the recording directory | 298.67 MB | 746.59 MB |
| Linear projection per simulated hour at 20 Hz | 358.4 GB | 895.9 GB |

Median combined time per frame rose 5.68% and throughput fell 5.64%. The timings include blocking readback, encoding and disk writes, so they cannot isolate GPU rendering time. GPU memory was sampled every 0.5 s across all processes on the card. Capture statistics use samples taken with 1–59 frames saved. [Run A timings](#evidence-9) · [Run B timings](#evidence-10)

Run B used about 442.48 MB for the six distance streams and their metadata and 22.70 MB for the six instance streams. Compressed RGB PNGs took about 214.78 MB in A and 195.17 MB in B. This explains why the difference in directory sizes differs from the combined size of the new streams. Six uncompressed float32 distance maps alone require about 530.84 GB per simulated hour. For large batches, mount only the geometry streams you need. This budget comes from one 3-second comparison. PNG compression, scene content, the file system and other GPU workloads affect actual costs.

### Automated regression

To keep rays at all four corners within the valid field of view, the [smoke test configuration](../tests/fixtures/all_sensors.yaml) uses the same lens parameters as the Town10HD example, with a focal length of 256 pixels, principal point (320, 240) and 170° FOV. Other built-in profiles retain their original calibration. `--verify-only` checks the current smoke test configuration hash. Use `tools/verify_recording.py` with the archived configuration to verify older 15-type recordings.

The [one-second Town02_Opt recording](#evidence-11) passed for frames 10079–10098, covering 17/17 types, 20 streams and 400 observations. The 20 RT image triplets contained 6,144,000 pixels with no conflicting sky markers. Maximum timestamp and pose differences were both zero. The [offline verification](#evidence-12) matched the live report exactly after excluding the launch return code and report location. Another 11 release blueprints remain unsupported.

Separate copies were modified with float64 distances, NaNs, a one-frame timestamp shift, a conflicting sky mask, a 3 mm extrinsic offset, an incorrect principal point and incorrect instance channel metadata. The verifier rejected [all seven negative cases](#evidence-13). Checksums for all 492 source files remained unchanged. All 432 tests in the [full unit suite](#evidence-14) passed.

The [existing multi-configuration live check](../tests/smoke_sensor_profiles.py) also ran again. All 13 configurations across four maps passed inspection. Four short recordings decoded 106 observations across 17 types. The median reprojection error for the legacy fisheye and pinhole comparison was 1.45 px. [Live log](#evidence-15) · [Earlier offline verification of 15 types and 360 observations](#evidence-16)

## Local evidence

Paths are relative to the repository root on the capture machine. Git excludes recordings and generated reports.

- <a name="evidence-1"></a>original criteria — `raw_data/audits/rt_lens_20261222/criteria.md`
- <a name="evidence-2"></a>input checksums — `raw_data/audits/rt_lens_20261222/final.sha256`
- <a name="evidence-3"></a>Report for both runs — `raw_data/audits/rt_lens_20261222/comparison/report.json`
- <a name="evidence-4"></a>Metrics by frame and mount — `raw_data/audits/rt_lens_20261222/comparison/triplets/pixels.json`
- <a name="evidence-5"></a>Six views at frame 9288 — `raw_data/audits/rt_lens_20261222/triplets.png`
- <a name="evidence-6"></a>Distance and instance preview — `raw_data/audits/rt_lens_20261222/preview.mp4`
- <a name="evidence-7"></a>review by target label and world bounding box — `raw_data/audits/rt_lens_20261222/diagnose/town10hd.json`
- <a name="evidence-8"></a>fixed rig results — `raw_data/audits/rt_lens_20261222/reference/result.json`
- <a name="evidence-9"></a>Run A timings — `raw_data/audits/rt_lens_20261222/comparison/baseline/metrics.json`
- <a name="evidence-10"></a>Run B timings — `raw_data/audits/rt_lens_20261222/comparison/triplets/metrics.json`
- <a name="evidence-11"></a>one-second Town02_Opt recording — `raw_data/audits/rt_lens_20261222/all/report.json`
- <a name="evidence-12"></a>offline verification — `raw_data/audits/rt_lens_20261222/all/replay.json`
- <a name="evidence-13"></a>all seven negative cases — `raw_data/audits/rt_lens_20261222/controls.json`
- <a name="evidence-14"></a>full unit suite — `raw_data/audits/rt_lens_20261222/final_unit.log`
- <a name="evidence-15"></a>Live log — `raw_data/audits/rt_lens_20261222/profiles.log`
- <a name="evidence-16"></a>Earlier offline verification of 15 types and 360 observations — `raw_data/audits/rt_lens_20261222/replay15.json`
