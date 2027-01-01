# Lossless storage for RT lens distance images

[Chinese version](RT_DISTANCE_STORAGE_CN.md)

## Acceptance criteria set before capture

1. Keep the [19-stream Town10HD configuration](../config/examples/town10hd_rt_lens.yaml). Use the same 360 original 640×480 float32 NPY distance images from six views of the previous 60-frame run. Check dimensions, dtype, every bit pattern and the 100000 m miss sentinel in each image. Add tests for positive and negative zero and the smallest subnormal value. Exclude floating-point prediction, quantization and inter-frame dependencies.
2. Compare NPY, NPZ/Deflate, Zstandard and LZ4, including combinations with reversible byte shuffling and horizontal integer deltas. Store each frame separately. After a single-threaded warm-up, run three full rounds, rotating the order. Report file bytes, savings relative to NPY and compression ratio. Write throughput divides raw MiB by time spent encoding, creating, writing and closing files. Also measure throughput including synchronization of each file. Shuffle reads with the same fixed seed for each method. Read every file each round, including open, decode and reconstruction. Report median and P95 latency with a warm page cache. Keep verification outside timed sections. Record the environment, raw measurements and input fingerprints.
3. Require bitwise equality on every sample, at least 30% fewer file bytes than NPY, median write throughput ≥160 MiB/s across three rounds and warm-cache random read P95 ≤5 ms. The six uncompressed streams at 20 Hz require 140.625 MiB/s. Favor space savings among qualifying methods. Within 2 percentage points of the best savings, choose the faster writer. If none qualifies, keep the original default and report the shortfall.
4. Support random access by frame and identify the format and encoding in metadata. Hash CARLA's raw bytes with SHA-256 before writing and compare the recomputed digest for every frame during verification. Read existing CARLA 1.0 NPY archives. Test truncation, corruption, trailing data, wrong shape or format, incorrect digests and frame substitution. Cover the combined reader, verifier, index, preview and all-sensor smoke test.
5. Capture 60 frames with the original YAML on CARLA 1.0, Town10HD_Opt, ClearNoon, seed 17 at 20 Hz. Both capture and verification must return 0 with a complete manifest. Verify the world and all 1,140 observations across 19 streams. Require no missing, duplicate or out-of-order frames and a time offset ≤1 µs. All 110,592,000 float32 values in the six streams' 360 distance images must match their pre-write bits. Repeat the [original pixel and geometry checks](RT_LENS.md#acceptance-criteria-set-before-capture), compute the equivalent NPY size for the same images and report actual capture time and storage. Separate simulations need not produce identical images.

## Format selection

The default recorder now writes **integer deltas in byte planes compressed with Zstandard level 1**. Each of the six cameras writes one independent file per frame. CARLA blueprint settings, sampling periods and original precision stay the same. Existing YAML files need no changes. The reader still supports earlier CARLA 1.0 NPY files.

### Comparison on identical inputs

On 2026-12-25, we ran the benchmark on Linux x86-64, a Ryzen 9 7950X3D and NVMe storage. The process ran on logical core 4 with Python 3.12.3, NumPy 1.26.4, zstandard 0.26.0 and lz4 4.4.5. We preloaded 360 original distance images totaling 421.875 MiB from the previous 19-stream Town10HD run. Each method warmed up on six recorded images and one edge-case sample per round, then wrote every image in order. Seeds 17, 18 and 19 shuffled read order across the three rounds. The 9 methods passed all 9,720 full-image bitwise comparisons. [Input fingerprints](#evidence-1) · [Round timings](#evidence-2) · [Selection results](#evidence-3)

| Method | File size (MB) | Ratio | Saved | Write MiB/s | With sync MiB/s | Random read P50 ms | P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original NPY | 442.41 | 1.000× | 0.00% | 3980.0 | 1206.1 | 0.097 | 0.107 |
| NPZ / Deflate | 376.31 | 1.176× | 14.94% | 36.3 | 35.6 | 3.574 | 4.252 |
| LZ4 | 437.75 | 1.011× | 1.05% | 1351.0 | 757.1 | 0.466 | 0.490 |
| Zstd 1 | 378.50 | 1.169× | 14.45% | 808.2 | 557.0 | 0.888 | 0.910 |
| Byte shuffle + LZ4 | 275.98 | 1.603× | 37.62% | 739.1 | 523.0 | 0.867 | 1.014 |
| Byte shuffle + Zstd 1 | 263.78 | 1.677× | 40.38% | 655.2 | 496.3 | 0.747 | 0.910 |
| Delta shuffle + LZ4 | 218.98 | 2.020× | 50.50% | 622.0 | 486.4 | 1.006 | 1.181 |
| **Delta shuffle + Zstd 1** | 194.32 | 2.277× | 56.08% | 553.7 | 439.9 | 0.942 | 1.120 |
| Delta shuffle + Zstd 3 | 191.84 | 2.306× | 56.64% | 432.6 | 363.0 | 0.949 | 1.109 |

The compression ratio divides total NPY file bytes by total candidate bytes. Sizes use decimal MB. Throughput is the three-round median in uncompressed MiB/s. Write time includes encoding, creation, writing and closing. The sync column extends this interval through sequential `fsync` calls on all files. Each method had 1,080 warm-cache random reads. Timing excludes input loading, warm-up and subsequent bitwise checks. Both Zstandard and LZ4 use content checksums. Uncompressed and untransformed compressed files store float32 NPY data. NPZ uses NumPy's default Deflate. The transformed methods compress NPY byte planes.

Delta shuffling with levels 1 and 3 differed by 0.56 percentage points in savings. Level 1 wrote about 28% faster and won under the predefined 2-point rule. Retesting after optimizing byte-plane reconstruction left file sizes and the selection unchanged. [Measurements before optimization](#evidence-4)

### Production reader and writer

We timed the production per-frame validation, encoding and reading functions separately. The compressed path includes a pre-compression digest, a separate compression context, a Zstd content checksum, array header and range checks, and a digest check after decoding. Legacy NPY lacks the original digest. The index was already in memory. Timing excludes CARLA rendering, CSV parsing and scene checks. We requested `POSIX_FADV_DONTNEED` on the temporary files before another random read pass. The kernel can ignore this hint, so some reads may still hit the cache.

| Format | Write MiB/s | With sync MiB/s | Warm read P50 / P95 ms | After requesting cache eviction P50 / P95 ms |
| --- | ---: | ---: | ---: | ---: |
| Legacy NPY | 3,299.5 | 1,099.1 | 0.167 / 0.183 | 1.305 / 1.393 |
| New ZST | 279.6 | 246.9 | 2.276 / 2.433 | 2.760 / 3.679 |

[Production results](#evidence-5) · [Per-round measurements](#evidence-6). Individual frames read more slowly than NPY, but warm-read P95 and sustained write throughput both met the thresholds. The measurements cover one machine and one urban route. Compression varies with scene content.

## Format and reading

The [encoder](../core/rt_distance.py) uses a single suffix, as in `0000009303.zst`, to preserve the index's ten-digit frame ID check. Each file holds one Zstandard frame with a content checksum. Decompression produces an NPY v1 uint8 array of shape `(4, H, W)`. Planes run from least to most significant byte. Interpret each pixel's original float32 bits as a little-endian uint32. Keep the first value of every row and subtract the left neighbor from each subsequent value modulo 2³². Decoding takes a cumulative sum across the columns with the same modulus and reinterprets the bits as float32. This preserves signed zero, subnormals and the 100000 m miss value. Decompression alone yields byte planes of deltas. Use the following interface to obtain distances.

```python
from core.recording_reader import RecordingReader
from core.rt_distance import read_indexed_distance

run = RecordingReader(recording_directory)
ego, name = "ego_vehicle", "distance_front"
info = run.calibration(ego, name)["camera_info"]
sample = run.read(run.first_frame + 30, ego, [name], world=False)
obs = sample.observations[name]
metres = read_indexed_distance(obs.path, info["height"], info["width"], obs.raw_sha256)
```

The [combined reader](RT_LENS.md#configuration-and-data-access) and preview check each frame's `<sensor>_raw_sha256` in the index automatically. The digest covers the callback's contiguous float32 pixel bytes, excluding file headers. Batch provenance retains a separate digest for each file on disk when enabled. Calling `read_distance(path, height, width)` directly works without an index, but cannot detect substitution with another valid image of the same dimensions.

## Repeat the checks

Follow the [environment setup](../AGENTS.md) from the repository root to prepare the virtual environment and CARLA 1.0. For routine capture, the only new dependency in `requirements.txt` is zstandard. LZ4 is for benchmarking only.

```sh
set -e
uv pip install --python .venv/bin/python 'zstandard>=0.22,<1' 'lz4>=4.3,<5'
py=.venv/bin/python
old=raw_data/audits/rt_lens_20261222/comparison/triplets/takes/record_2026_1222_1436
out="raw_data/rt-distance-$(date +%Y%m%d-%H%M%S)"
taskset -c 4 "$py" tests/benchmark_rt_distance.py "$old" "$out/benchmark"
taskset -c 4 "$py" tests/benchmark_rt_distance.py "$old" "$out/indexed" --indexed
"$py" tests/smoke_rt_storage.py "$out/town10" --port 3740
"$py" tests/smoke_all_sensors.py --output "$out/all" --port 3740
"$py" tests/smoke_rt_reference.py "$out/reference" --port 3750
```

The [benchmark](../tests/benchmark_rt_distance.py) requires an existing 60-frame, six-view NPY capture. Without a local legacy archive, run the [live regression](../tests/smoke_rt_storage.py) directly. It computes the equivalent NPY size independently. Use `--stage capture` to record only and `--stage audit` on the same path to verify offline. Start each new benchmark or recording in a fresh output directory. Adjust the CPU core number and choose four consecutive free ports on your machine.

## Live results on 2026-12-25

The capture used clean local commit `6d7dfdc` and the original configuration with SHA-256 `dd04cfcd7be06c507120b9ff22f34fd0e63a82239476baa4dbe8444e696806bf`. Client and server both ran CARLA 1.0 with offscreen rendering on a GeForce RTX 4090. In Town10HD_Opt with ClearNoon and seed 17, all 5 configured vehicles, 2 background vehicles and 4 crossing pedestrians spawned. We retained the [pre-capture criteria](#evidence-7) and [input fingerprints](#evidence-8) locally.

- Frames 9303–9362 covered 3 seconds at 20 Hz. Capture and verification returned 0 with `status=complete`. Six RGB, six distance, six instance and one HSS stream each supplied 60 observations for a total of 1,140. Checks of world snapshots, vehicles, indices and sensor clocks found 0 missing, duplicate or out-of-order frames and a maximum time difference of 0.
- The decoded digests of all 110,592,000 float32 values across 360 images matched the pre-write bytes. Independent decompression using the system Zstandard CLI 1.5.5, followed by bit shifts and 64-bit row prefix sums, reproduced every recorded digest. All 1,457,743 misses at 100000 m matched the instance camera's sky pixels.
- Measured extrinsic differences across the three colocated sensors were 0. The worst frame median distance from class contours to RGB edges was 1 px. The worst frame median reprojection error was 5.63 mm between adjacent cameras and 6.76 cm for HSS. P95 for all interior HSS projection samples remained 10.08 m, consistent with [previous cross-view errors](RT_LENS.md#hss-and-camera-viewpoints). Compression checks cannot establish visibility.
- Measuring the same 360 images individually with `np.save` yielded 442,414,080 bytes. The ZST files used 194,318,208 bytes, saving **56.08%** for distance files alone. At 20 Hz, the projected storage per simulated hour falls from 530.90 GB to 233.18 GB.
- The full recording used 497.99 MB on disk, about 33.30% less than the previous 746.59 MB 19-stream NPY run with the same YAML. Startup through shutdown took 119.84 seconds. Median tick plus save time was 1,145.68 ms per frame, compared with 1,144.39 ms previously. PNG sizes and system load can vary between independent short runs. Extrapolating this three-second sample gives about 597.59 GB per simulated hour for the full dataset. This estimate does not measure a continuous hour.

[Recording directory](#evidence-9) · [Summary](#evidence-10) · [Image digests](#evidence-11) · [Independent decoding](#evidence-12) · [Per-frame geometry](#evidence-13) · [Offline preview](#evidence-14)

The [one-second all-sensor capture](#evidence-15) and [offline replay](#evidence-16) covered 17 types, 20 streams and 400 observations. [Fixed planes and two vehicles](#evidence-17), the [earlier NPY recording](#evidence-18) and [444 unit tests](#evidence-19) passed. On separate copies of frame 9158, we tested truncation, trailing bytes, a corrupt checksum, a concatenated second frame and substitution with the next valid distance image. The verifier rejected [all five faults](#evidence-20). Checksums of the 492 original files stayed unchanged. Recordings and test reports remain local and outside Git.

## Local evidence

Paths are relative to the repository root on the capture machine. Git excludes recordings and generated reports.

- <a name="evidence-1"></a>Input fingerprints — `raw_data/audits/rt_storage_20261225/optimized/inputs.json`
- <a name="evidence-2"></a>Round timings — `raw_data/audits/rt_storage_20261225/optimized/measurements.json`
- <a name="evidence-3"></a>Selection results — `raw_data/audits/rt_storage_20261225/optimized/report.json`
- <a name="evidence-4"></a>Measurements before optimization — `raw_data/audits/rt_storage_20261225/benchmark/report.json`
- <a name="evidence-5"></a>Production results — `raw_data/audits/rt_storage_20261225/indexed/report.json`
- <a name="evidence-6"></a>Per-round measurements — `raw_data/audits/rt_storage_20261225/indexed/measurements.json`
- <a name="evidence-7"></a>pre-capture criteria — `raw_data/audits/rt_storage_20261225/criteria.md`
- <a name="evidence-8"></a>input fingerprints — `raw_data/audits/rt_storage_20261225/frozen.sha256`
- <a name="evidence-9"></a>Recording directory — `raw_data/audits/rt_storage_20261225/town10/takes/record_2026_1225_2238`
- <a name="evidence-10"></a>Summary — `raw_data/audits/rt_storage_20261225/town10/report.json`
- <a name="evidence-11"></a>Image digests — `raw_data/audits/rt_storage_20261225/town10/checks.json`
- <a name="evidence-12"></a>Independent decoding — `raw_data/audits/rt_storage_20261225/independent.json`
- <a name="evidence-13"></a>Per-frame geometry — `raw_data/audits/rt_storage_20261225/town10/pixels.json`
- <a name="evidence-14"></a>Offline preview — `raw_data/audits/rt_storage_20261225/preview.mp4`
- <a name="evidence-15"></a>one-second all-sensor capture — `raw_data/audits/rt_storage_20261225/all/report.json`
- <a name="evidence-16"></a>offline replay — `raw_data/audits/rt_storage_20261225/all/replay.json`
- <a name="evidence-17"></a>Fixed planes and two vehicles — `raw_data/audits/rt_storage_20261225/reference/result.json`
- <a name="evidence-18"></a>earlier NPY recording — `raw_data/audits/rt_storage_20261225/legacy.json`
- <a name="evidence-19"></a>444 unit tests — `raw_data/audits/rt_storage_20261225/unit.log`
- <a name="evidence-20"></a>all five faults — `raw_data/audits/rt_storage_20261225/corruption.json`
