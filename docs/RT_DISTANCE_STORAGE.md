# Lossless RT distance storage

[Chinese version](RT_DISTANCE_STORAGE_CN.md)

Use **integer delta, byte shuffle and Zstandard level 1** per frame. Keep the [19-stream YAML](../config/examples/town10hd_rt_lens.yaml), sensor settings and timing. Verify decoded float32 bits against the same capture, then run the [geometry checks](RT_LENS.md#acceptance-criteria-set-before-capture). Independent drives can differ.

## Selection

Require bit equality, ≥30% smaller than NPY, median writes ≥160 MiB/s (six views at 20 Hz need 140.625) and warm random P95 ≤5 ms. Keep NPY if none qualify. Within 2 percentage points of maximum savings, select the fastest writer.

2026-12-25, Linux x86-64, Ryzen 9 7950X3D core 4, NVMe. Python 3.12.3, NumPy 1.26.4, zstandard 0.26.0, lz4 4.4.5. Preload 360 images at 640×480 (421.875 MiB), warm with six plus edge cases, rotate method order over three single-thread rounds and shuffle reads with seeds 17/18/19. All 9,720 comparisons passed outside timing. [Inputs](#evidence-1) · [Timings](#evidence-2) · [Selection](#evidence-3)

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

Decimal MB, ratio NPY/candidate. Median throughput uses raw MiB from encode through close, with per-file fsync timed separately. Reads include open and restore (1,080 per method). Zstd and LZ4 include checksums. Level 1 gives up 0.56 points for 28% faster writes. [Earlier measurements](#evidence-4) agree.

### Production path

| Format | Write MiB/s | With sync MiB/s | Warm P50/P95 ms | Eviction requested P50/P95 ms |
| --- | ---: | ---: | ---: | ---: |
| NPY | 3,299.5 | 1,099.1 | 0.167 / 0.183 | 1.305 / 1.393 |
| ZST | 279.6 | 246.9 | 2.276 / 2.433 | 2.760 / 3.679 |

[Indexed tests](#evidence-5) include ZST raw hashes, checksums, header and range validation. Legacy NPY lacks raw hashes. Exclude rendering, CSV and scene checks. [Rounds](#evidence-6) after `POSIX_FADV_DONTNEED` may still hit cache.

## Format and reading

Each [file](../core/rt_distance.py) (e.g. `0000009303.zst`) holds one checksummed Zstd frame. Decompression gives NPY v1 uint8 planes (4,H,W), least significant first. Treat float32 bits as little-endian uint32. Keep each row's first value, subtract the left neighbor elsewhere, then reverse by prefix sums modulo 2³². Preserve signed zero, subnormals and 100000 m misses. No prediction in floating point, quantization or interframe dependency.

Use a notebook or script at the repository root. Paste the [19-stream recording directory](RT_LENS.md#reproduce) at the prompt to decode its 31st frame.

```python
from core.recording_reader import RecordingReader
from core.rt_distance import read_indexed_distance

run = RecordingReader(input("RT recording directory: ").strip())
ego, name = "ego_vehicle", "distance_front"
info = run.calibration(ego, name)["camera_info"]
sample = run.read(run.first_frame + 30, ego, [name], world=False)
obs = sample.observations[name]
metres = read_indexed_distance(obs.path, info["height"], info["width"], obs.raw_sha256)
print(metres.shape, metres.dtype)
```

[Joint reads](RT_LENS.md#configuration-and-data-access) and previews compare `<sensor>_raw_sha256` against contiguous callback bytes without headers. Batch file hashes remain independent. Without the index, `read_distance(path, height, width)` misses valid same-size swaps.

## Reproduce

**Live check.** After [setup](USER_GUIDE.md#installation), use a ray-tracing GPU with ports 3740–3743 and 3750–3753 free. Run each command separately from the repository root, choosing new output names for repeats.

```sh
uv run tests/smoke_rt_storage.py raw_data/rt-storage
```

The [test](../tests/smoke_rt_storage.py) computes the NPY size independently. Check `raw_data/rt-storage/report.json`. You can split `--stage capture` and `--stage audit` on the same path. Run the sensor and static checks next.

```sh
uv run tests/smoke_all_sensors.py --port 3740
```

```sh
uv run tests/smoke_rt_reference.py raw_data/rt-reference --port 3750
```

**Optional legacy benchmark.** The [benchmark](../tests/benchmark_rt_distance.py) needs a trusted original NPY recording with six 640 × 480 distance streams and 60 frames. Use its directory in place of `raw_data/legacy`. The live test produces ZST. Use an available CPU in place of core 4 if needed.

```sh
uv pip install 'lz4>=4.3,<5'
```

```sh
taskset -c 4 uv run tests/benchmark_rt_distance.py raw_data/legacy raw_data/codecs
```

```sh
taskset -c 4 uv run tests/benchmark_rt_distance.py raw_data/legacy raw_data/indexed --indexed
```

For comparison with the original experiment, check that the following prints `dd04cfcd7be06c507120b9ff22f34fd0e63a82239476baa4dbe8444e696806bf`.

```sh
sha256sum config/examples/town10hd_rt_lens.yaml
```

## Live results, 2026-12-25

RTX 4090, `6d7dfdc`, Town10HD_Opt, ClearNoon, seed 17. Spawned 5 configured vehicles, 2 background vehicles and 4 pedestrians. [Criteria](#evidence-7) · [Input SHA-256](#evidence-8)

- Capture and verification exited 0, complete. Frames 9303–9362 at 20 Hz, 1,140 ordered observations across 19 streams. No gaps or duplicates and 0 µs skew (limit 1 µs). All 110,592,000 values passed raw hashes and independent Zstd CLI 1.5.5 decoding with shifts and 64-bit sums. All 1,457,743 misses matched sky.
- Zero extrinsic differences. Worst medians for edges, neighbors and HSS were 1 px, 5.63 mm and 6.76 cm. Pooled HSS P95 10.08 m still requires [visibility checks](RT_LENS.md#hss-and-camera-viewpoints).
- Same 360 distances, 442,414,080 → 194,318,208 bytes (**56.08% saved**), 530.90 → 233.18 GB per simulated hour. Across separate drives, total disk 746.59 → 497.99 MB (−33.30%), tick plus save median 1,144.39 → 1,145.68 ms. Wall time 119.84 s. Extrapolating 3 s gives 597.59 GB/h. Load and PNG size vary.

[Capture](#evidence-9) · [Report](#evidence-10) · [Hashes](#evidence-11) · [Decoder](#evidence-12) · [Geometry](#evidence-13) · [Preview](#evidence-14)

[Smoke](#evidence-15) and [replay](#evidence-16) passed 17 types, 20 streams and 400 observations. [Planes and cars](#evidence-17), [legacy NPY](#evidence-18) and [444 tests](#evidence-19) passed. [Frame 9158 copies](#evidence-20) rejected truncation, trailing bytes, checksum damage, concatenation and next-frame substitution. All 492 source files stayed intact.

## Local evidence

Local files under `raw_data/audits/rt_storage_20261225/`, excluded from Git.

- <a name="evidence-1"></a>Input fingerprints — `optimized/inputs.json`
- <a name="evidence-2"></a>Round timings — `optimized/measurements.json`
- <a name="evidence-3"></a>Selection results — `optimized/report.json`
- <a name="evidence-4"></a>Measurements before optimization — `benchmark/report.json`
- <a name="evidence-5"></a>Production results — `indexed/report.json`
- <a name="evidence-6"></a>Per-round measurements — `indexed/measurements.json`
- <a name="evidence-7"></a>pre-capture criteria — `criteria.md`
- <a name="evidence-8"></a>input fingerprints — `frozen.sha256`
- <a name="evidence-9"></a>Recording directory — `town10/takes/record_2026_1225_2238`
- <a name="evidence-10"></a>Summary — `town10/report.json`
- <a name="evidence-11"></a>Image digests — `town10/checks.json`
- <a name="evidence-12"></a>Independent decoding — `independent.json`
- <a name="evidence-13"></a>Per-frame geometry — `town10/pixels.json`
- <a name="evidence-14"></a>Offline preview — `preview.mp4`
- <a name="evidence-15"></a>one-second all-sensor capture — `all/report.json`
- <a name="evidence-16"></a>offline replay — `all/replay.json`
- <a name="evidence-17"></a>Fixed planes and two vehicles — `reference/result.json`
- <a name="evidence-18"></a>earlier NPY recording — `legacy.json`
- <a name="evidence-19"></a>444 unit tests — `unit.log`
- <a name="evidence-20"></a>all five faults — `corruption.json`
