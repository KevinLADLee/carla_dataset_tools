# 光追距离无损存储

[English version](RT_DISTANCE_STORAGE.md)

默认逐帧用**整数差分、字节重排和 Zstandard 1 级**。沿用 [19 路 YAML](../config/examples/town10hd_rt_lens.yaml)、参数和时序。同次录制的 float32 须逐位一致，再验[几何](RT_LENS_CN.md#实录前的验收标准)。独立录制可不同。

## 选型

要求逐位相同，比 NPY 节省 ≥30%，写入中位 ≥160 MiB/s（六路 20 Hz 需 140.625），热随机读 P95 ≤5 ms。无合格项则保留 NPY。距最高节省率 2 个百分点内选写入最快者。

2026-12-25 Linux x86-64，Ryzen 9 7950X3D 核 4，NVMe。Python 3.12.3、NumPy 1.26.4、zstandard 0.26.0、lz4 4.4.5。预载 360 张 640×480（421.875 MiB），六张加边界值预热。单线程三轮轮换顺序，读序种子 17/18/19。计时外 9,720 次比对全过。[输入](#evidence-1) · [计时](#evidence-2) · [结果](#evidence-3)

| 方案 | 文件 MB | 压缩倍数 | 节省 | 写入 MiB/s | 含同步 MiB/s | 随机读 P50 ms | P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NPY 原始值 | 442.41 | 1.000× | 0.00% | 3980.0 | 1206.1 | 0.097 | 0.107 |
| NPZ / Deflate | 376.31 | 1.176× | 14.94% | 36.3 | 35.6 | 3.574 | 4.252 |
| LZ4 | 437.75 | 1.011× | 1.05% | 1351.0 | 757.1 | 0.466 | 0.490 |
| Zstd 1 | 378.50 | 1.169× | 14.45% | 808.2 | 557.0 | 0.888 | 0.910 |
| 字节重排 + LZ4 | 275.98 | 1.603× | 37.62% | 739.1 | 523.0 | 0.867 | 1.014 |
| 字节重排 + Zstd 1 | 263.78 | 1.677× | 40.38% | 655.2 | 496.3 | 0.747 | 0.910 |
| 差分重排 + LZ4 | 218.98 | 2.020× | 50.50% | 622.0 | 486.4 | 1.006 | 1.181 |
| **差分重排 + Zstd 1** | 194.32 | 2.277× | 56.08% | 553.7 | 439.9 | 0.942 | 1.120 |
| 差分重排 + Zstd 3 | 191.84 | 2.306× | 56.64% | 432.6 | 363.0 | 0.949 | 1.109 |

十进制 MB，倍数为 NPY/候选。按原始 MiB 计编码至关闭中位吞吐，另计逐文件 fsync。每组读 1,080 次含打开还原。Zstd、LZ4 均带校验。1 级少省 0.56 个百分点，写入快 28%，[优化前](#evidence-4)同选。

### 正式读写

| 格式 | 写 MiB/s | 含同步 MiB/s | 热读 P50/P95 ms | 请求清缓存后 P50/P95 ms |
| --- | ---: | ---: | ---: | ---: |
| NPY | 3,299.5 | 1,099.1 | 0.167 / 0.183 | 1.305 / 1.393 |
| ZST | 279.6 | 246.9 | 2.276 / 2.433 | 2.760 / 3.679 |

[索引测试](#evidence-5)含 ZST 原始摘要、校验和、头及范围检查，旧 NPY 无原始摘要。不计渲染、CSV 和场景检查。`POSIX_FADV_DONTNEED` [复测](#evidence-6)仍可能命中缓存。

## 数据格式与读取

[文件](../core/rt_distance.py)如 `0000009303.zst`，单帧 Zstd 带校验和。解压为 NPY v1 uint8 字节平面 (4,H,W)，低位先。float32 位模式视作小端 uint32，每行首值保留，其余减左邻，逆向用前缀和，均模 2³²。保留正负零、次正规数及未命中 100000 m。无浮点预测、量化或跨帧依赖。

在仓库根目录用笔记本或脚本运行，按提示粘贴 [19 路录制目录](RT_LENS_CN.md#复跑)，读取第 31 帧。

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

[联合读取](RT_LENS_CN.md#配置和数据读取)和预览核对 `<sensor>_raw_sha256`（连续回调字节，不含头）。批次文件摘要独立。无索引 `read_distance(path, height, width)` 无法识别同尺寸合法替换。

## 复跑

**实录检查。** 按[安装指南](USER_GUIDE_CN.md#安装)准备好光追显卡，预留端口 3740–3743 和 3750–3753。在仓库根目录逐条执行，重跑时换用新目录名。

```sh
uv run tests/smoke_rt_storage.py raw_data/rt-storage
```

[测试](../tests/smoke_rt_storage.py)会独立计算 NPY 容量，结果见 `raw_data/rt-storage/report.json`。也可在同一路径分别运行 `--stage capture` 和 `--stage audit`。再执行全传感器和静态检查。

```sh
uv run tests/smoke_all_sensors.py --port 3740
```

```sh
uv run tests/smoke_rt_reference.py raw_data/rt-reference --port 3750
```

**可选的旧版基准。** [基准测试](../tests/benchmark_rt_distance.py)需要可信的原始 NPY 录制，含六路 640 × 480 距离图、共 60 帧。将 `raw_data/legacy` 换成该目录。上面的实录检查生成的是 ZST。若 CPU 核 4 不可用，请改用其他空闲核。

```sh
uv pip install 'lz4>=4.3,<5'
```

```sh
taskset -c 4 uv run tests/benchmark_rt_distance.py raw_data/legacy raw_data/codecs
```

```sh
taskset -c 4 uv run tests/benchmark_rt_distance.py raw_data/legacy raw_data/indexed --indexed
```

与原实验对比前，确认以下命令输出的摘要为 `dd04cfcd7be06c507120b9ff22f34fd0e63a82239476baa4dbe8444e696806bf`。

```sh
sha256sum config/examples/town10hd_rt_lens.yaml
```

## 2026-12-25 实录

RTX 4090，`6d7dfdc`，Town10HD_Opt，ClearNoon，种子 17。配置车 5、背景车 2、行人 4。[标准](#evidence-7) · [输入 SHA-256](#evidence-8)

- 录验退出 0，清单完整。9303–9362 帧，20 Hz，19 路 1,140 条无缺重、乱序或时差（限 1 µs）。110,592,000 值通过原始摘要与 Zstd CLI 1.5.5 加移位和 64 位累加复核。1,457,743 未命中均为天空。
- 外参差 0，边缘、邻视角、HSS 最差中位 1 px、5.63 mm、6.76 cm。HSS 总 P95 10.08 m，仍须查[可见性](RT_LENS_CN.md#hss-与相机视点差异)。
- 同源 360 张距离图 442,414,080 → 194,318,208 字节（**省 56.08%**），每仿真小时 530.90 → 233.18 GB。两次整段 746.59 → 497.99 MB（−33.30%），步进加写盘中位 1,144.39 → 1,145.68 ms。墙钟 119.84 s。仅据 3 秒外推 597.59 GB/h，负载和 PNG 大小可变。

[实录](#evidence-9) · [报告](#evidence-10) · [摘要](#evidence-11) · [独立解码](#evidence-12) · [几何](#evidence-13) · [预览](#evidence-14)

[短测](#evidence-15)及[复验](#evidence-16)通过 17 类 20 路 400 条。[平面和双车](#evidence-17)、[旧 NPY](#evidence-18)、[444 单测](#evidence-19)通过。[9158 帧副本](#evidence-20)拒绝截断、尾字节、校验和损坏、拼接及换帧。492 源文件未变。

## 本地验证资料

路径相对 `raw_data/audits/rt_storage_20261225/`，不入 Git。

- <a name="evidence-1"></a>输入指纹 — `optimized/inputs.json`
- <a name="evidence-2"></a>逐轮计时 — `optimized/measurements.json`
- <a name="evidence-3"></a>选型结果 — `optimized/report.json`
- <a name="evidence-4"></a>优化前测量 — `benchmark/report.json`
- <a name="evidence-5"></a>正式路径结果 — `indexed/report.json`
- <a name="evidence-6"></a>逐轮读写明细 — `indexed/measurements.json`
- <a name="evidence-7"></a>标准快照 — `criteria.md`
- <a name="evidence-8"></a>输入指纹 — `frozen.sha256`
- <a name="evidence-9"></a>实录目录 — `town10/takes/record_2026_1225_2238`
- <a name="evidence-10"></a>汇总报告 — `town10/report.json`
- <a name="evidence-11"></a>逐张摘要 — `town10/checks.json`
- <a name="evidence-12"></a>独立解码 — `independent.json`
- <a name="evidence-13"></a>逐帧几何 — `town10/pixels.json`
- <a name="evidence-14"></a>离线预览 — `preview.mp4`
- <a name="evidence-15"></a>全传感器一秒实录 — `all/report.json`
- <a name="evidence-16"></a>离线复验 — `all/replay.json`
- <a name="evidence-17"></a>固定平面和双车 — `reference/result.json`
- <a name="evidence-18"></a>此前 NPY 录制 — `legacy.json`
- <a name="evidence-19"></a>444 项单元测试 — `unit.log`
- <a name="evidence-20"></a>五种异常 — `corruption.json`
