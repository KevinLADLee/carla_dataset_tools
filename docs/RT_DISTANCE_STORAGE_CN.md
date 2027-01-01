# RT Lens Distance 无损存储

[English version](RT_DISTANCE_STORAGE.md)

## 实录前验收标准

1. 沿用 [Town10HD 的 19 路配置](../config/examples/town10hd_rt_lens.yaml)。用上一轮 60 帧、六机位共 360 张 640×480 的原始 float32 NPY 距离图作同源输入。逐张校验尺寸、类型、全部位模式及 100000 m 未命中标记。补测正负零和最小次正规数。禁止浮点运算预测、量化和跨帧依赖。
2. 对比 NPY、NPZ/Deflate、Zstandard、LZ4 和可逆的字节重排、按行整数差分组合。每种方案独立单帧文件，单线程预热后做三轮完整测试，轮换次序。报告总文件字节数、相对于 NPY 的节省率和压缩倍数。写入含编码、创建文件、写入和关闭，以原始 MiB 除以时间。另测逐文件同步完成后的总吞吐。随机读用相同固定种子洗牌，每轮读遍所有文件，含打开、解码和还原，给出热页缓存的中位及 P95 延迟。所有校验在计时外完成。记录环境、原始测量和输入指纹。
3. 入选条件为所有样本逐位相同，文件字节数比 NPY 至少减少 30%，三轮写入吞吐中位数 ≥160 MiB/s，热缓存随机读取 P95 ≤5 ms。六路 20 Hz 的未压缩流量为 140.625 MiB/s。满足条件的方案中优先节约空间，距最高节省率 2 个百分点内选写入吞吐更高者。若均未达标，保留原默认格式并报告差距。
4. 正式存储按帧可随机访问，元数据明确格式和编码。正式写入前对 CARLA 原始字节计算 SHA-256，核验时重新计算并逐帧比较，支持从原有 CARLA 1.0 NPY 归档读取。测试截断、损坏、尾随数据、形状或格式不符、摘要错误与错帧替换。覆盖联合读取、验证器、索引、预览与全传感器短测。
5. 用原 YAML、CARLA 1.0、Town10HD_Opt、ClearNoon、种子 17、20 Hz 实录 60 帧。录制与核验均退出 0，清单 complete。世界与 19 路共 1,140 条传感器观测逐帧核验，无缺失、重复、乱序，时间差 ≤1 µs。六路距离 360 张图的 110,592,000 个 float32 值须与本次写入前数据逐位一致。复跑[原有像素与几何门槛](RT_LENS_CN.md#实录前的验收标准)，另核算同批距离图按 NPY 保存时的容量，报告实际采集耗时与存储开销。不同仿真运行间不要求图像字节相同。

## 选型

正式录制默认按帧写入 **Zstandard 1 级压缩的整数差分与字节平面**。六个机位各自独立，每个文件只含一帧，不改变 CARLA 蓝图参数、采样周期或原始精度。无需修改现有 YAML。保留旧版 CARLA 1.0 NPY 的读取路径。

### 同源对比

2026-12-25，Linux x86-64，Ryzen 9 7950X3D，NVMe 文件系统。固定在逻辑核 4，Python 3.12.3，NumPy 1.26.4，zstandard 0.26.0，lz4 4.4.5。预读前次 Town10HD 19 路实录中 360 张原始距离图，共 421.875 MiB。每种方案每轮预热六张实录图和一个边界值样本，再顺序写入全部图像，用种子 17、18、19 分三轮打乱文件次序。每轮读回全部文件并逐位比较，9 种方案共 9,720 次整图比对无差异。[输入指纹](#evidence-1) · [逐轮计时](#evidence-2) · [选型结果](#evidence-3)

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

压缩倍数为 NPY 文件总字节数除以候选文件总字节数。表中 MB 采用十进制，吞吐以未压缩数据的 MiB/s 计，取三轮中位数。写入计时含算法、创建文件、写入和关闭。含同步列从写入开始计时，到对每个文件依次完成 `fsync` 为止。随机读取统计为每种方案共 1,080 次热缓存读取。输入加载、预热、计时后的逐位比较均不计入。Zstandard 和 LZ4 均带内容校验。未压缩和无变换压缩方案保存 float32 NPY，NPZ 采用 NumPy 默认 Deflate，变换组压缩字节平面 NPY。

1 级和 3 级差分重排方案的节省率相差 0.56 个百分点，1 级写入吞吐高约 28%。按照预先确定的 2 个百分点规则选 1 级。调整字节平面还原方式后重新测试，相同方案的字节数和最终选择均未改变。[优化前测量](#evidence-4)

### 正式读写路径

另测正式的逐帧校验、编码与回读函数。压缩路径包括压缩前摘要计算、独立压缩上下文、Zstd 内容校验和、数组头检查、数值范围检查与解码后摘要核对。旧 NPY 没有原始摘要。索引已载入内存，计时不含 CARLA 渲染、CSV 解析和场景检查。对测试临时文件单独发出 `POSIX_FADV_DONTNEED` 后再随机读一遍，内核可以忽略提示，不能保证每次都访问物理介质。

| 格式 | 写入 MiB/s | 含同步 MiB/s | 热读 P50 / P95 ms | 请求释放文件缓存后 P50 / P95 ms |
| --- | ---: | ---: | ---: | ---: |
| 旧 NPY | 3,299.5 | 1,099.1 | 0.167 / 0.183 | 1.305 / 1.393 |
| 新 ZST | 279.6 | 246.9 | 2.276 / 2.433 | 2.760 / 3.679 |

[正式路径结果](#evidence-5) · [逐轮读写明细](#evidence-6)。单帧读取比 NPY 慢，仍满足本次热读 P95 和持续写入吞吐的门槛。测量只覆盖这一台机器和这段城市道路，压缩率会随内容变化。

## 数据格式与读取

[编码实现](../core/rt_distance.py)使用单后缀 `0000009303.zst`，兼容现有索引对十位帧号的检查。每个文件为一帧启用内容校验和的 Zstandard 数据，解压后是标准 NPY v1 数组，形状为 `(4, H, W)`，元素为 uint8。通道按最低字节至最高字节排列。把每个像素的 float32 原始位模式视作小端 uint32，保留每行首值，其他列用当前整数减去左侧整数，按 2³² 取模。解码沿列累加并按相同规则取模，再将位模式还原成 float32。该变换保留正负零、次正规数和 100000 m 未命中值。直接解压得到的是差分字节平面，读取距离请使用下列接口。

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

[三路联合读取](RT_LENS_CN.md#配置和数据读取)及预览自动核对索引中每帧的 `<sensor>_raw_sha256`。散列输入为仿真回调的连续 float32 像素字节，不含文件头。启用批次来源校验时，磁盘文件摘要仍独立保留。直接调用 `read_distance(path, height, width)` 可在无索引时读单帧，但不能识别被另一张合法同尺寸图替换的情况。

## 复跑

从仓库根目录按 [运行环境](../AGENTS.md) 准备虚拟环境和 CARLA 1.0。常规录制只新增 `requirements.txt` 中的 zstandard 依赖。LZ4 仅供对比实验。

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

[性能基准](../tests/benchmark_rt_distance.py)需要既有 60 帧六路 NPY 录制。没有本地旧归档时可直接运行[实录回归](../tests/smoke_rt_storage.py)，它独立计算同批数据的 NPY 大小。指定 `--stage capture` 只录制，`--stage audit` 对同一路径离线核验。基准和实录均需新建输出目录。复跑时按本机可用 CPU 核号和连续四个空闲端口调整命令。

## 2026-12-25 实录结果

以干净的本地提交 `6d7dfdc`、原配置 SHA-256 `dd04cfcd7be06c507120b9ff22f34fd0e63a82239476baa4dbe8444e696806bf` 录制。客户端和服务端均为 CARLA 1.0，GeForce RTX 4090 离屏渲染。Town10HD_Opt、ClearNoon、种子 17，5 辆配置车辆、2 辆背景车、4 名过街行人均生成。实录前的[标准快照](#evidence-7)和[输入指纹](#evidence-8)保留在本机。

- 第 9303–9362 帧，20 Hz、3 秒。录制与验收均退出 0，`status=complete`。六路 RGB、六路距离、六路实例与一路 HSS 各 60 条，共 1,140 条观测。世界快照、车辆、索引及传感器时钟逐帧核对，缺失、重复、乱序和最大时间差均为 0。
- 360 张距离图共 110,592,000 个 float32 值，解码后的原始字节摘要与写入前全部相同。独立使用系统 Zstandard CLI 1.5.5 解压，再以移位和 64 位前缀和还原各行，与录制时的摘要逐张一致。保留 1,457,743 个 100000 m 未命中值，与实例天空像素吻合。
- 三路同机位实测外参差为 0。类别轮廓到 RGB 边缘最差帧中位误差 1 px，相邻机位距离重投影最差帧中位误差 5.63 mm，HSS 为 6.76 cm。全部 HSS 投影内部样本的 P95 仍为 10.08 m，和[原有跨视点误差](RT_LENS_CN.md#hss-与相机视点差异)一致。压缩验收不能替代可见性判断。
- 同一批 360 张图按 `np.save` 逐张计量为 442,414,080 字节，实际 ZST 共 194,318,208 字节，节省 **56.08%**。该比较只计距离文件。按 20 Hz 外推，每仿真小时的距离文件从 530.90 GB 降到 233.18 GB。
- 整段录制实际占盘 497.99 MB。前次相同 YAML 的 19 路 NPY 录制为 746.59 MB，本次减少约 33.30%。启动至退出 119.84 秒，逐帧 tick 加保存中位数 1,145.68 ms，前次为 1,144.39 ms。两次独立短录的 PNG 压缩大小及运行负载可能不同。以本次三秒样本外推整套数据约 597.59 GB/仿真小时，不能当作持续一小时的实录结果。

[实录目录](#evidence-9) · [汇总报告](#evidence-10) · [逐张摘要](#evidence-11) · [独立解码](#evidence-12) · [逐帧几何](#evidence-13) · [离线预览](#evidence-14)

[全传感器一秒实录](#evidence-15)和[离线复验](#evidence-16)覆盖 17 类、20 路、400 条观测。[固定平面和双车](#evidence-17)、[此前 NPY 录制](#evidence-18)与 [444 项单元测试](#evidence-19)均通过。对全传感器实录副本的第 9158 帧分别注入截断、尾随字节、校验和损坏、拼接第二帧和调换成下一张合法距离图，[五种异常](#evidence-20)均被拒绝。源录制 492 个文件校验和不变。实录和测试报告保存在本机，不进入 Git。

## 本地验证资料

以下路径相对于采集机上的仓库根目录。实录数据和生成的报告未纳入 Git。

- <a name="evidence-1"></a>输入指纹 — `raw_data/audits/rt_storage_20261225/optimized/inputs.json`
- <a name="evidence-2"></a>逐轮计时 — `raw_data/audits/rt_storage_20261225/optimized/measurements.json`
- <a name="evidence-3"></a>选型结果 — `raw_data/audits/rt_storage_20261225/optimized/report.json`
- <a name="evidence-4"></a>优化前测量 — `raw_data/audits/rt_storage_20261225/benchmark/report.json`
- <a name="evidence-5"></a>正式路径结果 — `raw_data/audits/rt_storage_20261225/indexed/report.json`
- <a name="evidence-6"></a>逐轮读写明细 — `raw_data/audits/rt_storage_20261225/indexed/measurements.json`
- <a name="evidence-7"></a>标准快照 — `raw_data/audits/rt_storage_20261225/criteria.md`
- <a name="evidence-8"></a>输入指纹 — `raw_data/audits/rt_storage_20261225/frozen.sha256`
- <a name="evidence-9"></a>实录目录 — `raw_data/audits/rt_storage_20261225/town10/takes/record_2026_1225_2238`
- <a name="evidence-10"></a>汇总报告 — `raw_data/audits/rt_storage_20261225/town10/report.json`
- <a name="evidence-11"></a>逐张摘要 — `raw_data/audits/rt_storage_20261225/town10/checks.json`
- <a name="evidence-12"></a>独立解码 — `raw_data/audits/rt_storage_20261225/independent.json`
- <a name="evidence-13"></a>逐帧几何 — `raw_data/audits/rt_storage_20261225/town10/pixels.json`
- <a name="evidence-14"></a>离线预览 — `raw_data/audits/rt_storage_20261225/preview.mp4`
- <a name="evidence-15"></a>全传感器一秒实录 — `raw_data/audits/rt_storage_20261225/all/report.json`
- <a name="evidence-16"></a>离线复验 — `raw_data/audits/rt_storage_20261225/all/replay.json`
- <a name="evidence-17"></a>固定平面和双车 — `raw_data/audits/rt_storage_20261225/reference/result.json`
- <a name="evidence-18"></a>此前 NPY 录制 — `raw_data/audits/rt_storage_20261225/legacy.json`
- <a name="evidence-19"></a>444 项单元测试 — `raw_data/audits/rt_storage_20261225/unit.log`
- <a name="evidence-20"></a>五种异常 — `raw_data/audits/rt_storage_20261225/corruption.json`
