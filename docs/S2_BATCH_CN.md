# S2 · 单服批量采集

[English version](S2_BATCH.md)

在独占 CARLA 1.0 世界按序执行，每项只发布一个通过核验的录制。仅在可信的 Linux 本地目录中操作。[多实例](S2_PARALLEL_CN.md) · [Python 接口](ARCHITECTURE_CN.md#直接提交和恢复批次)

## 运行和恢复

从仓库根目录向空批次目录提交两份自包含请求。预留连续四端口供每次尝试独立启停服务。

```sh
mkdir -p raw_data
work=$(mktemp -d "$PWD/raw_data/queue-XXXXXXXX")
.venv/bin/python tools/config_capture.py "$work/day.yaml" --from-config config/examples/long_capture.yaml --duration 0.5 --map Town01_Opt --weather ClearNoon
.venv/bin/python tools/config_capture.py "$work/night.yaml" --from-config config/examples/long_capture.yaml --duration 0.5 --map Town02_Opt --weather HardRainNight
batch="$work/batch"
.venv/bin/python tools/capture_batch.py "$batch" "$work/day.yaml" "$work/night.yaml" --port 3650 --launch-server --max-attempts 2
```

复用[独占 Epic 服务](../AGENTS.md)时把 `--port 3650 --launch-server` 换成 `--host 127.0.0.1 --port 2000`。各项重载地图、天气和主体，结束后恢复世界。批次、RPC 和 Traffic Manager 端口（外部 8000，托管 RPC + 3）按本机用户加锁。其他用户、远端和直接录制器须另行隔离。

另开终端查进度。恢复时示例最多等锁 180 秒，最后离线核验。须调度退出 0、清单已发布且独立核验 `passed=true`。

```sh
.venv/bin/python tools/capture_batch.py "$batch" --status
.venv/bin/python tools/capture_batch.py "$batch" --wait-lock 180
.venv/bin/python tools/verify_recording.py "$batch" --batch --workers 2
```

### 领取任务前

- 离线校验全部请求，先内嵌 `route.from_file`。按顺序编号，允许重复。初始化日志写入前中断须重交，之后只需目录。重交时原始字节和顺序须一致。

```sh
.venv/bin/python tools/config_capture.py frozen.yaml --from-config original.yaml
```

- 日志保留至首次状态落盘。恢复沿用服务地址、启动模式和空间门槛，可显式覆盖。`--max-attempts` 含首次且固定，默认 2。`--retry-delay` 默认 2 秒。
- 可用 GiB 须 ≥ `--min-free-gib` + `--gib-per-sim-hour` × 仿真小时，默认 1 和 0。[S1 负载](S1_CAPTURE_CN.md)可从 5 和 12 起测，其他机位另测。检查不预占空间。
- 空间不足或外部 RPC 端口探测失败会暂停，不扣次数。端口不通返回 1，TCP 连通仍可能 RPC 超时。排障后恢复，已完成批次可离线复核。

### 恢复规则

| 情况 | 处理 |
| --- | --- |
| SIGINT、SIGTERM | 等当前尝试结束，停止领取。 |
| 调度器被杀 | 录制器持锁独立写日志。等锁释放后核对状态和哈希，逐帧验证再复用。未取得的退出码保留 `null`。 |
| 两者均中断 | 仅 `complete` 终态可验收。`running` 即使已有最后采样帧也只证明已提交前缀。 |
| 超时、中断、临时 RPC 或 I/O 错误 | 预算内换目录从头重试。保留中断片段，不拼接。 |
| 配置错误、缺图、核验失败、未知错误或次数耗尽 | 该项失败，其余继续。修正后新建批次，禁止覆盖损坏的发布结果。 |

暂停、失败、锁冲突和归档不符均返回非零。

## 追溯任务

用任务 ID 或完整相对路径定位。分钟级目录名和绝对世界帧号可能重复。

| 文件 | 内容 |
| --- | --- |
| `batch_plan.json` | 有序路径、YAML SHA-256、地图、天气、组数、时长、次数上限和计划哈希。 |
| `jobs/job-000001/capture.yaml` | 冻结请求，不依赖源文件。 |
| `batch_state.json` | 原子状态及设置。启动前记尝试，约每秒更新心跳和已提交进度，留命令、PID、退出码、错误和路径。 |
| `jobs/job-000001/attempt-001/recorder.log` | 标准输出与错误，同目录下有 `record_*/dataset_info.json`。 |
| `batch_acceptance.json` | 全部通过才原子发布。每项选一次，含首末帧、组数、摘要、种子及各蓝图解码数。目录发现隐藏未发布尝试。 |

任务由 `pending` 进入 `running`，可经 `retrying`，最终为 `complete` 或 `failed`。失败段可单独核验。

## 实机验收 · 2026-12-16

用新路径，预留 3650–3653 和 8000。测试独占启停带可见性修正的服务，仅在测试内注入故障。加 `--per-cell 2` 可跑八项。

```sh
.venv/bin/python tests/smoke_capture_batch.py raw_data/audits/s2_replay --port 3650
.venv/bin/python tools/verify_recording.py raw_data/audits/s2_replay/batch --batch
.venv/bin/python tests/test_sensor_data_format.py --data-dir raw_data/audits/s2_replay/batch
```

RTX 4090、Linux、CARLA 1.0 配套 wheel。[每项](../config/examples/long_capture.yaml)单车、320 × 240 RGB、16 线 LiDAR，20 Hz 录 10 步，每两组提交。每格一对重复请求，共 96 个不同哈希。

| 地图 | 天气 | 首次成功 | 最终成功 | 帧组 |
| --- | --- | ---: | ---: | ---: |
| Town01_Opt | ClearNoon | 24 | 25 | 250 |
| Town01_Opt | HardRainNight | 25 | 25 | 250 |
| Town02_Opt | ClearNoon | 25 | 25 | 250 |
| Town02_Opt | HardRainNight | 25 | 25 | 250 |

- [101 次尝试](#evidence-1)无重叠。首次 99 项，[发布](#evidence-2) 100/100。[解码](#evidence-3)核对时钟、位姿、车辆、世界标签和每路 1,000 条观测。预览和[标注](#evidence-4)仅见正式段，重跑无新增或替换。
- [任务 3](#evidence-5) 第 4 组起缺前视 RGB，29205 帧超时返回 1。保留三组可验，仅发布第 2 次的十组。
- [任务 6](#evidence-6) 录制中调度器遭 SIGKILL，移走源 YAML 后指定 3650 重启，沿用[原 inode](#evidence-7) 和首次尝试，`recovered=true`。设置持久化后[八项复测](#evidence-8)仅凭[目录与等锁参数](#evidence-9)恢复，任务 7–8 沿用 3650。九次尝试共 80 组、160 条。
- [计划](../tests/test_batch_plan.py)、[调度](../tests/test_capture_batch.py)和[发布](../tests/test_batch_publication.py)测试覆盖写入中断、再次恢复、锁冲突、重试耗尽、空间不足及状态不符。[Town10HD](#evidence-10) 复验三段 7,200 帧，鱼眼和实例图各 43,200 张，HSS 7,200 份。

**短任务容量。** 提交至发布 1,053.97 秒，仿真 50 秒，含重载、恢复和核验，不含冷启动与外部复验。每墙钟小时 341.56 项、3,415.65 组。含故障和日志、不含外服目录共 196,476,928 字节（187.375 MiB）。每仿真小时 14.15 GB 仅适用此频繁重载负载。

## 本地证据

以下路径相对采集机仓库中的 `raw_data/audits/s2_20261216/`，未纳入 Git。

- <a name="evidence-1"></a>汇总 — `full/result_recheck.json`
- <a name="evidence-2"></a>发布 — `full/batch/batch_acceptance.json`
- <a name="evidence-3"></a>解码 — `full/verify.log`
- <a name="evidence-4"></a>标注 — `full/label-check.txt`
- <a name="evidence-5"></a>残段 — `full/partial.json`
- <a name="evidence-6"></a>中断 — `full/interrupted_manifest.json`
- <a name="evidence-7"></a>目录 — `full/before_resume.json`
- <a name="evidence-8"></a>复测 — `resume_only/result.json`
- <a name="evidence-9"></a>恢复 — `resume_only/resume.command.json`
- <a name="evidence-10"></a>Town10HD — `town10hd_regression.json`
