# S2 单实例批量采集

[English version](S2_BATCH.md)

本文记录单实例模式。需要并行时参见[多实例运行与验收](S2_PARALLEL_CN.md)。

## 实施前验收标准

2026-12-16。验收对象是同一专用 CARLA 1.0 世界上串行运行的多个独立任务。任务失败后从头重录到新目录，已写出的部分观测作为故障证据保留。目标为每个计划任务恰好一份可发布结果。不同任务的绝对世界帧号允许重叠。

1. **计划可复跑。** 顺序提交多份自包含 YAML，离线校验并冻结每项的原始字节、SHA-256、顺序、任务 ID、帧组数和重试上限。相同 YAML 在不同位置表示有意重复。无效输入、外部路线依赖、恢复时替换配置或改变顺序须在录制前明确拒绝。仅凭批次目录即可重启。
2. **状态可追溯。** 启动录制前落盘尝试编号、路径和运行状态，运行中更新心跳和已提交帧组数。每次尝试独立日志和目录，记录退出状态、失败原因、结果路径。正常采集、部分完成、配置错误、故障重试、重试耗尽、空间不足均有明确结果。状态与发布清单采用原子替换，单批次及同一专用服务不得有两个调度器同时驱动。
3. **中断有边界。** 正常停止后不再领取新任务。强制停止调度器时，尚在运行的录制器持有互斥锁。恢复先核对状态、归档哈希、已落盘录制与逐帧验收结果。已完成任务和已录完尚未发布的尝试均不得再次录制。已发布数据损坏时明确报错，不静默覆盖。全部完成后再运行一次，新增尝试和新增录制目录均为零。
4. **有限重试。** 单路超时、运行中断和临时服务故障可重试。永久配置错误不重试，次数上限跨重启生效。失败尝试不得出现在正式批次，也不得令剩余独立任务漏跑。校验未通过的批次返回非零。
5. **实机负载。** 目标 100 个短任务，Town01_Opt、Town02_Opt 与 ClearNoon、HardRainNight 交叉组合，每组 25 个。使用 20 Hz、单车、前视 RGB 与旋转 LiDAR，每项 10 帧，含同内容的不同任务。中途注入一次相机第四帧回调缺失，并在另一次录制进行时强制停止调度器，在原目录重启。检查尝试记录、真实录制目录与清单三者一一对应。
6. **数据验收。** 成功任务 100 个，正式帧组 1,000 个，逐条解码 2,000 条观测，逐帧核对时钟、位姿、车辆与世界标签。缺失、重复发布、错误复用均为零。预期仅发生一次失败重试，另有 3 个部分帧组不计入正式数据。报告首次及最终成功率、墙钟吞吐与磁盘占用，区分真实录制与模拟故障。

## 运行和恢复

从仓库根目录运行。使用 CARLA 1.0 和 Linux 本地文件系统。小批次可让每次尝试独占启动和关闭一个服务。先选择连续四个空闲端口，生成两份自包含请求。

```sh
mkdir -p raw_data
work=$(mktemp -d "$PWD/raw_data/queue-XXXXXXXX")
.venv/bin/python tools/config_capture.py "$work/day.yaml" --from-config config/examples/long_capture.yaml --duration 0.5 --map Town01_Opt --weather ClearNoon
.venv/bin/python tools/config_capture.py "$work/night.yaml" --from-config config/examples/long_capture.yaml --duration 0.5 --map Town02_Opt --weather HardRainNight
batch="$work/batch"
.venv/bin/python tools/capture_batch.py "$batch" "$work/day.yaml" "$work/night.yaml" --port 3650 --launch-server --max-attempts 2
```

要在整个批次复用同一进程，按 [AGENTS.md](../AGENTS.md) 启动专用 Epic 服务，提交时改用 `--host 127.0.0.1 --port 2000`，省略 `--launch-server`。实录验收脚本在 3650 端口采用这一方式。每份请求仍会独立加载地图、设置天气、初始化演员和恢复世界。不要让其他客户端驱动该世界。调度器按本机用户锁定批次目录、RPC 和 TM 端口。外部服务使用 TM 8000，录制器自管服务使用 RPC 端口加 3。锁只协调本机的批次调度器，其他机器或直接调用录制器的进程须由使用方隔离。

批次运行中可从另一个终端读取已持久化进度。重启只提供原批次目录即可，下面的 `--wait-lock` 允许等待仍在录制的子进程退出。最后一行不连接 CARLA。

```sh
.venv/bin/python tools/capture_batch.py "$batch" --status
.venv/bin/python tools/capture_batch.py "$batch" --wait-lock 180
.venv/bin/python tools/verify_recording.py "$batch" --batch --workers 2
```

- 串行连接外部 CARLA 时，领取任务前先探测 RPC 端口。TCP 无法连接时，批次暂停并返回 1，未领取的任务不消耗尝试次数。服务恢复后，对原批次目录运行上述恢复命令即可。端口可连仍可能发生 RPC 超时。已完成批次可离线复核，`--launch-server` 模式由录制器启动服务。
- 任务按参数顺序编号。同一 YAML 可提交多次。新批次要求空目录。含 `route.from_file` 的请求先执行 `.venv/bin/python tools/config_capture.py frozen.yaml --from-config original.yaml`。全部配置先离线校验。首份初始化日志落盘前中断需重新提供 YAML，之后可以根据目录内快照恢复。复传 YAML 时会核对原始字节和顺序。
- `--max-attempts` 含首次尝试，默认 2，首次创建后固定。默认重试间隔 2 秒，可用 `--retry-delay` 修改。串行任务从首次写入初始化日志起保存服务地址、启动模式和空间阈值。首次状态持久化后才移除初始化日志。恢复时未显式指定的参数沿用上次状态。Python 调用见[批次接口](ARCHITECTURE_CN.md#直接提交和恢复批次)。
- 每次领取前检查剩余空间。门槛为 `--min-free-gib` 加上 `--gib-per-sim-hour` 乘以本项仿真小时数，默认分别是 1 和 0。若使用 [S1 的长时负载](S1_CAPTURE_CN.md)，可从 `--min-free-gib 5 --gib-per-sim-hour 12` 开始。不同机位和短任务开销需重新测量。空间不足时批次暂停，未领取的作业不消耗次数。清出空间或调整门槛后重新执行恢复命令。这项检查无法预留物理空间。
- SIGINT 或 SIGTERM 让调度器等待当前尝试结束，再停止领取。SIGKILL 仅终止调度器时，子进程继承文件锁，继续向独立日志和目录写入。恢复时先获取锁，随后逐帧核对已完成录制。上次未能收取的退出码保留为 `null`。若调度器与录制器都中断，以录制器的 `complete` 终态为准。仍为 `running` 的检查点只保留已提交数据，即使最后一个可采样帧已经写出，也无法证明剩余世界步和收尾已经完成。
- 传感器超时、临时 RPC 或 I/O 错误、进程中断可在剩余预算内重试。未知错误、配置错误、地图不可用及数据核验失败停止该任务，仍继续其余任务。部分结果不拼接，不修改原始观测。永久失败或次数耗尽后使用新批次提交修正的请求。队列暂停、失败、锁冲突、归档或已发布结果不匹配均返回非零。
- 仅在可信的本地采集目录执行核验。正式结果须同时满足调度器成功退出、批次清单通过和独立核验 `passed=true`。检查受控复用和逐帧读取时，用完整相对路径或任务 ID 定位，录制目录名只有分钟精度。

## 可追溯文件

| 文件 | 用途 |
| --- | --- |
| `batch_plan.json` | 有序任务、原始路径、每项原始字节 SHA-256、地图天气、帧组数、时长、尝试上限和整体哈希 |
| `jobs/job-000001/capture.yaml` | 任务的冻结请求。恢复不访问原始路径 |
| `batch_state.json` | 批次状态、服务设置、心跳、每次尝试的进度、命令、PID、退出码、错误和结果路径 |
| `jobs/job-000001/attempt-001/recorder.log` | 一次录制的标准输出与错误输出，同目录下的 `record_*` 含数据和 `dataset_info.json` |
| `batch_acceptance.json` | 全部任务核验通过后一次性发布。每项只选择一个尝试，包含绝对首尾帧、组数、配置哈希、种子和各蓝图解码数量 |

任务状态从 `pending` 进入 `running`，可重试时经过 `retrying`，最终为 `complete` 或 `failed`。状态按原子替换写入。录制子进程运行期间约每秒刷新一次，帧组进度取最近一次提交的索引。调度器异常退出后，磁盘状态可能仍为 `running`，恢复以文件锁和录制清单为准。批次发布前目录发现不会暴露任何尝试。直接使用单段核验命令仍能诊断失败的录制。

## 实录复跑

选择没有已有数据的新目录。测试启动一个带可见性修正的专用服务并在结束时关闭，需 RPC 端口段及外部 TM 8000 空闲。故障注入只在测试脚本内生效。加 `--per-cell 2` 可先跑 8 项。

```sh
.venv/bin/python tests/smoke_capture_batch.py raw_data/audits/s2_replay --port 3650
.venv/bin/python tools/verify_recording.py raw_data/audits/s2_replay/batch --batch
.venv/bin/python tests/test_sensor_data_format.py --data-dir raw_data/audits/s2_replay/batch
```

脚本移走自行生成的源 YAML 后再恢复。逐项比对提交文件、冻结请求、状态、目录、inode、录制清单和离线解码结果。重复运行前后比较所有尝试目录、录制目录与清单哈希。注入的故障会保留在原尝试的日志和部分录制里。

## 实录结果

主批次通过。使用 [S1 机位模板](../config/examples/long_capture.yaml)，每项 10 个世界步，20 Hz，车载 320 × 240 RGB 和 16 线旋转 LiDAR。每两组提交一次索引。四种组合各有一对内容相同的 YAML，100 个任务共 96 个不同哈希。全部 101 次尝试的起止时间均未重叠。

| 地图 | 天气 | 首次通过 | 最终通过 | 正式帧组 | RGB / LiDAR |
| --- | --- | ---: | ---: | ---: | ---: |
| Town01_Opt | ClearNoon | 24 | 25 | 250 | 250 / 250 |
| Town01_Opt | HardRainNight | 25 | 25 | 250 | 250 / 250 |
| Town02_Opt | ClearNoon | 25 | 25 | 250 | 250 / 250 |
| Town02_Opt | HardRainNight | 25 | 25 | 250 | 250 / 250 |
| 合计 | | 99 | 100 | 1,000 | 1,000 / 1,000 |

首次成功率 99%，最终 100%。漏采、重复发布、重启后替换成功目录均为 0。全批再次执行后新增尝试和录制目录均为 0。单独运行传感器核验、预览列表和带世界快照的标注输入检查，均只读到 100 项正式结果。第 3 项只使用第 2 次尝试。

从服务就绪后提交到调度器发布共 1,053.97 秒，含独立加载地图、故障、恢复及逐项核验，不含服务冷启动、终态空跑和外部复核。共 50 秒有效仿真，折合每墙钟小时 341.56 个任务、3,415.65 个完整帧组。批次目录分配 196,476,928 字节（187.375 MiB），含快照、日志、索引和失败尝试，不含外部服务器目录。按此负载折合 14.15 GB/仿真小时。频繁重载和固定开销占比高，容量数据只适用于本次短作业。

本机原始数据与日志位于 `raw_data/audits/s2_20261216/`，不进入 Git。[汇总与时间重叠复核](#evidence-1) · [正式清单](#evidence-2) · [逐项解码报告](#evidence-3) · [标注输入检查](#evidence-4)

## 故障与回归证据

2026-12-16，使用 RTX 4090，CARLA Linux 发行包及配套 Python wheel 均为 1.0。测试脚本使用真实世界、演员和传感器。测试进程负责选择丢弃回调的时机和终止本次调度器，正式入口不含测试开关。

- 第 3 项的第一次尝试从第 4 组起丢弃 `ego_vehicle/rgb_front` 回调。录制器在世界帧 29205 超时，退出码 1。前 3 组可以独立核验，包含 3 张图和 3 份点云。第二次尝试重新录满 10 组。[部分录制核验](#evidence-5)
- 第 6 项录制器已连上服务且清单仍为 `running` 时，只对调度器发送 SIGKILL。移走原 YAML 目录后，使用原批次路径和同一 RPC 端口重启。新调度器等录制器释放锁，逐帧核验并接回同一 inode 的原目录。仍是第 1 次尝试，`recovered=true`，未取得的退出码为 `null`。[中断时的录制清单](#evidence-6) · [中断前后的目录比对基准](#evidence-7)
- 主批次重启显式传入 3650 端口。补齐服务参数持久化后，在同样四种组合上用最终脚本另跑 8 项。重启只传目录和 `--wait-lock 180`，不传原 YAML、主机或端口。第 6 项沿用原尝试，第 7、8 项自动连接 3650。共 9 次尝试，正式 80 帧组、160 条观测，重叠、漏采、重复发布、空跑新增均为零。[补充实录](#evidence-8) · [恢复命令](#evidence-9)
- 代码回归覆盖快照写入中断、重复配置、恢复期间再次中断、录制器死亡、重试耗尽、状态与清单错配、空间不足、锁冲突以及未发布数据隔离。[计划测试](../tests/test_batch_plan.py) · [调度测试](../tests/test_capture_batch.py) · [发布测试](../tests/test_batch_publication.py)
- 保留 Town10HD 专项批次入口及原有清单读取方式。对已录制的修正配置三段重新核验，7,200 帧、43,200 张鱼眼图、43,200 张实例参考图和 7,200 份 HSS 全部通过。[Town10HD 核验报告](#evidence-10)

## 本地验证资料

以下路径相对于采集机上的仓库根目录。实录数据和生成的报告未纳入 Git。

- <a name="evidence-1"></a>汇总与时间重叠复核 — `raw_data/audits/s2_20261216/full/result_recheck.json`
- <a name="evidence-2"></a>正式清单 — `raw_data/audits/s2_20261216/full/batch/batch_acceptance.json`
- <a name="evidence-3"></a>逐项解码报告 — `raw_data/audits/s2_20261216/full/verify.log`
- <a name="evidence-4"></a>标注输入检查 — `raw_data/audits/s2_20261216/full/label-check.txt`
- <a name="evidence-5"></a>部分录制核验 — `raw_data/audits/s2_20261216/full/partial.json`
- <a name="evidence-6"></a>中断时的录制清单 — `raw_data/audits/s2_20261216/full/interrupted_manifest.json`
- <a name="evidence-7"></a>中断前后的目录比对基准 — `raw_data/audits/s2_20261216/full/before_resume.json`
- <a name="evidence-8"></a>补充实录 — `raw_data/audits/s2_20261216/resume_only/result.json`
- <a name="evidence-9"></a>恢复命令 — `raw_data/audits/s2_20261216/resume_only/resume.command.json`
- <a name="evidence-10"></a>Town10HD 核验报告 — `raw_data/audits/s2_20261216/town10hd_regression.json`
