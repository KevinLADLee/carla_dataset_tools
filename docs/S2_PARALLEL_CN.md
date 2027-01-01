# S2 · 单机并行采集

[English version](S2_PARALLEL.md)

## 使用方式

在 Linux 上从仓库根目录运行，预留端口 3670–3673、3680–3683 和两台服务所需显存。[示例](examples/batch_demo.sh)用两个独立托管服务运行 [S2 两项短任务](S2_BATCH_CN.md#运行和恢复)，随后离线核验发布结果。

```sh
bash docs/examples/batch_demo.sh parallel
```

每次运行都会在 `raw_data/` 下新建目录。复制终端打印的命令即可查进度（`--status`）、恢复本批次（`--wait-lock 180`）或复验 `batch/batch_acceptance.json`（`--batch`）。

若使用[常驻 Epic 离屏服务](../AGENTS.md)，在命令末尾加 `--external`。两个服务应使用独立用户目录，分别加 `-carla-rpc-port=3670` 和 `-carla-rpc-port=3680`。每个世界只允许一个客户端推进时钟。

- `--ports` 至少给两个 RPC 端口。每实例连续四端口用于 RPC、流、辅助通信和 Traffic Manager（RPC + 3，外部串行用 8000）。本例占 3670–3673、3680–3683。同机同用户批次锁拒绝冲突。恢复须沿用原实例及顺序。
- `--launch-server` 每次尝试独立启停服务，否则自行管理外服。空闲即派发，每实例一次一项。`--start-interval` 用秒错开地图加载。磁盘检查累计在途和新任务。
- 跳过失联服务。临时错误后短暂停派，优先健康实例。无可用服务且无在途尝试时暂停，不扣待办次数。旧录制器退出后才可原端口重启。
- 调度器退出后再恢复。存活录制器持锁。恢复时从计划或初始化日志取设置，等锁后复核已完成段，发现损坏即停。失败尝试另存。全部通过才按输入顺序发布 `batch_acceptance.json`。

## 检测串帧

1. 用计划哈希、任务 ID 和尝试号关联目录、主机及 RPC/TM 端口。采集前查地图、实际天气、世界 ID 和 TM 端口，每步核对快照世界和帧号。不同世界可同号。
2. 写盘后 `frame_sources.csv` 记实例、时间及传感器文件和世界快照的 SHA-256，与索引同步提交。复算摘要并核对标定、位姿、时间和解码结果。摘要仅检出写后变化。GNSS、IMU 聚合表逐行查。旧串行档免来源表。

## 复跑对照

需要能用 `nvidia-smi` 采样的单显卡主机，另留端口 8000。这项长时故障测试在并行阶段会终止自建的首个服务进程组及调度器。

```sh
bash docs/examples/parallel_checks.sh compare
```

[脚本](examples/parallel_checks.sh)在本地冻结 100 份 S2 请求，依次运行并验证单服对照、八项预检及并行复跑。结果在新输出目录的 `parallel/comparison.json`。若要复用 [100 项验收计划](S2_BATCH_CN.md#实机验收--2026-12-16)，在命令末尾加 `raw_data/s2-check/batch`。

默认都使用当前代码。若本地有压缩前提交 `5a1e505` 的可信工作副本，可在批次目录后追加该副本路径，复现历史单服基线。仅单服对照会通过 `--code-root` 使用该副本。

## 实测对照 · 2026-12-18

CARLA 1.0，Epic 可见性修正相同。Town01_Opt、Town02_Opt 分别配 ClearNoon、HardRainNight，各 25 项（96 个不同哈希）。按序核对 YAML 哈希、计划、状态、目录、端口、种子、场景及发布清单。单车前视 RGB 和 16 线旋转 LiDAR，每项 20 Hz 录 10 步。

| 并行故障测试 | 恢复结果 |
| --- | --- |
| [预验收](#evidence-1) | 每服四项，80 组、160 条通过。副本保留文件名和索引，换入另实例的图像或点云均定位到 49,125 帧。 |
| [断服](#evidence-2) | 40 项通过后，任务 41 在 Town01_Opt 连接 TM 时终止 3670。120 秒超时，退出 1，零提交。131.91 秒后恢复。3680 完成 42–53 并重试 41 成功。 |
| [调度器 SIGKILL](#evidence-3) | 60 项后仅用目录和 `--wait-lock 180` [恢复](#evidence-4)。任务 61–62 沿用 PID 2563507、2563634，各 10 帧通过，`recovered=true`，退出码 `null`。 |

[单服](#evidence-5)与[双服](#evidence-6)各通过 100 项。双服共 101 次尝试，仅 41 重试。3670、3680 各[发布](#evidence-8) 44、56 项，跨服成功时间重叠 463.12 秒，同服无重叠。重启保留 63 个目录 inode、61 份已结束清单哈希。重跑未增尝试或目录。

[核验](#evidence-9)逐组匹配 1,000 份时钟、世界快照、RGB 和点云（2,000 条观测），无串帧、漏采或重复。用 3680 图像或点云替换 3670 的 50,008 帧均报摘要错误。预览、标注及传感器检查仅见正式项。

### 单张 RTX 4090 容量

[计时](#evidence-7)从服务就绪后提交至发布，含故障恢复，不含终态重跑和额外离线核验。每秒采样服务、调度器和存活录制器，排除测试脚本。RSS 合计常驻内存，PSS 分摊共享页。`nvidia-smi` 整卡读数含桌面。

| 指标 | 单服 | 双服 |
| --- | ---: | ---: |
| 首次 / 最终通过 | 100 / 100 | 99 / 100 |
| 全批耗时（秒） | 1,051.76 | 625.61 |
| 任务/小时 | 342.28 | 575.44 |
| 帧组/小时 | 3,422.83 | 5,754.38 |
| 前 40 项（秒） | 424.41 | 218.96 |
| 前 40 项吞吐（项/小时） | 339.29 | 657.65 |
| RSS 均值 / 峰值（GiB） | 5.17 / 7.36 | 8.53 / 13.52 |
| PSS 均值 / 峰值（GiB） | 4.94 / 7.21 | 8.02 / 13.23 |
| 显存均值 / 峰值（GiB） | 10.51 / 13.22 | 17.99 / 22.22 |
| 样本数 | 1,052 | 626 |

**此负载建议最多双服，启动间隔 4 秒。** 峰值 22,755/24,564 MiB（92.6%），余 1,809 MiB。无故障前 40 项吞吐为单服的 1.94 倍，全批 1.68 倍，节省 426.15 秒。六鱼眼、HSS 或大地图须重测。TM 沿用 120 秒渲染超时，延迟端口复用，宜单独评估连接时限。

## 本地证据

以下路径相对采集机仓库中的 `raw_data/audits/s2_parallel_20261218/`，未纳入 Git。

- <a name="evidence-1"></a>预验收 — `probe/result.json`
- <a name="evidence-2"></a>断服 — `parallel/server_fault.json`
- <a name="evidence-3"></a>中断 — `parallel/interrupted_state.json`
- <a name="evidence-4"></a>恢复 — `parallel/resume.command.json`
- <a name="evidence-5"></a>单服 — `single/result.json`
- <a name="evidence-6"></a>双服 — `parallel/result.json`
- <a name="evidence-7"></a>容量 — `parallel/comparison.json`
- <a name="evidence-8"></a>发布 — `parallel/batch/batch_acceptance.json`
- <a name="evidence-9"></a>核验 — `parallel/verify.log`
