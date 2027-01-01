# 重构后 CARLA 1.0 实录回归

[English version](POST_REFACTOR_REGRESSION.md)

**2026-12-21 两项通过。** 双实例断服与调度重启后恢复 100 个短任务，另录 Town10HD 三段 7,200 组零时差。提交 `ba680ac`、配套 Python API、RTX 4090。[冻结标准](#evidence-1) · [摘要](#evidence-2) · [报告](#evidence-3)

## 验收计划

新建目录，保存请求、渲染配置、日志、报告和失败证据。双实例结束释放 GPU 再长录。禁缩时、降采样或剔除异常。正式采集与核验须退出 0，清单 `complete`，独立离线验收通过。

- [S2 原计划](S2_PARALLEL_CN.md) 100 份快照按位置核 SHA-256，同配置不同项。Town01_Opt、Town02_Opt 各配 ClearNoon、HardRainNight，每组 25 项。隔离进程、用户目录及每服四端口。须跨服并发，禁止同服并发。
- [修正渲染](TOWN10HD_CORRECTED_BATCH_CN.md)三份 YAML 字节不变。Town10HD_Opt 每段独立启服，ClearNoon、Epic 离屏、64 spp 阻塞回读。各 120 秒 20 Hz，连续 2,400 帧，首末间隔 119.95 秒 ±10 µs。

## Town10HD 对齐

360 秒仿真耗时 2 小时 23 分 9 秒。每段须自车 ≥50 米，距检查点 ≤10 米，至少一背景车 ≥5 米，四人过街到达，均通过。仅段内比世界 ID 和时间，允许跨段帧号重叠。

| 种子与方向 | 帧段 | 自车（米） | 检查点（米） | 背景车（米） |
| --- | --- | ---: | ---: | ---: |
| [17 西](#evidence-4) | 8990–11389 | 216.26 | 0.36 | 356.49 / 287.30 |
| [73 东](#evidence-5) | 8148–10547 | 235.22 | 0.18 | 338.34 / 278.45 |
| [131 南](#evidence-6) | 8909–11308 | 196.32 | 0.18 | 411.85 / 278.89 |

- **时钟。** 各跨度 119.95000179 秒，主索引、13 路索引、位姿、文件及快照容差 1 µs。93,600 条均顺序解码，无缺重或额外帧。六机位 RGB、实例各 43,200 张，HSS 7,200 份。全部鱼眼逐帧重投影，按机位和路线统计，类别边界距 RGB 边缘 3 px 内平均占比 93.24%–97.06%。
- **轨迹。** 各段 154 个对象 ID 唯一、类别稳定，含 150 辆车（计地图标签）及四人。1,108,800 个位置有限，最大步移约 0.2964 米。五辆具名车与四人位置差零（车辆限 1 cm）。另两车按出生点 11、85 绑定。

### 首帧重现

逐帧核六机位八目标。每段至少各一次人、车全遮 ≥3 帧后重现。即使边缘提前可见，也须几何首帧接回原码，禁延迟补配。345,600 条可见性记录，六次行人和三次车辆重现全过。下列为世界帧 / 实例码 / 框内 HSS 点数。

| 路线 | 前向行人 | 左前行人 | 左前车辆 |
| --- | --- | --- | --- |
| [17 西](#evidence-7) | 9183 / 2276 / 0 | 9207 / 2276 / 93 | 9213 / 1931 / 398 |
| [73 东](#evidence-8) | 8341 / 2246 / 0 | 8365 / 2246 / 78 | 8371 / 1931 / 412 |
| [131 南](#evidence-9) | 9102 / 2258 / 0 | 9126 / 2258 / 90 | 9132 / 1931 / 446 |

前向重现时 `return_02` 框内高于底面 18 cm 的有效点为零。整云分别有 80,907 / 80,935 / 80,890 点，另三人均有回波。23 步（1.15 秒）后该目标恢复 10 / 9 / 9 点。整批点数与声明一致（57,310–83,736）。框内无点仍可整帧同步完整。

[西](#evidence-10)、[东](#evidence-11)、[南](#evidence-12)副本检出全部 12 例，含前鱼眼缺帧、后鱼眼重帧、HSS 偏移 50 ms、世界文件换下一帧。[换码](#evidence-13)在车辆 9213、行人 9183 帧即检出。HSS 独立核时也拒偏移。原件摘要不变。录制中[前 200 组](#evidence-14)可读，仍判未完成。

[三段](#evidence-15) · [批次](#evidence-16) · [410 项单测](#evidence-17)

## 双实例恢复

[八项预验收](#evidence-18)每组合两项，每口四项，80 组 160 条通过，不计入正式结果。

| 故障或检查 | 恢复要求与实测 |
| --- | --- |
| [断服](#evidence-19) | 40 项通过后，第 41 项在 3670 加载 Town01_Opt 后停该服务组。等 Traffic Manager 120 秒，退出 1，零提交，失败留档不发布。待录制器退出再启服。 |
| 重启 | 3670 恢复用 132.63 秒，其间 3680 完成 42–53 项。仅第 41 项重试，录满 10 帧。 |
| [调度中断](#evidence-20) | 60 项完成且两项在途时强制停止调度器。仅凭批次目录和 `--wait-lock 180` 恢复。61、62 项保留原进程、尝试和目录，各交 10 帧。退出码 `null`，凭完整清单及逐帧核验接收。 |
| 重放 | 101 次尝试发布 100 项，无新增尝试或目录。63 个原目录 inode 和 61 份终态清单摘要不变。 |

[逐帧审计](#evidence-21)。96 份不同 YAML 原件、快照和实录按序核摘要。3670/3680 完成 44/56 项，跨服重叠 451.03 秒，同口零并发。核尝试、端口、世界、地图、天气、快照与时间。20 Hz 共 1,000 步，RGB 和 16 线旋转激光各 1,000 文件均解码复核摘要。无串帧、漏采或重发。

[换件反例](#evidence-22)将 3670 第 48,581 帧 RGB 和点云分别换成 3680 原件，保留文件名与索引，均当帧摘要不符。此项验证归档后替换，采集来源还靠实例、世界及时间。

[资源](#evidence-23)。就绪至发布含恢复 615.66 秒，每秒采样，整卡峰值 24,012/24,564 MiB。仅小型 RGB/激光任务并发，未测双服六鱼眼容量。

## 复跑

仓库根目录按 [AGENTS.md](../AGENTS.md) 设置 `CARLA_ROOT`，启用 GPU 渲染，预留 3670–3673、3680–3683 和 3690–3693。需新目录与原 100 项快照。故障测试会终止自启的首个服务及调度器。

```sh
set -e
py=.venv/bin/python
out=$(mktemp -d "$PWD/raw_data/audits/post-refactor-XXXXXXXX")
src=raw_data/audits/s2_20261216/full/batch
for mode in probe parallel; do
    "$py" tests/smoke_parallel_batch.py "$mode" "$src" "$out/$mode" --port 3670
    "$py" tests/validate_parallel_batch.py "$out/$mode"
done
"$py" tools/town10hd_batch.py "$out/town" --port 3690 --reappearance --stage capture
"$py" tools/town10hd_batch.py "$out/town" --port 3690 --reappearance --stage audit
"$py" tools/verify_recording.py "$out/town" --batch --workers 3
"$py" tests/check_reappearance_faults.py "$out"/town/west_avenue/record_*
```

补充检查及输出仅存本机。[轨迹](#evidence-24) · [错配](#evidence-25) · [在途核对](#evidence-26) · [汇总](#evidence-27)

## 本地证据

采集机目录 `raw_data/audits/post_refactor_20261221/`，数据和报告均未入库。

- <a name="evidence-1"></a>`acceptance.md`
- <a name="evidence-2"></a>`criteria.sha256`
- <a name="evidence-3"></a>`report.json`
- <a name="evidence-4"></a>`world_17.json`
- <a name="evidence-5"></a>`world_73.json`
- <a name="evidence-6"></a>`world_131.json`
- <a name="evidence-7"></a>`town/west_avenue/record_2026_1221_1912/reappearance.json`
- <a name="evidence-8"></a>`town/east_avenue/record_2026_1221_1957/reappearance.json`
- <a name="evidence-9"></a>`town/south_corridor/record_2026_1221_2050/reappearance.json`
- <a name="evidence-10"></a>`negative_17.json`
- <a name="evidence-11"></a>`negative_73.json`
- <a name="evidence-12"></a>`negative_131.json`
- <a name="evidence-13"></a>`west_identity_controls.json`
- <a name="evidence-14"></a>`committed_prefix_17.json`
- <a name="evidence-15"></a>`town/batch_acceptance.json`
- <a name="evidence-16"></a>`town.batch.verify.json`
- <a name="evidence-17"></a>`unit.log`
- <a name="evidence-18"></a>`probe/result.json`
- <a name="evidence-19"></a>`parallel/server_fault.json`
- <a name="evidence-20"></a>`recovery.json`
- <a name="evidence-21"></a>`parallel/verify.log`
- <a name="evidence-22"></a>`parallel/result.json`
- <a name="evidence-23"></a>`parallel/resources.json`
- <a name="evidence-24"></a>`check_world.py`
- <a name="evidence-25"></a>`check_misalignment.py`
- <a name="evidence-26"></a>`check_recovery.py`
- <a name="evidence-27"></a>`summarize.py`
