# 重构后 CARLA 1.0 实录回归

[English version](POST_REFACTOR_REGRESSION.md)

**2026-12-21 两项验收均通过。** Town10HD 三段各 120 秒，7,200 帧组的六路鱼眼、HSS 与世界轨迹最大时间差为 0 秒。双实例在断服和调度器重启后录满 100 项，串帧、漏采和重复发布均为 0。双实例沿用 S2 短任务负载，长录单独执行。

[实录前保存的标准](#evidence-1) · [标准摘要](#evidence-2) · [汇总与逐项证据](#evidence-3)

## 实录前确定的通过条件

使用本地提交 `ba680ac`、配套 Python API 和 RTX 4090。使用新目录，禁止用已有录制充当本轮样本。先完成双实例验收，释放 GPU 后再做长录。原始请求、渲染配置、故障日志和验收报告保留在本地。

### 双实例中断与恢复

- 复用[原 S2 计划](S2_PARALLEL_CN.md)的 100 项快照，按位置核对 SHA-256。Town01_Opt 和 Town02_Opt 分别组合 ClearNoon 和 HardRainNight，每种组合 25 项。先用每种组合两项做预验收，预验收不计入正式数据。两个 CARLA 服务使用独立进程、用户目录和连续四端口，必须有跨实例同时录制的时间段，同实例并发录制为零。
- 至少 40 个任务完成后，在第一个专用实例加载地图后终止该服务进程组。故障任务应留下可重试的失败记录，另一实例继续完成任务。待旧录制器退出后恢复原服务。至少 60 个任务完成且两个任务都在途时强制停止调度器，仅凭批次目录恢复，两个在途任务须保留原尝试、进程与目录。
- 正式结果须为 100 项、1,000 个 20 Hz 帧组、1,000 张 RGB 和 1,000 份 16 线旋转 LiDAR。仅故障任务重试一次，共 101 次尝试。任务、尝试、端口、世界 ID、地图天气、帧号与时间戳匹配，重算全部来源摘要并逐帧解码。用另一实例的图像和点云分别替换临时副本，必须在对应帧检出。串帧、同端口重叠、漏采、失败尝试入选、重复发布、终态重放新增尝试或录制目录均为零。相同 YAML 在不同计划位置是不同任务。

### Town10HD 长时间采集

- 使用[修正渲染基线](TOWN10HD_CORRECTED_BATCH_CN.md)原始三份 YAML。Town10HD_Opt、ClearNoon、Epic 离屏、64 spp 阻塞回读，17 西向、73 东向、131 南向，每段各 120 秒，独立启动服务。每段 20 Hz、2,400 个连续世界帧，首末时间戳间隔为 119.95 秒（累计容差 10 微秒，考虑单精度步长）。三段共 7,200 组。
- 六路鱼眼 RGB、六路配对实例相机、HSS 各路每段均为 2,400 条，全部 93,600 条观测逐帧解码。主索引、传感器索引、位姿、文件帧号与世界快照一致。缺失、重复、乱序、额外帧为零，时钟绝对偏差不超过 1 微秒。六个机位每帧都能检查鱼眼重投影。HSS 目标框内无回波与整帧缺失分别统计。
- 每帧世界对象 ID 唯一，段内 ID 与类别连续，位置有限，核对自车、背景车与四名行人轨迹。具名车辆状态和世界位置误差不超过 1 厘米。自车行程至少 50 米，检查点最近距离不超过 10 米，至少一辆背景交通车移动 5 米，四名行人均到达对侧。世界 ID 仅在本段内比较。
- 沿用专项射线核验，每段六个机位、八个具名目标每帧均有证据。每段至少一例车辆和一例行人完整遮挡后再现，所有满足条件的事件都须在几何首帧接回原实例码。首帧漏画、错码或延迟补配均不接受。
- 每次录制和核验退出码均为 0，正式段为 `complete` 且离线核验通过。采集、对齐、轨迹和专项事件分别报告。任一标准未满足时保留失败证据，不用缩短时长、降采样或剔除异常帧来获得通过。

## Town10HD 实录与逐帧对齐

使用与修正基线逐字节一致的三份 YAML。每段独立启动服务并按本段的绝对世界帧号和仿真时间关联，跨段允许世界帧号重叠。采集阶段用时 2 小时 23 分 9 秒，共录制 360 秒仿真数据。三段状态均为 `complete`，逐段验收和整批回读均通过。

| 种子与路线 | 世界帧范围 | 帧组 | 自车行程 | 距检查点最近 | 两辆背景车行程 | 轨迹与传感器最大时间差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [17 西向](#evidence-4) | 8990–11389 | 2,400 | 216.26 m | 0.36 m | 356.49 / 287.30 m | 0 s |
| [73 东向](#evidence-5) | 8148–10547 | 2,400 | 235.22 m | 0.18 m | 338.34 / 278.45 m | 0 s |
| [131 南向](#evidence-6) | 8909–11308 | 2,400 | 196.32 m | 0.18 m | 411.85 / 278.89 m | 0 s |

- **逐帧同步**　每段首末时间戳相差 119.95000179 秒。逐一核对主索引、13 路传感器索引和位姿、实际文件及世界快照。共解码 43,200 张鱼眼 RGB、43,200 张配对实例图和 7,200 份 HSS 点云，缺失、重复、额外帧与乱序均为 0。每个机位的 2,400 帧均完成鱼眼重投影核对。按段和机位统计，投影后类别边界在 RGB 边缘 3 像素内的平均占比为 93.24% 至 97.06%。
- **世界轨迹**　每段 154 个对象的 ID 和类别全程稳定，含 150 个车辆标签（包括地图车辆）和 4 名行人。逐帧核对 1,108,800 条世界标签，最大相邻帧位移约为 0.2964 米。5 辆具名车与 4 名过街行人的轨迹和世界快照位置差均为 0 米，另两辆背景车从清单的生成点 11 和 85 绑定 ID。每段 4 名行人均连续过街并到达对侧。
- **再现首帧**　按机位和目标计数，六个机位对八个目标共检查 345,600 条可见性记录。完整遮挡至少 3 帧后，共有 6 次行人与 3 次车辆再现，所有事件都在几何确认重新可见的首帧匹配原实例码。下表按“世界帧 / 实例码 / 框内 HSS 点数”列出结果。同一目标可被多个机位观测，几何确认前已有少量像素的情况也按几何帧检查。

| 路线 | 前向行人 | 左前行人 | 左前车辆 |
| --- | --- | --- | --- |
| [17 西向](#evidence-7) | 9183 / 2276 / 0 | 9207 / 2276 / 93 | 9213 / 1931 / 398 |
| [73 东向](#evidence-8) | 8341 / 2246 / 0 | 8365 / 2246 / 78 | 8371 / 1931 / 412 |
| [131 南向](#evidence-9) | 9102 / 2258 / 0 | 9126 / 2258 / 90 | 9132 / 1931 / 446 |

**框内回波与整帧完整性**　三次前向行人再现时，`return_02` 框内有效点数为 0。沿用专项验收规则，统计落在同帧世界包围盒中且高于盒底 18 厘米的点。三帧整云按西、东、南顺序各有 80,907、80,935、80,890 个点，另外三名行人的框内也都有回波。该目标在 23 个 tick 后（约 1.15 秒）才再次出现框内回波，三段分别为 10、9、9 个点。全批 7,200 份 HSS 文件点数范围为 57,310 至 83,736，文件长度全部与声明点数一致。相机与 HSS 按同一时钟采样，各自可见的目标范围可能不同。

**反例核验**　对[西向](#evidence-10)、[东向](#evidence-11)、[南向](#evidence-12)的副本分别注入前向鱼眼缺帧、后向鱼眼重帧、HSS 时间偏移 50 毫秒、同名世界文件替换为下一帧，12 项全部检出。另在[西向副本](#evidence-13)的第 9213、9183 帧交换同类车辆和行人的实例码，两处都命中对应再现首帧。独立的 HSS 时钟检查也拒绝了偏移 50 毫秒的数据。修改前后核对原件哈希一致。西向录制过程中，[前 200 组](#evidence-14)虽可回读，运行中状态按预期未被当作完成的录制。

[三段专项验收](#evidence-15) · [整批核验](#evidence-16) · [410 项单元测试](#evidence-17)

## 双实例实录与恢复

[8 项预验收](#evidence-18)在两个端口各完成 4 项，80 个帧组、160 条观测通过。以下数字只统计随后从空目录开始的 100 项正式实录。

| 里程碑 | 本轮证据 |
| --- | --- |
| 真实断服 | 前 40 项通过后，第 41 项在 3670 上加载 Town01_Opt。终止该服务后，录制器在获取 Traffic Manager 时等待 120 秒，退出码 1，提交 0 帧。故障尝试保留在原目录，未进入发布清单。 |
| 服务恢复 | 从注入故障到替代服务就绪为 132.63 秒。3680 在此期间完成第 42 至 53 项。3670 恢复后，第 41 项的第二次尝试录满 10 帧。 |
| 调度器恢复 | 60 项已完成时强制停止调度器。恢复仅传批次目录和 `--wait-lock 180`。第 61、62 项原进程和原目录均被接回，各提交 10 帧。原调度器没有取回它们的退出码，记录为 `null`。新调度器依据完整清单和逐帧核验接收两项。 |
| 终态重放 | 中断前已有的 63 个录制目录 inode 保持不变，61 份已结束尝试的清单哈希未变。正式发布 100 项，共 101 次尝试，只有第 41 项重试。终态重放未新增尝试或录制目录。 |

原始计划含 96 份不同的 YAML。按任务序号比较原请求、快照和实际录制的摘要，重复配置保留为不同任务。3670 完成 44 项，3680 完成 56 项。成功任务跨端口重叠 451.03 秒，同端口并发为 0。100 个任务的 1,000 个 tick 日志、世界快照、来源表和 2,000 份传感器文件都已核对，未发现串帧、漏采或重复发布。

**反例核验**　在临时副本中，将 3670 第 48,581 帧的 RGB 和点云分别换成来自 3680 的真实文件。保留目标文件名和索引，两次都在该帧因来源摘要不同而被拒绝。该检查验证归档后替换的检出能力，采集过程中的来源另由实例、世界 ID、快照、帧号和传感器时钟约束。

**运行边界**　从服务就绪到发布用时 615.66 秒，含故障和恢复。每秒采样一次，整卡显存最高 24,012 MiB，设备总量 24,564 MiB。两实例仅运行小型 RGB 与旋转 LiDAR 请求，六路鱼眼和 HSS 长录单独运行。此轮没有做双实例六路鱼眼的容量测试。

[故障回执](#evidence-19) · [恢复对账](#evidence-20) · [逐帧核验](#evidence-21) · [正式结果与反例](#evidence-22) · [资源采样](#evidence-23)

## 复跑

在仓库根目录按 [AGENTS.md](../AGENTS.md) 设置 `CARLA_ROOT`，保留 GPU 渲染。确认 3670–3673、3680–3683、3690–3693 未被其他服务使用。双实例测试会强制终止自己启动的第一个服务和调度器。每轮使用新目录，原始 100 项快照目录须存在。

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

命令覆盖正式采集、故障注入、恢复对账、逐段遮挡和整批解码。附加检查在本机验收目录中单独运行，保留[全部世界对象轨迹检查](#evidence-24)、[错配注入](#evidence-25)、[在途作业核对](#evidence-26)和[本轮汇总检查](#evidence-27)的脚本与输出。实录数据和这些本机审计文件不随 Git 提交。

## 本地验证资料

以下路径相对于采集机上的仓库根目录。实录数据和生成的报告未纳入 Git。

- <a name="evidence-1"></a>实录前保存的标准 — `raw_data/audits/post_refactor_20261221/acceptance.md`
- <a name="evidence-2"></a>标准摘要 — `raw_data/audits/post_refactor_20261221/criteria.sha256`
- <a name="evidence-3"></a>汇总与逐项证据 — `raw_data/audits/post_refactor_20261221/report.json`
- <a name="evidence-4"></a>17 西向 — `raw_data/audits/post_refactor_20261221/world_17.json`
- <a name="evidence-5"></a>73 东向 — `raw_data/audits/post_refactor_20261221/world_73.json`
- <a name="evidence-6"></a>131 南向 — `raw_data/audits/post_refactor_20261221/world_131.json`
- <a name="evidence-7"></a>17 西向 — `raw_data/audits/post_refactor_20261221/town/west_avenue/record_2026_1221_1912/reappearance.json`
- <a name="evidence-8"></a>73 东向 — `raw_data/audits/post_refactor_20261221/town/east_avenue/record_2026_1221_1957/reappearance.json`
- <a name="evidence-9"></a>131 南向 — `raw_data/audits/post_refactor_20261221/town/south_corridor/record_2026_1221_2050/reappearance.json`
- <a name="evidence-10"></a>西向 — `raw_data/audits/post_refactor_20261221/negative_17.json`
- <a name="evidence-11"></a>东向 — `raw_data/audits/post_refactor_20261221/negative_73.json`
- <a name="evidence-12"></a>南向 — `raw_data/audits/post_refactor_20261221/negative_131.json`
- <a name="evidence-13"></a>西向副本 — `raw_data/audits/post_refactor_20261221/west_identity_controls.json`
- <a name="evidence-14"></a>前 200 组 — `raw_data/audits/post_refactor_20261221/committed_prefix_17.json`
- <a name="evidence-15"></a>三段专项验收 — `raw_data/audits/post_refactor_20261221/town/batch_acceptance.json`
- <a name="evidence-16"></a>整批核验 — `raw_data/audits/post_refactor_20261221/town.batch.verify.json`
- <a name="evidence-17"></a>410 项单元测试 — `raw_data/audits/post_refactor_20261221/unit.log`
- <a name="evidence-18"></a>8 项预验收 — `raw_data/audits/post_refactor_20261221/probe/result.json`
- <a name="evidence-19"></a>故障回执 — `raw_data/audits/post_refactor_20261221/parallel/server_fault.json`
- <a name="evidence-20"></a>恢复对账 — `raw_data/audits/post_refactor_20261221/recovery.json`
- <a name="evidence-21"></a>逐帧核验 — `raw_data/audits/post_refactor_20261221/parallel/verify.log`
- <a name="evidence-22"></a>正式结果与反例 — `raw_data/audits/post_refactor_20261221/parallel/result.json`
- <a name="evidence-23"></a>资源采样 — `raw_data/audits/post_refactor_20261221/parallel/resources.json`
- <a name="evidence-24"></a>全部世界对象轨迹检查 — `raw_data/audits/post_refactor_20261221/check_world.py`
- <a name="evidence-25"></a>错配注入 — `raw_data/audits/post_refactor_20261221/check_misalignment.py`
- <a name="evidence-26"></a>在途作业核对 — `raw_data/audits/post_refactor_20261221/check_recovery.py`
- <a name="evidence-27"></a>本轮汇总检查 — `raw_data/audits/post_refactor_20261221/summarize.py`
