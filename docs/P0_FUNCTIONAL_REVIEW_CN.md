# CARLA 1.0 首版功能审查

[English version](P0_FUNCTIONAL_REVIEW.md)

## 修复前冻结的验收标准

基线为 `f4b0262`。仅验收项目已承诺支持的 CARLA 1.0 功能。阻断正常入口、损坏或漏写数据、静默错配、校验误放行、故障后漏采或重复发布等可复现问题优先修复。新格式、性能优化、体验和架构建议记入 [TODO](../TODO.md)。每项修复保留失败复现和回归用例。

| 范围 | 通过条件 |
| --- | --- |
| 采集 | 校验原 YAML，专用 1.0 服务录制。Town02_Opt 全传感器短测 20 帧，17 类 20 路共 400 条。Town10HD 六组鱼眼 RGB、距离、实例加 HSS 共 19 路，60 帧共 1,140 条。清单 complete，逐帧与世界轨迹、时间戳、索引和配置一致，按各自已有脚本验收，退出释放服务。 |
| 解析 | 独立离线复验全传感器和 19 路，各路计数和帧号一致。360 张距离图解码后与写前 float32 摘要逐张一致。沿用几何验收阈值。已有 NPY 距离图仍可读取。对独立副本注入缺失或错帧，必须检出，禁止用相邻帧补位。 |
| 调度 | 两图两天气，每组至少两份 YAML。注入一次传感器超时、中断调度器、移走源配置后恢复，再重放。按计划逐任务核对唯一正式发布、完整帧组、来源及解码数，未完成尝试不能混入，重放不再录制。并行隔离和重启路径跑自动化测试。 |
| 工具 | 盘点 tools 的公开命令，核对依赖、参数和输入格式。实际运行生成、校验、单段和批次核验、预览，视频可逐帧解码。对受影响入口检查正确输入与失败退出。图形工具用离屏数据检查，标明未人工验证的交互。 |

全量离线单测通过，实录保留代码版本、配置摘要、退出码及报告。单次 P0 功能审查与发布前长录和百任务压力回归分开记录。只在本地操作。

## 2026-12-26 审查结论

按上表四项标准通过。另加的 V2X 每链路每帧恰好一条消息检查失败，详见下文。采集、解析、批量调度和工具分组并行审查。实录使用干净提交 `82aad74`，后续 `fb59410` 只改离线工具、标注及其测试。所有证据保存在本地，含[冻结标准和输入摘要](#evidence-1)、[补测配置摘要](#evidence-2)和[最终 471 项单测日志](#evidence-3)。

### 影响使用的修复

- 采集时统一检查 YAML、内置配置及内存请求的背景车生成数。生成不足和自定义 V2X 主动发送失败会终止录制。无传感器的路侧站仍确认世界帧。预检拒绝世界保留名和派生的 `*_raw_file` 列重名，索引构造时再检查重复列。
- Town02_Opt 仅有 101 个出生点。内置 `kitti` 和 `bev` 将原先无法生成的 200 辆背景车按配置原注释改为 10 辆。修正 `v2x_test` 路侧站坐标，右手系 YAML 的 Y 为 −180 m，对应 CARLA 世界的 +180 m。
- 核验器补查雷达、IMU、GNSS、CAM 和自定义 V2X 的实际挂载位姿，以及固定路侧站的坐标。此前[仅挪用前帧雷达位姿即可漏检](#evidence-4)，修复后[六个反例](#evidence-5)均拒绝。
- 串行调度器连接外部服务前探测 RPC 端口，离线时暂停，保留任务尝试次数。参见[恢复方式](S2_BATCH_CN.md#运行和恢复)。
- JSON 转 YAML 保留内联主体、传感器、录制步数和步长，引用缺失或验证失败会报错，已有文件不覆盖。批量转换用 `python tools/config_convert.py requests/ --batch -o converted/`。生成划分文件需指定新文件，如 `python tools/data_generate_imageset.py NEW.txt 15 25 --step 3`。
- KITTI、YOLO 自动遍历时警告并跳过缺配对传感器的机位，明确指定不合格机位则失败。修复雷达预览、空帧显示、无桌面 DVS 统计、图像读写失败退出码及配置列表错误处理。调试观察器退出不再重载世界，地图工具仅显式指定地图才切换。

### CARLA 1.0 新实录与负例

| 工作负载 | 核验结果 |
| --- | --- |
| [Town01_Opt 基础采集](#evidence-6) | 同一服务两轮各 3 帧，退出后恢复异步推进。调试观察器中断后世界 ID 保持不变。 |
| [Town02_Opt 全传感器](#evidence-7) | 10049–10068 帧，当前支持的 17 类、20 路、400 条观测，最大时间差 0。与[独立回读](#evidence-8)一致。 |
| [Town10HD_Opt 19 路](#evidence-9) | 种子 17，8958–9017 帧。六机位 RGB、距离、实例及 HSS 共 1,140 条观测，与世界轨迹逐帧对齐，最大时间差 0。[360 张距离图](#evidence-10)的 110,592,000 个 float32 值写前和回读摘要一致，较 NPY 节省 56.08%。 |
| [破坏副本](#evidence-11) | 分别移除鱼眼、HSS、世界对象，保留时钟替换雷达位姿，或在原文件名下换入相邻帧距离图。五次都在 10057 帧返回 1，最后通过帧均为 10056。 |
| [配置短录](#evidence-12) | 各保存 3 帧，`kitti` 和 `bev` 背景车均为 10/10。`default` [仅凭清单](#evidence-13)找到 6 个主体、7 路和 21 条观测。无挂载路侧站通过。强制造成背景车 0/1 和 145 字节 V2X 超长消息时均返回 1，提交帧组均为 0。V2X 额外断言见下节。 |
| [串行故障恢复](#evidence-14) | Town01_Opt、Town02_Opt 与 ClearNoon、HardRainNight 交叉，各 2 项。共 4 份不同 YAML、8 项任务、9 次尝试。首次 7/8，最终 8/8。[独立批次回读](#evidence-15)核对 80 帧组和 160 条观测。无漏采、重复发布或尝试重叠。 |

[离线启动](#evidence-16)时没有消耗任何尝试。第 3 项第四帧 RGB 超时，失败尝试的 3 个部分帧组留存但未发布。第 6 项录制中强制结束调度器，移走原 YAML 后从快照恢复，接纳已完成的子进程结果，再次重放新增尝试和录制均为 0。

[光追几何标准](RT_LENS_CN.md)按逐帧样本数和中位数验收。天空错配 0，最差边缘距离中位数 1 像素。前向 HSS 每帧最少 27,228 个样本，最差帧中位绝对误差 6.76 cm。合并样本的中位数为 4.56 cm，P95 达 10.08 m。高分位误差仍需按可见性和表面类型排查，不能据此保证每个投影点都重合。

### V2X 额外检查未通过

`v2x_test` [常规校验通过](#evidence-17)，3 帧共 15 条观测，其中 9 条是接收端帧记录。六条有向链路均收到过消息。额外要求每帧每条链路恰好收到一条时，实际为 14 条，按此假设应为 18 条。因此保留原始 `profiles/report.json` 中的 `passed=false`。

按[事件接收语义](SENSOR_LIDAR_NAV_V2X_CN.md)另录两个 20 帧对照。逐帧核对接收时间、站号、主体、消息数及索引，两个配置均保存了 60 条接收端帧记录。[逐链路统计](#evidence-18)显示，城市信道收到 116 条，120 个链路帧中有 12 个未收到，另有 8 条同源同帧的额外消息。关闭衰落后收到 120 条，仍有 4 个空位和 4 条额外消息。现有消息没有发送序号，无法分辨迟到、重复或丢失。保留所有原始事件，不补位或去重。

### 工具与历史录制

- [23 个命令](#evidence-19)的 `--help` 全部成功。[配置列表](#evidence-20)覆盖 13 个内置配置。全传感器 [JSON 往返](#evidence-21)保留 3 个主体、20 路、20 步和步长 1。雷达 20 帧 1,857 个点的 XYZ 一致，[DVS](#evidence-22)统计 1,639,161 个事件。预览视频 [72 帧全部可解码](#evidence-23)。未人工操作图形桌面。
- 新录 [KITTI](#evidence-24) 两辆车导出并回读 6 张标注图，指定缺 LiDAR 的路侧站返回 1。该段未产生 YOLO 正样本，另用既有双灯[白天](#evidence-25)与[夜间](#evidence-26)录制重新导出，共 432 个框，类别错误 0。
- 离线回读既有 [NPY 距离图录制](#evidence-27)的 1,140 条观测、[三条 120 秒路线](#evidence-28)的 7,200 帧组及 93,600 条观测、[双实例 100 任务](#evidence-29)的 1,000 帧组及 2,000 个来源文件。这两项长录与压力测试仍需在候选版本重新实录，见 [TODO](../TODO.md)。

### 复跑核心检查

按[开发流程](../AGENTS.md)设置环境，在仓库根目录顺序运行。每个服务从指定端口起预留连续四个端口，另留出 Traffic Manager 的 8000 端口。故障注入仅针对测试脚本启动的服务和新目录。

```sh
set -e
out="raw_data/p0-$(date +%Y%m%d-%H%M%S)"
python -m unittest discover -s tests
python tests/smoke_all_sensors.py --output "$out/all" --port 3760
python tests/smoke_all_sensors.py --verify-only "$out"/all/record_*
python tests/smoke_rt_storage.py "$out/town10" --port 3770
python tools/verify_recording.py "$out"/town10/takes/record_*
python tests/smoke_capture_batch.py "$out/queue" --per-cell 2 --port 3780
python tools/verify_recording.py "$out/queue/batch" --batch --workers 2
```

## 本地验证资料

以下路径相对于采集机上的仓库根目录。实录数据和生成的报告未纳入 Git。

- <a name="evidence-1"></a>冻结标准和输入摘要 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/frozen.sha256`
- <a name="evidence-2"></a>补测配置摘要 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/profiles/inputs.sha256`
- <a name="evidence-3"></a>最终 471 项单测日志 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/unit-final.log`
- <a name="evidence-4"></a>仅挪用前帧雷达位姿即可漏检 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/parse/before.json`
- <a name="evidence-5"></a>六个反例 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/parse/controls.json`
- <a name="evidence-6"></a>Town01_Opt 基础采集 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/profiles/basic.log`
- <a name="evidence-7"></a>Town02_Opt 全传感器 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/all/report.json`
- <a name="evidence-8"></a>独立回读 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/all/replay.json`
- <a name="evidence-9"></a>Town10HD_Opt 19 路 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/town10/report.json`
- <a name="evidence-10"></a>360 张距离图 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/town10/checks.json`
- <a name="evidence-11"></a>破坏副本 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/offline.json`
- <a name="evidence-12"></a>配置短录 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/profiles/report.json`
- <a name="evidence-13"></a>仅凭清单 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/profiles/manifest.log`
- <a name="evidence-14"></a>串行故障恢复 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/queue/result.json`
- <a name="evidence-15"></a>独立批次回读 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/queue/again.json`
- <a name="evidence-16"></a>离线启动 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/queue/offline_state.json`
- <a name="evidence-17"></a>常规校验通过 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/profiles/v2x_test-verify.log`
- <a name="evidence-18"></a>逐链路统计 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/radio/messages.json`
- <a name="evidence-19"></a>23 个命令 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/help-final.tsv`
- <a name="evidence-20"></a>配置列表 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/config_list.log`
- <a name="evidence-21"></a>JSON 往返 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/final-tools/roundtrip.yaml`
- <a name="evidence-22"></a>DVS — `raw_data/audits/p0_functional_20261226-VCiIpDnM/dvs.log`
- <a name="evidence-23"></a>72 帧全部可解码 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/preview.json`
- <a name="evidence-24"></a>KITTI — `raw_data/audits/p0_functional_20261226-VCiIpDnM/final-tools/kitti.log`
- <a name="evidence-25"></a>白天 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/final-tools/day/acceptance.json`
- <a name="evidence-26"></a>夜间 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/final-tools/night/acceptance.json`
- <a name="evidence-27"></a>NPY 距离图录制 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/npy.json`
- <a name="evidence-28"></a>三条 120 秒路线 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/town-history.json`
- <a name="evidence-29"></a>双实例 100 任务 — `raw_data/audits/p0_functional_20261226-VCiIpDnM/parallel-history.json`
