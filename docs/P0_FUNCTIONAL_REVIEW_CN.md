# CARLA 1.0 首版审查

[English version](P0_FUNCTIONAL_REVIEW.md)

**2026-12-26，采集、解析、调度、工具四项通过。附加 V2X 断言失败。** 对照 `f4b0262` 优先修复阻断、丢失、错配、误放行和漏录重发。保留反例和测试，改进见 [TODO](../TODO.md)。

实录 `82aad74`，`fb59410` 仅改离线工具、标注与测试。[标准和摘要](#evidence-1) · [补充输入](#evidence-2) · [471 项单测通过](#evidence-3)

## 修复

- 对 YAML、内置配置和内存请求统一校验背景车数，不足或自定义 V2X 发送失败即停。无传感器路侧站仍确认帧。预检拒绝世界保留名及 `*_raw_file` 冲突，索引再查重。
- Town02_Opt 仅 101 个出生点，`kitti` 和 `bev` 背景车从 200 改 10。`v2x_test` 路侧 Y 右手系 −180 m，CARLA +180 m。
- 核验固定站及雷达、IMU、GNSS、CAM、自定义 V2X 挂载。[前帧雷达位姿](#evidence-4)曾漏检，现拒[六例](#evidence-5)。
- [串行调度](S2_BATCH_CN.md#运行和恢复)先探测外部 RPC，离线暂停不耗尝试。
- JSON 转换保留内联主体、传感器、步数与步长，拒缺引用、无效输入及覆盖。划分用新文件。

```sh
python tools/config_convert.py requests/ --batch -o converted/
python tools/data_generate_imageset.py NEW.txt 15 25 --step 3
```

KITTI、YOLO 自动跳过缺配对机位并告警，显式指定不合格机位时返回失败。修复雷达和空帧预览、无桌面 DVS、图像读写退出码与配置列表。退出观察器时保留世界，地图工具仅在指定地图时切换。

## 实录验收

独占服务校验原 YAML。须清单完整、独立解码与配置、索引、轨迹、时钟逐帧一致，退出释放服务。禁邻帧补位。

| 场景 | 结果 |
| --- | --- |
| [Town01_Opt](#evidence-6) | 两轮各 3 帧，退出恢复异步，中断观察器世界 ID 不变。 |
| [Town02_Opt](#evidence-7) | 10049–10068，17 类 20 路 400 条，零时差，[回读](#evidence-8)一致。 |
| [Town10HD_Opt](#evidence-9) | 种子 17，8958–9017。六组 RGB、距离、实例加 HSS，19 路 1,140 条零时差。[360 张](#evidence-10)共 110,592,000 个 float32 摘要一致，比 NPY 省 56.08%。 |
| [损坏副本](#evidence-11) | 缺鱼眼、HSS、世界文件，保时换雷达位姿或换邻帧距离图，均于 10057 退出 1，最后通过 10056。 |
| [配置](#evidence-12) | 每个配置各录三帧，修复的两个配置均生成 10/10 辆背景车。[默认清单](#evidence-13)识别 6 主体 7 路 21 条。无挂载路侧站通过。生成 0/1、发送 145 字节均退出 1，零提交。 |
| [串行](#evidence-14) | Town01_Opt、Town02_Opt 各配 ClearNoon、HardRainNight，每组 2 项。四份 YAML，8 项 9 次，从 7/8 到 8/8。[复验](#evidence-15) 80 组 160 条，无漏重或重叠。 |

[离线启动](#evidence-16)零尝试。第 3 项第四帧 RGB 超时，留三组未发布。第 6 项运行时强制停止调度器并移走源文件，恢复时凭快照接纳已完成的子进程结果。重放无新增。自动化测试覆盖并行重启和隔离。

[几何](RT_LENS_CN.md)按每帧样本数和误差中位数验收。无天空错配，最差帧的边缘距离中位数为 1 px。前向 HSS 每帧 ≥27,228 点，最差中位绝对误差 6.76 cm，总中位 4.56 cm，P95 为 10.08 m。仍需按可见性和表面排查。

## V2X 附加断言失败

[常规 `v2x_test`](#evidence-17)通过，3 帧 15 条含 9 条接收端帧记录。六条有向链路均有消息，但实收 14 条，按每帧每链路恰好一条的假设应有 18 条。`profiles/report.json` 保留 `passed=false`。

按时间、站号、主体、数量及索引查[事件](SENSOR_LIDAR_NAV_V2X_CN.md)。两轮各 20 帧 60 条接收记录。[120 链路帧](#evidence-18)城市收到 116（缺 12 多 8），无衰落 120（缺 4 多 4）。无序号无法区分延迟、重复及丢失，不补齐或去重。

## 工具与归档

- [23 个命令](#evidence-19) `--help` 通过，[列出 13 配置](#evidence-20)。[JSON 往返](#evidence-21)保留 3 主体 20 路 20 步，步长 1。雷达 20 帧 1,857 点 XYZ 一致。[DVS](#evidence-22) 1,639,161 事件，[视频](#evidence-23) 72 帧全解码。桌面未手测。
- [KITTI](#evidence-24) 两车六图回读，指定缺激光路侧站退出 1。该段未产生 YOLO 正样本，另用既有双灯[白天](#evidence-25)与[夜间](#evidence-26)录制导出 432 个框，无分类错误。
- [NPY](#evidence-27) 回读 1,140 条，[三条 120 秒路线](#evidence-28) 7,200 组 93,600 条，[双实例 100 项](#evidence-29) 1,000 组 2,000 文件。[候选版本](../TODO.md)仍须重录长段及压力测试。

## 复跑

[配置环境](../AGENTS.md)后从根目录串行执行，每服务预留连续四端口，另留 8000。仅向新目录和自启服务注入故障。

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

## 本地证据

采集机目录 `raw_data/audits/p0_functional_20261226-VCiIpDnM/`，数据和报告均未入库。

- <a name="evidence-1"></a>`frozen.sha256`
- <a name="evidence-2"></a>`profiles/inputs.sha256`
- <a name="evidence-3"></a>`unit-final.log`
- <a name="evidence-4"></a>`parse/before.json`
- <a name="evidence-5"></a>`parse/controls.json`
- <a name="evidence-6"></a>`profiles/basic.log`
- <a name="evidence-7"></a>`all/report.json`
- <a name="evidence-8"></a>`all/replay.json`
- <a name="evidence-9"></a>`town10/report.json`
- <a name="evidence-10"></a>`town10/checks.json`
- <a name="evidence-11"></a>`offline.json`
- <a name="evidence-12"></a>`profiles/report.json`
- <a name="evidence-13"></a>`profiles/manifest.log`
- <a name="evidence-14"></a>`queue/result.json`
- <a name="evidence-15"></a>`queue/again.json`
- <a name="evidence-16"></a>`queue/offline_state.json`
- <a name="evidence-17"></a>`profiles/v2x_test-verify.log`
- <a name="evidence-18"></a>`radio/messages.json`
- <a name="evidence-19"></a>`help-final.tsv`
- <a name="evidence-20"></a>`config_list.log`
- <a name="evidence-21"></a>`final-tools/roundtrip.yaml`
- <a name="evidence-22"></a>`dvs.log`
- <a name="evidence-23"></a>`preview.json`
- <a name="evidence-24"></a>`final-tools/kitti.log`
- <a name="evidence-25"></a>`final-tools/day/acceptance.json`
- <a name="evidence-26"></a>`final-tools/night/acceptance.json`
- <a name="evidence-27"></a>`npy.json`
- <a name="evidence-28"></a>`town-history.json`
- <a name="evidence-29"></a>`parallel-history.json`
