# 一份 YAML 的生成、复跑和结果核验

[English version](CAPTURE_HANDOFF.md)

## 验收标准

2026-12-16。以 [T3、T4](UPSTREAM_CAPTURE_PLAN_CN.md#首个里程碑与交接) 和 [Town12 样例](../config/examples/capture.yaml) 为基准。每次执行独占一套本机 CARLA 1.0 世界，保留命令、退出码、工具版本、输入 SHA-256、运行清单和逐帧校验结果。

| 用例 | 通过条件 |
| --- | --- |
| A1 只生成 | 无服务时离线生成并校验自包含 YAML。Town12、HardRainNight、5 辆背景车、前视 RGB 与车顶旋转 LiDAR，20 Hz 采 10 秒共 200 步。不得启动服务或创建录制目录。 |
| A2 执行 | 正式 CLI 读取 A1 的原文件，成功生成 1 辆主车和 5 辆背景车。检查原样归档、两个版本号、地图天气、每路 200 个相同的连续帧号、时钟、位姿、世界标签与 400 条可解码的观测。相对输出根下也要能找到本地模拟器回放日志。 |
| A3 复跑 | 用同一文件在独立 CLI 进程重跑，生成不同目录。核对配置哈希、地图天气、传感器参数、实际车数及完整组数。允许绝对帧号和像素不同。单独说明复跑操作者。 |
| A4 局部修改 | 另存 5 秒版本，解析后只有 recording.frame_total 从 200 变为 100。实录并解码 100 组。不得改变原始文件和原归档。 |
| A5 无效输入 | 拼错字段、传感器重名均离线报出字段路径。重复 YAML 键须定位到行，合法模板继承仍可用。缺图在线报地图名和失败状态，实际车辆和观测数为零，所有失败均返回非零。 |
| A6 中断与重试 | 只在测试入口阻断第四帧起的前视相机回调。要求非零退出、报告传感器和最后成功帧、前三组可读、第四组不可见。用原配置在新目录重试成功，旧目录保持可核验。 |

对照验证还要求错配 YAML、缺文件、图像或点云损坏时，逐帧工具返回非零。完整数据通过校验才可报告成功。故障注入不修改生产配置或正常渲染时限。

已有 Town10HD 批次还需通过清单核验。只选 `batch_acceptance.json` 发布的正式段，逐段核对配置哈希、首末帧、帧数、各蓝图实际解码数量及批次总数。种子 17、73、131 三段合计 7,200 组、93,600 条观测，预验收与中断尝试不得计入。清单重复引用、段缺失、配置错配或总数不符均返回非零。

## 复跑中发现的背景车抽样问题

A2、A3 的 25 项请求与结果对照一致，但在两份首帧快照中，5 辆背景车的出生位置全部不同。原来省略 `recording.seed` 时，Traffic Manager 使用 42，而背景车抽样使用未固定的 Python 全局随机数。

补充验收要求两处默认种子同为 42，显式种子优先，保留独立的 `pedestrians.seed`。在相同 1.0 发行包上，用相同 Town12 YAML 独立实录两次，按首帧世界标签核对五辆背景车的位置集合，允许 1 cm 误差。用不同种子做对照，要求抽样结果变化。没有记录背景车种子的历史实录不得被报告为已固定默认种子。

## 日常使用

从项目根目录执行，环境与地图安装见 [AGENTS.md](../AGENTS.md)。生成和验证配置只用本地文件。助手按[项目技能](../.agents/skills/carla-dataset-capture/SKILL.md)区分只生成、修改、执行和复跑。人工操作也可以直接执行这些命令。

```sh
mkdir -p raw_data
d=$(mktemp -d "$PWD/raw_data/handoff-XXXXXXXX")
.venv/bin/python tools/config_capture.py "$d/capture.yaml"
.venv/bin/python tools/config_validate.py "$d/capture.yaml"
.venv/bin/python tools/config_capture.py "$d/short.yaml" --from-config "$d/capture.yaml" --duration 5
.venv/bin/python tools/config_capture.py "$d/alternate.yaml" --from-config "$d/capture.yaml" --seed 17
```

`--duration` 单位为仿真秒，必须对应整数个世界步。`--map` 指定地图，`--weather` 指定预设，`--background` 指定含固定出生点的背景车总数。`--seed` 接受 0 到 2147483647。未修改的自包含输入原样复制，有修改或引用外部路线时重新序列化 YAML 并嵌入路线，不保留原注释与排版。输出路径必须尚不存在，原文件保持不变。跨机器交接需确保目标主机有相同地图包和可用蓝图。

下列命令启动本机独占服务。选择连续四个空闲端口，复跑时使用新输出根。已有专用服务可改用 `--host` 和 `--port` 并去掉 `--launch-server`。服务会重载世界，录制期间由该客户端独占 tick。

```sh
.venv/bin/python data_recorder.py --config "$d/capture.yaml" --port 3470 --launch-server --output-root "$d/first"
.venv/bin/python tools/verify_recording.py "$d/first"/record_* --config "$d/capture.yaml"
```

正式录制和核验都应返回 0。核验器只读，输出 JSON。清单的 `status` 和 `failure_reason` 反映当时的录制结果。`passed` 和 `error` 反映本次核验。文件损坏时，即使原来录制完成也会核验失败。中断录制的 `verified_frame_groups` 和 `last_verified_frame` 只覆盖核验通过的已提交部分。每路观测计数按实际成功解码的文件或数据行统计，当前失败组中已经解码的单路观测可能比完整组多一个。[通用核验器](ARCHITECTURE_CN.md)使用 `core/` 和 `config/`，可独立于采集服务与测试目录部署。

坐标检查包括车辆姿态与世界标签、带相对外参的车载传感器与车体、具名行人轨迹和世界标签。车体与行人位置误差小于 1 mm，车载外参位置误差小于 5 mm，旋转矩阵元素误差小于 0.0001。首帧用车辆标签数量检查已生成数量的下限，静态地图车辆也可有车辆标签，不能单靠这一项识别每辆动态背景车。仅有位姿而无相对外参时仍核对时间和有限数值。路径、索引、时钟和逐帧格式核验的范围见[读取接口](RECORDING_READER_CN.md)和[各传感器验收](SENSOR_ACCEPTANCE_CN.md)。

## 错误、重试和批次

下列测试入口专门模拟 `ego_vehicle/rgb_front` 从第四个采样组起持续缺失，只缩短该传感器在故障帧的等待时间。前两条预期退出 1，另起一段正常录制重试。保留原目录。

```sh
.venv/bin/python tests/inject_sensor_timeout.py --config "$d/capture.yaml" --port 3500 --launch-server --output-root "$d/a6"
.venv/bin/python tools/verify_recording.py "$d/a6"/record_* --config "$d/capture.yaml"
.venv/bin/python data_recorder.py --config "$d/capture.yaml" --port 3510 --launch-server --output-root "$d/retry"
.venv/bin/python tools/verify_recording.py "$d/retry"/record_* --config "$d/capture.yaml"
.venv/bin/python data_recorder.py --config "$d/alternate.yaml" --port 3530 --launch-server --output-root "$d/seed17"
.venv/bin/python tests/validate_traffic_seed.py "$d/first"/record_* "$d/retry"/record_* "$d/seed17"/record_*
```

对已有 Town10HD 正式批次执行 `.venv/bin/python tools/verify_recording.py --batch 批次目录 --workers 3`。每个子进程只处理一段，默认串行。此命令验证原始数据与批次记录，遮挡再现首帧的物理射线判定仍由[专用验收程序](TOWN10HD_CORRECTED_BATCH_CN.md)完成。

## 2026-12-16 实测记录

Linux、RTX 4090、CARLA 客户端与服务端均为 1.0。官方 MCP `carla-agentic-tools 0.6.0` 通过本机 stdio 发现并读取 `run-carla-ue58-server`，先决条件检查返回 0。[环境证据](#evidence-1) · [所有实录的命令、退出码和最终核验](#evidence-2)

录制时在 `72b8cad` 基础上进行本轮开发，清单记录 `tool_worktree_dirty=true`。A2、A3、A4 和 A6 的故障段在统一默认种子前采集，重试及后两次种子对照使用修正后的代码。下方链接指向本机忽略目录，原始数据不进入 Git。

| 操作 | 实际结果 |
| --- | --- |
| A1 生成 | 无服务时生成，未产生录制目录。输入、样例和输出 SHA-256 均为 `4fdc4d64bb3a22a7bcfaa7a429ea13ece7eb58a9ed2486aa95707d27f5f94c6a`。[校验日志](#evidence-3) |
| A2 执行 | 132–331 帧，1 辆主车、5 辆背景车，RGB 和 LiDAR 各 200 条。相对输出根下找到模拟器回放日志。[实录](#evidence-4) |
| A3 独立执行 | 独立子代理在新会话从终端执行，129–328 帧。配置哈希、参数、实际车数等 25 项通过，仍保留真人交接项。[对照](#evidence-5) |
| A4 仅改时长 | 解析后只有总步数变为 100。126–225 帧完整，两路各 100 条。另一个子代理按技能生成的两个文件与本轮输入分别逐字节相同。[5 秒 YAML](#evidence-6) |
| A5 失败 | 拼写错误、重名和重复键均由校验与录制 CLI 拒绝，未建录制目录。缺图 `TownMissing99` 实机返回 1，状态 failed，未生成车辆和采集传感器。[离线错误](#evidence-7) · [在线错误](#evidence-8) |
| A6 中断与重试 | 第 102 帧实际丢弃 RGB 回调，1 秒后超时。99–101 帧可读。第 102 帧 LiDAR 已落盘，读取器拒绝该残缺组。相同配置的新目录完成 127–326 帧，重试后旧目录仍可读。[部分录制](#evidence-9) · [重试](#evidence-10) |

修正后的两次默认种子实录各 200 组，首帧五辆背景车的位置集合最大匹配误差为 0 m。只将种子改成 17 后，113–312 帧的另外 200 组实录有不同的背景车分布。此项检验首帧抽样，未要求像素或此后的全部轨迹完全相同。[原先的差异](#evidence-11) · [修正后的三次位置对照](#evidence-12)

在独立副本中替换输入 YAML、移走或损坏第 133 帧 RGB 和 PLY，五项反例均被检出。[反例结果](#evidence-13) · [无采集主体的 Town01_Opt 三帧实录](#evidence-14)

历史短录制复查限于有配置哈希和版本、1–59 个完整帧组的 52 段本机实录。51 段通过，覆盖 15 类传感器、334 组和 1,280 条观测。`record_2026_1130_2300` 第 4416053 帧的鱼眼朝向与记录的光学外参不符。核验失败，保留原始文件。[历史核验结果](#evidence-15) · [单元测试](#evidence-16)

对已有修正渲染的 Town10HD 批次使用 3 个解码进程复核，耗时 4 分 19 秒。种子 17、73、131 各 2,400 个帧组，合计解码 43,200 张鱼眼图、43,200 张实例图、7,200 份 HSS 点云。每帧核对四名行人的名字、ID、时钟和位姿，共 28,800 条轨迹记录，均与世界快照一致。未将预验收或中断尝试计入。此次是离线复核，原始实录保留在原目录。[批次核验报告](#evidence-17)

最终通过 243 项单元测试和项目技能格式校验。实录服务均已关闭。

## 本地验证资料

以下路径相对于采集机上的仓库根目录。实录数据和生成的报告未纳入 Git。

- <a name="evidence-1"></a>环境证据 — `raw_data/audits/handoff_20261216/official_mcp.json`
- <a name="evidence-2"></a>所有实录的命令、退出码和最终核验 — `raw_data/audits/handoff_20261216/handoff.json`
- <a name="evidence-3"></a>校验日志 — `raw_data/audits/handoff_20261216/a1.log`
- <a name="evidence-4"></a>实录 — `raw_data/audits/handoff_20261216/a2/record_2026_1216_1225/`
- <a name="evidence-5"></a>对照 — `raw_data/audits/handoff_20261216/a3.compare.json`
- <a name="evidence-6"></a>5 秒 YAML — `raw_data/audits/handoff_20261216/short.yaml`
- <a name="evidence-7"></a>离线错误 — `raw_data/audits/handoff_20261216/a5_offline.json`
- <a name="evidence-8"></a>在线错误 — `raw_data/audits/handoff_20261216/a5.json`
- <a name="evidence-9"></a>部分录制 — `raw_data/audits/handoff_20261216/a6.json`
- <a name="evidence-10"></a>重试 — `raw_data/audits/handoff_20261216/retry.json`
- <a name="evidence-11"></a>原先的差异 — `raw_data/audits/handoff_20261216/before_seed.json`
- <a name="evidence-12"></a>修正后的三次位置对照 — `raw_data/audits/handoff_20261216/seeds.json`
- <a name="evidence-13"></a>反例结果 — `raw_data/audits/handoff_20261216/a2_negative.json`
- <a name="evidence-14"></a>无采集主体的 Town01_Opt 三帧实录 — `raw_data/audits/handoff_20261216/world.json`
- <a name="evidence-15"></a>历史核验结果 — `raw_data/audits/handoff_20261216/history.json`
- <a name="evidence-16"></a>单元测试 — `raw_data/audits/handoff_20261216/unit_final.log`
- <a name="evidence-17"></a>批次核验报告 — `raw_data/audits/handoff_20261216/town10hd_final.json`
