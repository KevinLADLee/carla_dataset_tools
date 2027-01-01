# 生成、复跑和核验采集请求

[English version](CAPTURE_HANDOFF.md)

## 日常使用

按[环境说明](../AGENTS.md)在仓库根目录离线生成或修改 [Town12 请求](../config/examples/capture.yaml)。[采集技能](../.agents/skills/carla-dataset-capture/SKILL.md)区分生成、修改、执行和复跑。交接时核对地图和蓝图。

```sh
mkdir -p raw_data
d=$(mktemp -d "$PWD/raw_data/handoff-XXXXXXXX")
.venv/bin/python tools/config_capture.py "$d/capture.yaml"
.venv/bin/python tools/config_validate.py "$d/capture.yaml"
.venv/bin/python tools/config_capture.py "$d/short.yaml" --from-config "$d/capture.yaml" --duration 5
.venv/bin/python tools/config_capture.py "$d/alternate.yaml" --from-config "$d/capture.yaml" --seed 17
```

- 使用新路径。现样例注释已变，历史复验须用原归档。独立 YAML 无改动时原样复制，修改或嵌入外部路线时重排并丢弃注释，源文件不变。
- `--duration` 用仿真秒，须折算为整数步。`--map`、`--weather`、`--background`、`--seed` 分别指定地图、天气、含固定出生点的背景车总数和种子（0–2147483647）。

预留连续四端口。复用独占服务时用 `--host HOST` 替换 `--launch-server` 并设置 `--port`。录制器重载世界并独占时钟。每次换新目录，两条命令都须返回 0。

```sh
.venv/bin/python data_recorder.py --config "$d/capture.yaml" --port 3470 --launch-server --output-root "$d/first"
.venv/bin/python tools/verify_recording.py "$d/first"/record_* --config "$d/capture.yaml"
```

## 解读核验结果

[离线核验器](ARCHITECTURE_CN.md)依赖 `core/` 和 `config/`。只读核验，JSON 报告中 `status` 和 `failure_reason` 属于原录制，`passed` 和 `error` 属于本次核验。已完成的数据损坏也会失败。`verified_frame_groups` 和 `last_verified_frame` 仅计通过的已提交组，失败组已解码的单路观测可能多一条。

[逐帧核对](RECORDING_READER_CN.md)车体及具名行人与世界标签（<1 mm）、车载传感器与外参（<5 mm）。旋转矩阵逐元素误差 <0.0001。无外参仍查时间及位姿有限性。静态车也有标签，首帧车数只作下限检查。[传感器解码](SENSOR_ACCEPTANCE_CN.md)

## 故障与重试

仅测试入口从第 4 组起丢弃 `ego_vehicle/rgb_front` 回调并缩短该路等待。前两条预期返回 1。保留故障目录，另起录制重试。

```sh
.venv/bin/python tests/inject_sensor_timeout.py --config "$d/capture.yaml" --port 3500 --launch-server --output-root "$d/a6"
.venv/bin/python tools/verify_recording.py "$d/a6"/record_* --config "$d/capture.yaml"
.venv/bin/python data_recorder.py --config "$d/capture.yaml" --port 3510 --launch-server --output-root "$d/retry"
.venv/bin/python tools/verify_recording.py "$d/retry"/record_* --config "$d/capture.yaml"
.venv/bin/python data_recorder.py --config "$d/alternate.yaml" --port 3530 --launch-server --output-root "$d/seed17"
.venv/bin/python tests/validate_traffic_seed.py "$d/first"/record_* "$d/retry"/record_* "$d/seed17"/record_*
```

批次只验 `batch_acceptance.json` 发布段，默认串行，每进程一次一段。重复、缺段、配置摘要或帧范围不符、各路或批次总数错误均失败。[射线重现验收](TOWN10HD_CORRECTED_BATCH_CN.md)另跑。

```sh
.venv/bin/python tools/verify_recording.py --batch BATCH_DIR --workers 3
```

## 交接验收 · 2026-12-16

[T3/T4](UPSTREAM_CAPTURE_PLAN_CN.md#首个里程碑与交接) 使用 Linux、RTX 4090、CARLA 客户端和服务端 1.0，基于 `72b8cad` 有本地改动。官方 MCP `carla-agentic-tools 0.6.0` 服务预检通过。[环境](#evidence-1) · [命令、版本、退出码及报告](#evidence-2)

| 用例 | 要求与实测 |
| --- | --- |
| A1 [生成](#evidence-3) | 离线，无服务和录制目录。Town12、HardRainNight、20 Hz × 10 秒。当时输入、样例、输出 SHA-256 同为 `4fdc4d64bb3a22a7bcfaa7a429ea13ece7eb58a9ed2486aa95707d27f5f94c6a`。 |
| A2 [录制](#evidence-4) | CLI 原样归档，回放日志在相对输出根下。1 辆自车、5 辆背景车，前视 RGB 与车顶 LiDAR 同步解码 132–331 帧，各 200 条。 |
| A3 [复跑](#evidence-5) | 独立代理另起 CLI，129–328 帧，摘要、场景、传感器和数量等 25 项一致。真人交接待验。 |
| A4 [修改](#evidence-6) | 5 秒版仅 `recording.frame_total` 从 200 变 100，两路解码 126–225 帧，原归档不变。另一代理生成的两个文件逐字节一致。 |
| A5 拒绝 | [离线](#evidence-7)拼错字段和重名定位到路径，重复键定位到行，无录制。[TownMissing99](#evidence-8) 返回 1，无车辆和观测。 |
| A6 [超时](#evidence-9) | 1 秒后 99–101 帧可读，102 帧虽有 LiDAR 仍排除。[重试](#evidence-10)通过 127–326 帧，旧目录不变。 |

**种子。** A2、A3、A4 和 A6 故障段早于修复。当时仅 Traffic Manager 默认用 42，[五个出生点全不同](#evidence-11)。现背景车抽样共享默认或显式种子，`pedestrians.seed` 独立。[两次各 200 组](#evidence-12)首帧位置误差 0（限 1 cm），改用 17 后分布变化（113–312 帧）。不保证像素、后续轨迹、绝对帧号或无种子旧档一致。

- [五项反例](#evidence-13)检出 YAML 错配及 133 帧 RGB、PLY 缺失或损坏。[Town01_Opt 无主体三帧](#evidence-14) · [243 项单测](#evidence-16)
- [旧档](#evidence-15)限有哈希和版本的 1–59 组短录制，通过 51/52 段（15 类、334 组、1,280 条）。`record_2026_1130_2300` 第 4416053 帧鱼眼朝向不符，保留原件。
- [Town10HD](#evidence-17) 三进程耗时 4 分 19 秒。种子 17、73、131 各 2,400 组，共 7,200 组、93,600 条观测。鱼眼和实例图各 43,200 张，HSS 7,200 份，四名行人 28,800 条轨迹与世界快照一致。排除预验收和中断段。

## 本地证据

以下路径相对采集机仓库中的 `raw_data/audits/handoff_20261216/`，未纳入 Git。

- <a name="evidence-1"></a>环境 — `official_mcp.json`
- <a name="evidence-2"></a>运行记录 — `handoff.json`
- <a name="evidence-3"></a>A1 — `a1.log`
- <a name="evidence-4"></a>A2 — `a2/record_2026_1216_1225/`
- <a name="evidence-5"></a>A3 — `a3.compare.json`
- <a name="evidence-6"></a>A4 — `short.yaml`
- <a name="evidence-7"></a>A5 离线 — `a5_offline.json`
- <a name="evidence-8"></a>A5 在线 — `a5.json`
- <a name="evidence-9"></a>A6 — `a6.json`
- <a name="evidence-10"></a>重试 — `retry.json`
- <a name="evidence-11"></a>修复前 — `before_seed.json`
- <a name="evidence-12"></a>种子 — `seeds.json`
- <a name="evidence-13"></a>反例 — `a2_negative.json`
- <a name="evidence-14"></a>世界 — `world.json`
- <a name="evidence-15"></a>旧档 — `history.json`
- <a name="evidence-16"></a>单测 — `unit_final.log`
- <a name="evidence-17"></a>批次 — `town10hd_final.json`
