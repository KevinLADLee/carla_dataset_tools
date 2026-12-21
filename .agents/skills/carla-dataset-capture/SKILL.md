---
name: carla-dataset-capture
description: Generate, edit, run or repeat a CARLA 1.0 Dataset Tools capture YAML and verify raw recordings. 用于生成或修改采集配置、按配置录制、复跑和核验已有原始数据。
---

# CARLA Dataset Tools 采集

从包含 `data_recorder.py` 的仓库根目录运行。使用项目的 `.venv/bin/python`。环境安装见 [AGENTS.md](../../../AGENTS.md)。只支持 CARLA 1.0。

## 判断操作

- “只生成”“给我配置”“只改时长”只写新 YAML，离线校验后交付摘要和可复制的执行命令。此时不启动服务、不切换地图、不创建录制。
- “用这个配置录制”或“复跑”直接使用给定文件。没有文件时先生成。复跑已有录制优先用归档的 `capture.resolved.yaml`（冻结外部路线），否则用 `capture.yaml`。如果原录制用 profile 环境变量覆盖地图，检查清单里的 `config_overrides`，用新文件显式保留实际地图并说明哈希变化。
- “其他不变，改为 5 秒再录一段”用 `--from-config` 和 `--duration 5` 另存，核对解析后的差异，执行新文件。重试保留原文件和失败目录。
- “检查这段数据”跳到最后的离线核验。只使用本次指定或生成的目录，不按修改时间猜测录制。

## 生成和修改

使用新路径，替换命令中的文件名。生成器拒绝覆盖已有文件。

```sh
.venv/bin/python tools/config_capture.py capture.yaml
.venv/bin/python tools/config_validate.py capture.yaml
.venv/bin/python tools/config_capture.py short.yaml --from-config capture.yaml --duration 5
.venv/bin/python tools/config_validate.py short.yaml
```

[默认模板](../../../config/examples/capture.yaml) 为 Town12、HardRainNight、1 辆 Tesla Model 3、5 辆背景车、20 Hz 录制 10 秒。前视 RGB 为 800 × 600、90°、位置 (2, 0, 1.5) m，车顶旋转 LiDAR 为 32 线、50 m、320000 点/秒、20 Hz、位置 (0, 0, 2.5) m。按用户要求替换字段，明确哪些值沿用模板。

- `--map`、`--weather` 对应 `recording.map` 和 `recording.weather`。地图须按可用服务的实际名称填写。用 `--background` 指定总数，包含 `other_vehicles.spawn_points` 中的固定车辆，其余写入 `other_vehicles.count`。
- `--seed` 写入 `recording.seed`，默认 42。`other_vehicles.seed` 独立覆盖背景车抽样和 Traffic Manager 的种子，`pedestrians.seed` 独立覆盖行人抽样和控制器的种子。更换录制种子时核对是否有局部覆盖。对没有固定背景车种子的早期录制，不承诺还原原有交通分布。
- 基础交通流可参考 [town10hd_population.yaml](../../../config/examples/town10hd_population.yaml)。两类的 `count` 都是额外随机数量，可与固定的 `spawn_points` 和 `crossings` 相加。`radius_m` 仅约束相对首个主体出生点的随机生成半径，省略时允许全图。核对 `background_traffic`、`pedestrians` 和逐帧轨迹。没有地图人行道时的导航随机采样不保证复现。
- 秒数除以 `world_settings.fixed_delta_seconds` 得到整数 `recording.frame_total`。步长为 0.05 秒时，10 秒为 200 步。`recording.frame_step` 控制保存间隔，组数为 `ceil(frame_total / frame_step)`。仿真时间独立于渲染耗时。
- 其他机位从 `config/profiles/` 选配。举例，六路鱼眼与 HSS 可从 `pedestrian_occlusion.yaml` 另存。修改新文件的 `actors[].sensors[]`，保留适配的镜头参数。调整频率时检查物理子步、传感器 `sensor_tick` 和 LiDAR 转速。用 `config_validate.py` 重新校验最终文件。只询问无法同时满足的条件。不要悄悄舍入时长或更换传感器模型。

## 执行

1. 先离线校验同一份文件。使用官方 CARLA MCP 的 `list_skills(group="ue58")`、`read_skill(name="run-carla-ue58-server")` 和 `check_prerequisites(name="run-carla-ue58-server")`。没有注册时按发行包 `$CARLA_ROOT/Skills/ue58/run-carla-ue58-server/SKILL.md`，设置 `CARLA_PACKAGE_ROOT="$CARLA_ROOT"`，运行该目录的 `bash scripts/check_env.sh` 和 `bash scripts/run_server.sh detect`。只检查运行发行包所需条件，保持 GPU 渲染开启。
2. 可复用用户指定的独占服务时，使用 `--host HOST --port PORT`，省略 `--launch-server`。录制器会重新加载世界并占用外部服务的 TM 端口 8000。不要对来源不明的服务执行此操作。没有专用服务时选择连续四个空闲端口，使用下列本地命令，录制器负责启动、检查版本和关闭服务。全程只由录制器驱动 tick，不并行使用示例脚本生成车辆、传感器或推进世界。

```sh
mkdir -p raw_data
out=$(mktemp -d "$PWD/raw_data/capture-XXXXXXXX")
.venv/bin/python data_recorder.py --config capture.yaml --output-root "$out" --port 3470 --launch-server
```

## 多份 YAML 批量采集

多份自包含请求按提交顺序运行。要复用一个专用服务，使用 `--host HOST --port PORT`。下面的示例为每次尝试单独启动和关闭本地服务。已有批次先检查 `--status`，恢复时使用原目录。首次提交后不要修改冻结的配置。

```sh
.venv/bin/python tools/capture_batch.py raw_data/queue01 first.yaml second.yaml --port 3650 --launch-server
.venv/bin/python tools/capture_batch.py raw_data/queue01 --status
.venv/bin/python tools/capture_batch.py raw_data/queue01 --wait-lock 180
.venv/bin/python tools/verify_recording.py raw_data/queue01 --batch
```

核对计划、尝试次数、完整帧组数和解码数量。批次只交付 `batch_acceptance.json` 中声明的正式录制，保留失败尝试用于诊断。默认每项最多尝试两次。服务参数和重试边界见 [S2 批量采集](../../../docs/S2_BATCH.md)。

用户需要并行时，给同一主机上的每个实例独立的用户目录和四个不重叠的连续端口。两台专用服务已就绪时使用 `--ports 3670 3680 --start-interval 4`，省略 `--launch-server`。调度器为每个实例使用 RPC 加 3 的 TM 端口。核对每段实例标识、世界 ID 和来源摘要，按完整任务路径区分同名段。恢复时只给原批次目录并等待在途录制释放锁。[多实例采集与容量](../../../docs/S2_PARALLEL.md)

## 核验和交付

保留录制退出码。定位日志 `Recording manifest` 对应的目录。上面的独立输出根应只含一次录制。仅对可信的本地录制运行离线校验。

```sh
.venv/bin/python tools/verify_recording.py "$out"/record_* --config capture.yaml
```

检查已发布的 Town10HD 批次时使用 `.venv/bin/python tools/verify_recording.py --batch BATCH_DIR`，它按 `batch_acceptance.json` 选择正式段并逐段核对。不要对多个不同配置共用一份 `--config`。

只在录制与核验均返回 0、JSON 中 `status=complete` 且 `passed=true` 时报告完成。返回文件路径、命令、配置 SHA-256、地图天气、车数、每路实际观测数、核验帧组数及数据目录。对于失败或部分完成，报告 `failure_reason`、`error`、`last_complete_frame`、`last_verified_frame` 和可读目录。无清单时给出校验或启动错误。中断后可按 [恢复说明](../../../docs/S1_CAPTURE.md) 检查已发布部分。重试使用新输出根。
