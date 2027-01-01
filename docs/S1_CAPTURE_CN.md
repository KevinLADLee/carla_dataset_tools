# S1 单实例长时采集验收

[English version](S1_CAPTURE.md)

2026-12-15。先在 CARLA 1.0 Linux 发行包和配套 wheel 上验证固定步长单实例。配置使用 Town01_Opt、种子 17、Traffic Manager 控制的一辆自车、前视 RGB 和旋转 LiDAR，Epic 离屏渲染。容量结论仅适用于实测配置。

## 预定标准

1. 世界以 0.05 s 步长同步运行，每步保存。长测连续推进 72,000 步，覆盖一小时仿真时间。首末时间差为 3,599.95 s，允许每步浮点误差 10 µs。必须有 72,000 个连续帧组、144,000 条传感器观测。每帧检查传感器原始数据、位姿、车体状态、世界 ID 和主时钟，跨表偏差不超过 1 µs。缺帧、重复、乱序、错时均为零。
2. 配置每 200 个完整帧组发布一次索引，正式队列上限为每路 8 个回调。检查跨段帧号和时间连续，内存索引峰值不超过一段。记录墙钟、磁盘占用、写入耗时 P95、客户端峰值 RSS、显存及分段趋势。通过真实采集的一段 600 帧转弯或停车窗口核对时钟、动作、轨迹和对象，模拟缺失文件应报出具体帧号和传感器。
3. 分别验证正常收尾、SIGTERM、强制终止、索引写盘失败和服务中断。已发布索引须可校验和读取，任何未提交尾部均不可见。禁止将有损或中断录制升级为完整结果，禁止在运行时执行修复。旧实录仍能按原有格式读取。
4. 实测与合成测试分开报告。中断恢复指找回已发布的前缀，重新采集使用新目录，不尝试复原 CARLA 世界的内部状态。

## 复跑

在仓库根目录运行，选择一组空闲的连续四端口。示例由录制器独占启动服务并在结束后关闭。指标脚本记录 Python 客户端内存，显存为整卡采样，磁盘用量包括输出根下的所有文件。每次使用新目录。

```sh
audit=$(mktemp -d "$PWD/raw_data/s1-XXXXXXXX")
.venv/bin/python tools/capture_metrics.py --output "$audit/metrics.json" --data-dir "$audit/takes" \
  -- .venv/bin/python -u data_recorder.py --port 3470 --launch-server \
  --config config/examples/long_capture.yaml --output-root "$audit/takes" >"$audit/recording.log" 2>&1
.venv/bin/python tests/validate_long_capture.py "$audit"/takes/record_*
```

验收器按帧读入 RGB、PLY、车体状态和世界快照，检查绝对帧号、时间戳、点数、坐标、有无额外行和外参。车辆位置与对应世界 ID 的误差须小于 1 mm。按车体位姿和标定恢复传感器位姿，位置误差须小于 1 mm，旋转矩阵元素误差须小于 0.0001。默认转弯窗口为第 601–1,200 个帧组，可用 `--turn-offset` 指定其他窗口的零基起点。要求航向角跨度超过 30°，且最大绝对转向输入超过 0.1。

### 已提交范围和故障恢复

`recording.index_segment_frames` 是每段的完整帧组数，默认为 200。每段只向现有三个层级的 CSV 追加行，不需要合并零散文件。录制器同步写入索引后，原子替换 `dataset_info.json`，将每份索引的已发布字节数、累计 SHA-256、段号和最后一帧同时对外公布。读取时校验这个已发布前缀，忽略尚未提交的尾部。摘要仅覆盖索引，原始观测的校验和解码由验收器完成。

- 正常结束或收到 SIGTERM 时，录制器会将已写完的尾段一并提交。SIGTERM 后的录制仍标记为 `partial`。
- 强制终止或盘满时，磁盘可能保留额外文件或残行。先运行下方第一条命令只读校验。若录制器已停止且清单仍为 `running`，可执行第二条命令将其标记为 `partial`。零帧时标记为 `failed`。该命令会拒绝仍被录制器锁定的目录、已完成的录制和校验不通过的索引。
- 使用 [RecordingReader](RECORDING_READER_CN.md) 并指定 `allow_partial=True` 可只读打开已提交前缀。未提交尾部保持原状，不参与标注和回放。恢复操作不会重放丢失的世界状态或继续向旧目录写数据。此机制针对进程和服务故障，未验证主机突然断电。

```sh
.venv/bin/python tools/recover_recording.py "$audit"/takes/record_*
# 仅在录制进程已经退出且清单仍为 running 时执行
.venv/bin/python tools/recover_recording.py "$audit"/takes/record_* --mark-interrupted
```

单独运行故障测试时，确保本机 8000 端口及指定的 CARLA 服务端口空闲。测试为每一项新建独立服务和录制进程，只向自己启动的子进程发信号。

```sh
.venv/bin/python -m unittest tests.test_index_checkpoint tests.test_recording_reader tests.test_capture_barrier
.venv/bin/python tests/smoke_capture_recovery.py "$audit/faults" --port 3470
```

## 2026-12-15 实测

设备为 RTX 4090。使用[实测配置](../config/examples/long_capture.yaml)，前视 RGB 为 320 × 240，16 线 LiDAR 的标称发射率为每秒 100,000 点，转频为 20 Hz。录制样例和日志保存在本机 `raw_data/audits/s1_20261215/`，仓库只保存代码、配置和说明。

### 预验收及反例

先用相同负载运行 601 步。绝对帧 8480–9080 共写入 1,202 条观测，提交段长为 200、200、200、1。用独立副本移走第 8680 帧 RGB 或 LiDAR 时，读取器均指出对应文件和传感器。前后帧 8679、8681 可正常读取。将该帧 LiDAR 位姿时间偏移 50 ms、交换图像索引、截断主索引也分别被检出。[故障注入结果](#evidence-1)

### 持续采集与资源

绝对帧 8695–80694 共提交 360 段。首末时间戳相差 3,599.950054 秒。每段最多在内存缓存 200 个帧组，两路传感器各自的队列峰值均为 1。[录制清单](#evidence-2) · [原始指标](#evidence-3) · [资源趋势](#evidence-4)

逐帧解码 72,000 张 RGB 图像和 72,000 份 PLY，共 155,824,235 个 LiDAR 点。未发现丢帧、重复、乱序或跨传感器错时。世界步长最大误差为 7.46 × 10⁻¹⁰ s 以内。自车 ID 193 的世界坐标与车体状态逐帧一致，行驶约 16.22 km。传感器挂载位置最大误差为 0.043 mm。按时间窗读取 9295–9894 帧，600 个帧组完整，航向角跨度 92.09°，最大绝对转向输入 0.80。[逐帧校验汇总](#evidence-5)

| 指标 | 结果 |
| --- | --- |
| 实际耗时，含启动与关闭服务 | 1,575.44 s，约 26 分 15 秒 |
| 平均完整帧组数 | 45.70 组/墙钟秒 |
| 磁盘分配量，含原始文件、索引及服务日志 | 11.49 GiB/仿真小时 |
| 保存阶段耗时 P95 | 25.765 ms，包含等待回调和按段提交 |
| 客户端峰值 RSS | 297.81 MiB |
| 显存峰值 | 10,982 MiB，整卡每 5 s 采样，含其他进程 |

每 12,000 帧观察一次，六个窗口实际吞吐依次为 64.82、65.99、43.24、39.59、39.19、39.46 组/秒。容量规划时应参考后半程持续速度。六路鱼眼与 HSS 的渲染成本及文件体积不同，需要独立压测。

**内存边界。** 单独模拟相同数量的索引行，200 帧分段的峰值 RSS 相对进程基线增加 520 KiB，整段缓存时增加 108,068 KiB。实机客户端整体在第 10,000 帧后依然以约 0.19 KiB/帧的斜率增长。分段索引隔离测试未复现同等增长，尚不能断言客户端内存已稳定。需继续区分原生客户端、传感器回调和写入器的开销。[独立进程对照测量](#evidence-6)

### 故障边界

首次断服试验暴露了清理顺序问题。模拟器停止后，客户端先等完 120 s 的渲染超时，随后还会为每个 Actor 的销毁重复等待。测试在 300 s 后结束该进程，恢复工具找回首段 20 帧。[首次断服后恢复结果](#evidence-7)

修复后先发布本地已完成的帧和失败原因，再检查远程服务。模拟器不可达时跳过远程销毁，仍关闭本地写入线程、轨迹文件和独占服务。复测在 122.13 s 后退出，保留 26 个已完成帧组及全部 52 条观测，状态为 `partial`。[断服复测](#evidence-8)

故障测试每 20 帧提交一次。SIGTERM 后保留 26 个帧组，包含未凑满整段的 6 帧。SIGKILL 后清单停留在 `running`，恢复时保留 20 帧，磁盘上的 5 张未提交图片没有进入可读范围。两次测试均逐帧解码可恢复部分，且无法通过读取器访问下一帧。[SIGTERM 结果](#evidence-9) · [SIGKILL 结果](#evidence-10)

上述一小时长测完成后才调整了断服清理顺序。调整后的正常退出另行复录 601 帧，四段索引和 1,202 条观测全部通过验收。[复录清单](#evidence-11)

索引写入故障通过测试注入 ENOSPC，模拟车载索引已追加、世界索引尚未写完时盘满。核对清单仍指向上一段，并验证清理流程不会重复追加。清单替换失败后，即使磁盘上多出完整行和损坏的 UTF-8 尾部，预览、标注和流式读取均以清单为界。[索引回归](../tests/test_index_checkpoint.py)

### 最终回归

221 项单元测试通过。实机复跑六帧道路参考、13 个内置配置、15 种写入器、混合采样和双轮三帧录制。离线读取器分别遍历新旧两批 CARLA 1.0 实录，每批 4 段、15 种传感器、97 条观测，数量与逐项解码结果一致。[实机回归日志](#evidence-12) · [单元测试日志](#evidence-13)

## 本地验证资料

以下路径相对于采集机上的仓库根目录。实录数据和生成的报告未纳入 Git。

- <a name="evidence-1"></a>故障注入结果 — `raw_data/audits/s1_20261215/negative_controls.json`
- <a name="evidence-2"></a>录制清单 — `raw_data/audits/s1_20261215/hour/record_2026_1215_0256/dataset_info.json`
- <a name="evidence-3"></a>原始指标 — `raw_data/audits/s1_20261215/hour.json`
- <a name="evidence-4"></a>资源趋势 — `raw_data/audits/s1_20261215/hour_resources.json`
- <a name="evidence-5"></a>逐帧校验汇总 — `raw_data/audits/s1_20261215/hour_validation.json`
- <a name="evidence-6"></a>独立进程对照测量 — `raw_data/audits/s1_20261215/index_memory/results.json`
- <a name="evidence-7"></a>首次断服后恢复结果 — `raw_data/audits/s1_20261215/faults/disconnect/recovered.json`
- <a name="evidence-8"></a>断服复测 — `raw_data/audits/s1_20261215/faults_final/disconnect/result.json`
- <a name="evidence-9"></a>SIGTERM 结果 — `raw_data/audits/s1_20261215/faults_final/sigterm/result.json`
- <a name="evidence-10"></a>SIGKILL 结果 — `raw_data/audits/s1_20261215/faults_final/sigkill/result.json`
- <a name="evidence-11"></a>复录清单 — `raw_data/audits/s1_20261215/check_final/record_2026_1215_0327/dataset_info.json`
- <a name="evidence-12"></a>实机回归日志 — `raw_data/audits/s1_20261215/regression/`
- <a name="evidence-13"></a>单元测试日志 — `raw_data/audits/s1_20261215/unit_final.log`
