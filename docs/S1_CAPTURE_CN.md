# S1 · 单服一小时采集

[English version](S1_CAPTURE.md)

## 复跑

Linux，CARLA 1.0 配套 wheel。[Town01_Opt 配置](../config/examples/long_capture.yaml)用 Epic 离屏、种子 17。Traffic Manager 控制自车，前视 RGB 320 × 240，旋转 LiDAR 16 线、100,000 点/秒、20 Hz。在仓库根目录复跑，预留端口 3470–3473。

```sh
mkdir -p raw_data
audit=$(mktemp -d "$PWD/raw_data/s1-XXXXXXXX")
.venv/bin/python tools/capture_metrics.py --output "$audit/metrics.json" --data-dir "$audit/takes" \
  -- .venv/bin/python -u data_recorder.py --port 3470 --launch-server \
  --config config/examples/long_capture.yaml --output-root "$audit/takes" >"$audit/recording.log" 2>&1
.venv/bin/python tests/validate_long_capture.py "$audit"/takes/record_*
```

## 验收与实测 · 2026-12-15

| 检查 | 要求 | RTX 4090 实测 |
| --- | --- | --- |
| [时钟](#evidence-2) | 每 0.05 秒同步保存（±10 µs），跨度 3,599.95 秒，跨表偏差 ≤1 µs。 | 8695–80694 帧跨度 3,599.950054 秒，最大步长误差 ≤7.46 × 10⁻¹⁰ 秒。 |
| [解码](#evidence-5) | 72,000 组连续有序不重复，查 RGB、PLY、点数、坐标、车辆状态、世界 ID 和多余行。 | 144,000 条观测、155,824,235 点，无错帧错时。 |
| 位姿 | 车体对世界、传感器对标定位置误差 <1 mm，旋转矩阵逐元素误差 <0.0001。 | 自车 193 行驶约 16.22 km，全程吻合。安装误差最大 0.043 mm。 |
| 转弯 | 默认第 601–1,200 组，`--turn-offset` 从零计。航向跨度 >30°，转向绝对峰值 >0.1。 | 9295–9894 帧共 600 组，92.09°、0.80。 |
| 缓冲 | 最多一段索引，每路最多 8 个回调。 | 连续 360 段，峰值 200 组，每路 1 个回调。 |

### 容量边界

[每仿真小时](#evidence-3)含启停耗时 1,575.44 秒（45.70 组/秒），含日志索引占 11.49 GiB。保存含等待和提交，P95 为 25.765 ms。客户端 RSS 峰值 297.81 MiB，整卡峰值 10,982 MiB（每 5 秒采样，含其他进程）。

- 每 12,000 组[吞吐](#evidence-4)依次为 64.82、65.99、43.24、39.59、39.19、39.46 组/秒。按后半程规划，六鱼眼与 HSS 另测。
- [合成索引](#evidence-6)分段与全量缓存的 RSS 峰值增量分别为 520 和 108,068 KiB。实录 10,000 帧后仍增长约 0.19 KiB/帧，须分查原生客户端、回调和写入器。

## 恢复已提交数据

每段（`recording.index_segment_frames`，默认 200 组）同步追加三级 CSV，原子替换 `dataset_info.json`，发布段号、末帧和各索引已提交字节数及累计 SHA-256。观测另行解码。

1. 先只读检查。仅停录后仍为 `running` 可标记为 `partial`（零帧为 `failed`）。锁定、已完成或索引损坏时拒绝操作。

```sh
.venv/bin/python tools/recover_recording.py "$audit"/takes/record_*
# Run only after the recorder exits and only if the manifest still says running.
.venv/bin/python tools/recover_recording.py "$audit"/takes/record_* --mark-interrupted
```

2. [读取器](RECORDING_READER_CN.md)加 `allow_partial=True` 仅读已提交前缀。标注和回放也忽略尾部。重录换目录，世界状态不可恢复。断电未测。

## 故障测试

腾出 8000 和服务端口。各用例仅向自建子进程发信号。

```sh
.venv/bin/python -m unittest tests.test_index_checkpoint tests.test_recording_reader tests.test_capture_barrier
.venv/bin/python tests/smoke_capture_recovery.py "$audit/faults" --port 3470
```

- [预验收](#evidence-1) 8480–9080 帧共 601 组（200 + 200 + 200 + 1）。8680 帧缺 RGB 或 LiDAR 可定位到帧和传感器，邻帧可读。位姿偏移 50 ms、图像索引互换、主索引截断均检出。
- [断服](#evidence-7)原先等 120 秒再逐个销毁，300 秒强停后恢复 20 组。长测后先发布结果和失败原因，断服只清理本地。[复测](#evidence-8) 122.13 秒退出，保留 26 组、52 条。[正常退出](#evidence-11)四段 601 组、1,202 条通过。
- 每 20 组提交，[SIGTERM](#evidence-9) 补交 6 组共 26 组，仍属中断。[SIGKILL](#evidence-10) 可恢复 20 组，另有 5 张未发布图。均可解码至提交边界。
- [模拟盘满和清单替换失败](../tests/test_index_checkpoint.py)，多余行或残缺 UTF-8 不影响上次提交，清理不重复追加。
- [实机回归](#evidence-12)通过道路六帧、13 个配置、15 种写入器、混合采样和两轮三帧。新旧档各四段、15 类、97 条与解码一致。[221 项单测通过](#evidence-13)。

## 本地证据

以下路径相对采集机仓库中的 `raw_data/audits/s1_20261215/`，未纳入 Git。

- <a name="evidence-1"></a>反例 — `negative_controls.json`
- <a name="evidence-2"></a>清单 — `hour/record_2026_1215_0256/dataset_info.json`
- <a name="evidence-3"></a>指标 — `hour.json`
- <a name="evidence-4"></a>趋势 — `hour_resources.json`
- <a name="evidence-5"></a>解码 — `hour_validation.json`
- <a name="evidence-6"></a>索引内存 — `index_memory/results.json`
- <a name="evidence-7"></a>断服 — `faults/disconnect/recovered.json`
- <a name="evidence-8"></a>复测 — `faults_final/disconnect/result.json`
- <a name="evidence-9"></a>SIGTERM — `faults_final/sigterm/result.json`
- <a name="evidence-10"></a>SIGKILL — `faults_final/sigkill/result.json`
- <a name="evidence-11"></a>正常退出 — `check_final/record_2026_1215_0327/dataset_info.json`
- <a name="evidence-12"></a>回归 — `regression/`
- <a name="evidence-13"></a>单测 — `unit_final.log`
