# 匿名主体与运动验收

[English version](CONTROLLED_MOTION.md)

2026-12-05，CARLA 1.0 同步定步长，存配置、世界帧、时钟、独立参考及测量。离线复算。[相机](SENSOR_CAMERAS_CN.md) · [雷达](SENSOR_LIDAR_NAV_V2X_CN.md)

## 验收

除雷达外均为 Town02_Opt。

| 世界帧 | 要求 | 实测 |
| --- | --- | --- |
| [默认 68801–68803](#evidence-1) | 仅缩时。凭 `dataset_info.json` 和索引查 6 主体 7 路的类型、载荷、位姿和帧，时差 ≤1 µs，同名不覆盖。 | 五车一路侧，背景 63/63。六路 RGB 18 PNG、三份非空 PLY 时差零。拒缺项旧清单。 |
| [光流 514389–514411](#evidence-2) | 固定纹理。静止位移中位数 <0.5 px。逐帧匹配 ≥12 个无遮挡内部 RGB 特征，单轴位移 5–20 px，向右下换算 `(u × W / 2, −v × H / 2)`，矢量误差中位数 <2 px。 | 七静帧为零，四向各四帧，2,803 对（每帧 171–177），最大中位数 0.6051 px。换轴、双反号均拒 16 帧。 |
| [DVS 41–82](#evidence-3) | 固定机位、曝光和阈值，阈值无噪声。记回调、像素、纳秒和极性。同位 RGB 核验灯 465 中灯三次明暗，亮须 ON，暗须 OFF。 | 42 帧均回调，整窗和首帧主极性吻合。[反转极性](#evidence-4)六窗全拒，RGB 通过。 |
| [雷达 275463–275522](#evidence-5) | Town10HD_Opt，固定雷达。无重力车静止、以 4 m/s 接近和远离各 20 帧。射线和框每段确认 ≥1 回波，同帧速度逐束按原生符号投影，误差 ≤0.25 m/s。 | 每段通过 400 回波。最大速度误差 2.40 × 10⁻⁷ m/s，静距误差 0.1241 m。800 个动态反号全拒，[单点反号和位姿错一步](#evidence-6)也检出。 |

## 六次 DVS 变化

[窗口](#evidence-7)步长 0.05 s，灰度 P95 取固定区域变化前和窗末。前六暗帧仍有 40,581 事件。

| 帧 | 刺激 | RGB 灰度 | 窗口 ON/OFF | 首帧 ON/OFF |
| --- | --- | --- | --- | --- |
| 47–52 | 亮 | 114 → 255 | 24,237 / 18,084 | 14,942 / 7,029 |
| 53–58 | 暗 | 255 → 113 | 24,340 / 31,841 | 6,831 / 14,283 |
| 59–64 | 亮 | 113 → 255 | 25,194 / 17,783 | 15,825 / 6,708 |
| 65–70 | 暗 | 255 → 112 | 25,337 / 31,382 | 7,438 / 14,425 |
| 71–76 | 亮 | 112 → 255 | 24,314 / 18,104 | 14,840 / 6,798 |
| 77–82 | 暗 | 255 → 113 | 24,999 / 31,465 | 6,840 / 14,545 |

## 复跑

**终端 1。** 在仓库根目录启动空场景独占服务，预留端口 2000–2003 和交通管理器端口 8000。等到出现 `Ready`。

```sh
uv run docs/examples/server.py
```

**终端 2。** 在同一目录依次运行四项测试。脚本用默认配置录制三帧，检查光流和 DVS，再加载空的 Town10HD_Opt 测试雷达。DVS 和雷达均使用正式写入器。

```sh
bash docs/examples/motion.sh record
```

脚本会复验已保存的数据，并在 `Replay offline` 后打印本次录制专用的命令，路径位于 `raw_data/` 下。回到终端 1 按 Ctrl+C 关闭服务，之后可直接复制该命令离线复验。

## 本地证据

采集机目录 `raw_data/audits/manifest-motion-qh0clu/`，数据和报告均未入库。

- <a name="evidence-1"></a>`manifest/acceptance.json`
- <a name="evidence-2"></a>`flow/record_2026_1205_2244/motion_flow_acceptance.json`
- <a name="evidence-3"></a>`dvs/record02/measurements.csv`
- <a name="evidence-4"></a>`dvs/inverted-control.json`
- <a name="evidence-5"></a>`radar/recording/per_hit.csv`
- <a name="evidence-6"></a>`radar/negative_faults.json`
- <a name="evidence-7"></a>`dvs/record02/acceptance.json`
