# Town10HD 批次基线

[English version](TOWN10HD_BATCH.md)

## 复跑

[安装](USER_GUIDE_CN.md#安装)后，准备光追显卡，预留端口 2000–2003，在仓库根目录运行。共录制三条路线，每条两分钟，各自启动应用渲染修正的独立服务。

```sh
uv run tools/town10hd_batch.py raw_data/batches/town10hd --launch-server
```

重复运行可续录同一批次，重新采集请换新目录。若[已有独立服务](../AGENTS.md#local-environment)，首次运行时省略 `--launch-server`。车人首帧身份用[六机位射线验收](TOWN10HD_CORRECTED_BATCH_CN.md)。

[种子](../config/batches/town10hd.yaml)控制[交管](https://carla-ue5.readthedocs.io/en/latest/python_api/#carlatrafficmanager)、行人导航和车型。BasicAgent 与 GlobalRoutePlanner 目标8 km/h，遵守交通规则，共经横道后驶向各检查点和终点。终点用CARLA坐标，检查点及轨迹用右手系。

原目录加锁续录，按 `batch_plan.json` 核配置和渲染SHA-256。复用已录完且未被判退的段，失败段保留另录。按路线查日志。单客户端步进，离线核验可与下段并行。分步用 `--stage capture`、`--stage audit` 或 `--stage reel`。

## 逐段验收

- 120 s，20 Hz，连续2400步，每步0.05 s等GPU回读及写盘。解码14,400张鱼眼（六路640×480，每像素64次）、14,400张配对实例和2400帧前向HSS。帧号唯一有序，外参、车况及世界轨迹对齐，容差1 µs。
- 自车≥50 m且距检查点≤10 m，一辆具名背景车≥5 m。两名受控行人到对侧，身份稳定，轨迹符合同帧快照，每步≤速度×Δt+0.15 m。
- 同机位同码可见、全遮、重现各≥3帧。查车框和像素，掩膜重投影到鱼眼行人框，前后可见时均须HSS≥3点。
- `batch_acceptance.json` 查计数、检查点帧和事件，`occlusion_acceptance.json` 查详情。各段含完整事件及前后片段、检查点IPM。核对 `highlights.mp4` 与 `edit.json` 中的种子、路线和源帧到输出帧的映射。

## CARLA 1.0 实录

2026-12-05，干净提交 `f8a0930`。[预检](#evidence-1)东/南各1800帧，走169.08/140.53 m，距检查点0.18 m。两人均过街。

| 路线 | 种子 | 帧 | 里程/最近距离（m） | 事件 |
| --- | ---: | --- | --- | ---: |
| 西 | 17 | 109674–112073 | 216.26/0.36 | 4 |
| 东 | 73 | 120297–122696 | 235.22/0.18 | 4 |
| 南 | 131 | 131170–133569 | 196.32/0.18 | 4 |

[93,600条](#evidence-2)全解码，39组最大偏差0 s，无缺失、重复、乱序或额外帧。行人走16.57/18.61 m，终点误差0.45/0.46 m，均未超速。12起均属 `crossing_01`，按镜头分计。

| [合辑](#evidence-3) | 镜头 | 遮挡帧 | [源帧](#evidence-4)与HSS |
| --- | --- | ---: | --- |
| 0.00 s | 西向前视 | 62 | 50帧无点。109765重现，109767有八点。 |
| 9.60 s | 东向左前 | 59 | 53帧无点。120398有82像素、35点。 |
| 19.00 s | 南向前视 | 5 | 131188–131192零像素、14–24点。131193有17点。 |

解码467帧H.264，1440×810，20 fps，23.35 s。服务恢复异步并清场。

<a name="labels-and-missing-frames"></a>

## 标注读取与缺帧测试

上方批次验收通过后，列出已接受的录制，按绝对帧核对索引和位姿（容差 1 µs），并结合世界快照测试缺帧隔离。

```sh
uv run tools/preview_recording.py raw_data/batches/town10hd --list
uv run data_label.py raw_data/batches/town10hd --with-world
uv run tests/validate_label_batch.py raw_data/batches/town10hd
```

损坏时报流和帧，继续检查后非零退出。临时链接前视图与HSS，每段少一张实例PNG。其余2399帧含缺口后1199帧均匹配源文件及仿真时刻。

| 路线 | 缺帧 | 主体/实例码 |
| --- | ---: | --- |
| 西 | 110874 | 188/2161 |
| 东 | 121497 | 259/45322 |
| 南 | 132370 | 330/37580 |

如需检查单帧，从验收通过的西向录制目录 `ego_vehicle/instance_front_left/` 中复制一张原始 PNG 到 `raw_data/mask.png`。默认计入单像素，可调 `--min-pixels`。

```sh
uv run tools/viz_instance_segmentation.py raw_data/mask.png --no-plot
```

OpenCV 用 `G + 256 × B` 解码实例码，用 R 解码类别。历史西向录制的左前视图中，第 109700 帧的实例 2161 有 39 个像素。

两个导出器均用 `--record`，要求输入齐全。KITTI需针孔RGB和强度点云。YOLO标志与信号灯需同模型、内参及位姿的RGB和语义色板。本批针孔实例可重投影到Kannala–Brandt鱼眼RGB，直接导出KITTI会提示模型不符。

## 本地证据

本地目录 `raw_data/batches/town10hd_baseline/`，不入库。

- <a name="evidence-1"></a>预检 — `preflight/results.json`
- <a name="evidence-2"></a>批次 — `batch_acceptance.json`
- <a name="evidence-3"></a>合辑 — `highlights.mp4`
- <a name="evidence-4"></a>剪辑 — `edit.json`
