# Town10HD 修正渲染批次

[English version](TOWN10HD_CORRECTED_BATCH.md)

## 录制与续录

[安装](USER_GUIDE_CN.md#安装)后，准备光追显卡，预留端口 3140–3143，在仓库根目录运行。录制三条带可见性探针的路线，每条两分钟。

```sh
uv run tools/town10hd_batch.py raw_data/batches/town10hd_probes --port 3140 --reappearance
```

重复运行会复用配置一致的完整段，重新采集请换新目录。在批次目录中检查 `batch_acceptance.json` 并打开 `highlights.mp4`。

`--reappearance` 在Town10HD_Opt每条严格路线独立启动CARLA 1.0，固定Epic、每像素64次、阻塞回读及独立目录三项遮挡修正。保存清单、哈希、`capture.yaml`、`Engine.ini`、`visibility_rays.jsonl`、`reappearance_frames.csv`、`reappearance.json` 和 `occlusion_acceptance.json`。

## 验收

- 每段20 Hz连续2400步（120 s，首尾差119.95 s）。六对鱼眼与实例、HSS全解码，逐主帧有序唯一对齐（1 µs）。核位姿、RGB重投影、世界轨迹及车况。自车≥50 m，距检查点≤10 m，一辆背景车≥5 m。四名受控行人身份连续并过街。
- 六机位65 m内测 delivery_van、traffic_sedan、traffic_suv、parked_target 和四名行人。逐段绑码。各机位弃歧义票，每步合计≤1票，至少三个不同帧唯一匹配且本机位遮前同码命中。
- 连续≥3帧有效射线均先命中其他车且全图无原码。首个≥2条射线确认可见的帧，框内≥1命中像素须同码，不得延迟。完整事件全计，每段车、人各≥1起。入镜、部分遮挡、不确定另记。

## 来源与对照

- [种子17副本](#evidence-1)在8281帧检出Tesla与厢车1931↔1708。框内原码仍有37,371像素，命中处为零。8251帧检出行人2276↔2262。HSS偏50 ms即使2400条仍失败。原件SHA-256不变。
- [旧配置](#evidence-2)出生点、路径、速度、13路传感器、步长及录制设置一致。[西向中断](#evidence-3)已写787组，重启也失败，均排除后重录。

## 2026-12-06 实录

[全批通过](#evidence-4)。每段四人到达，事件按镜头计。

| 种子/路线 | 帧 | 行程/最近距离（m） | 车/人事件 | 漏画或错码 |
| --- | --- | --- | --- | ---: |
| [17西](#evidence-5) | 8058–10457 | 216.26/0.36 | 1/2 | 0 |
| [73东](#evidence-6) | 9166–11565 | 235.22/0.18 | 1/2 | 0 |
| [131南](#evidence-7) | 8888–11287 | 196.32/0.18 | 1/2 | 0 |

### 首帧

345,600条记录，八目标均绑码。两匿名车仅核世界轨迹。共用路段九起均为return_02和停放Tesla，另19起部分遮挡。九起射线均中原码。前视行人框内零点，点云完整。

| 种子 | 目标/机位 | 码 | 全遮帧 | 轮廓首帧 | 几何首帧 | 像素 | HSS |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 人/前 | 2276 | 52 | 8249 | 8251 | 243 | 0 |
| 17 | 人/左前 | 2276 | 92 | 8275 | 8275 | 176 | 93 |
| 17 | 车/左前 | 1931 | 62 | 8276 | 8281 | 4533 | 398 |
| 73 | 人/前 | 2246 | 52 | 9357 | 9359 | 243 | 0 |
| 73 | 人/左前 | 2246 | 92 | 9383 | 9383 | 176 | 78 |
| 73 | 车/左前 | 1931 | 62 | 9384 | 9389 | 4533 | 412 |
| 131 | 人/前 | 2258 | 52 | 9079 | 9081 | 243 | 0 |
| 131 | 人/左前 | 2258 | 92 | 9105 | 9105 | 176 | 90 |
| 131 | 车/左前 | 1931 | 62 | 9106 | 9111 | 4533 | 446 |

[西](#evidence-8)、[东](#evidence-9)、[南](#evidence-10)逐帧表显示Tesla轮廓早五帧，前视行人早两帧，左前同步。

### 传感器与轨迹

RGB 43,200、实例43,200、HSS 7200帧有序解码，偏差0 s。边界重投影中位数0.955 px，3 px内均值93.21%–97.04%。

每段154个世界ID覆盖2400帧，五辆具名车与世界位置差0 m。最大步移[西](#evidence-11)0.2921、[东](#evidence-12)0.2925、[南](#evidence-13)0.2964 m。

### 视频

[合辑](#evidence-14)各段含行人、车辆和检查点IPM。圆为射线中心，薄荷绿标原码，HSS计几何首帧。[剪辑](#evidence-15)映射源帧。[复核](#evidence-16)九段区间、关键帧、哈希和身份。解码1009帧H.264，1440×810，20 fps，50.45 s。

## 本地证据

本地目录 `raw_data/batches/town10hd_corrected_20261206/`，不入库。

- <a name="evidence-1"></a>故障 — `west_avenue/record_2026_1206_1223/negative_controls.json`
- <a name="evidence-2"></a>路线 — `route_comparison.json`
- <a name="evidence-3"></a>中断 — `preflight/interrupted_west/interruption.json`
- <a name="evidence-4"></a>批次 — `batch_acceptance.json`
- <a name="evidence-5"></a>西 — `west_avenue/record_2026_1206_1223/batch_validation.json`
- <a name="evidence-6"></a>东 — `east_avenue/record_2026_1206_1308/batch_validation.json`
- <a name="evidence-7"></a>南 — `south_corridor/record_2026_1206_1403/batch_validation.json`
- <a name="evidence-8"></a>西帧 — `west_avenue/record_2026_1206_1223/reappearance_frames.csv`
- <a name="evidence-9"></a>东帧 — `east_avenue/record_2026_1206_1308/reappearance_frames.csv`
- <a name="evidence-10"></a>南帧 — `south_corridor/record_2026_1206_1403/reappearance_frames.csv`
- <a name="evidence-11"></a>西轨迹 — `west_avenue/record_2026_1206_1223/world_id_continuity.json`
- <a name="evidence-12"></a>东轨迹 — `east_avenue/record_2026_1206_1308/world_id_continuity.json`
- <a name="evidence-13"></a>南轨迹 — `south_corridor/record_2026_1206_1403/world_id_continuity.json`
- <a name="evidence-14"></a>视频 — `highlights.mp4`
- <a name="evidence-15"></a>剪辑 — `edit.json`
- <a name="evidence-16"></a>复核 — `video_validation.json`
