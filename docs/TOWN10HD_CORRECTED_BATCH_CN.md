# Town10HD 修正渲染批次

[English version](TOWN10HD_CORRECTED_BATCH.md)

## 录制前的验收标准

1. 固定 CARLA 1.0、Town10HD_Opt、Epic、鱼眼每像素 64 次采样、阻塞回读及独立用户目录的三项遮挡修正。使用原批次的种子与严格路线，17 西向、73 东向、131 南向。沿用前次对照的停放 Tesla、厢式车、背景交通和四名官方控制器行人。每段独立启动服务，保存清单、实际 YAML、渲染参数和配置哈希。
2. 每段 120 秒按 20 Hz 计为 2,400 个连续 tick，首末时间戳相距 119.95 秒。六路鱼眼、六路共机位实例参考和 HSS 各 2,400 帧，全部 PNG 和 PLY 解码。各路与主索引帧号、时间单调一致，缺帧、重复、乱序、额外帧均为 0，时间戳绝对误差不超过 1 微秒。核对车辆状态、世界快照、行人轨迹和配对相机位姿，逐帧检查鱼眼重投影；HSS 框内零回波单独记录。
3. 自车移动至少 50 米，驶入原路线检查点 10 米范围，至少一辆背景车移动 5 米，四名行人均到达对侧，轨迹连续、世界 ID 稳定。
4. 在六个实例机位逐帧记录具名目标的物理射线和实例图。遮挡前锁定原实例码，要求至少连续 3 帧独立几何遮挡且全图旧实例为零。取之后首个至少两条射线确认目标可见的帧，当帧投影框内必须存在原实例，且至少一个几何命中像素属于该实例。分别报告首个轮廓像素、几何首帧、目标像素及同帧 HSS 框内点数。完整事件全部纳入，每段至少有一例车辆和一例行人；从视场外进入、局部遮挡和几何不确定另计。不得以延后一帧的正确结果补配。
5. 演示视频使用三段本次实录，覆盖车辆与行人的典型再现和三条路线，保留原帧号、种子、机位、实例码及剪辑清单。输出 H.264 MP4，按 20 fps 完整解码并核对画幅、帧数和每段源帧范围。

## 复跑与查证

从仓库根目录在新目录运行下列命令。初次运行会建立批次计划并归档各段实际配置，中断后在同一目录重跑即可复用已完整录制且通过配置核对的段。

```sh
.venv/bin/python tools/town10hd_batch.py raw_data/batches/town10hd_corrected_repeat --port 3140 --reappearance
```

`--reappearance` 启用修正渲染并为六个机位记录独立几何依据。种子与自车路线来自原批次 YAML，新增目标与先前的 480 帧对照使用同一组定义。各实录目录的 `capture.yaml`、`Engine.ini`、`visibility_rays.jsonl`、`reappearance_frames.csv`、`reappearance.json` 和 `occlusion_acceptance.json` 分别给出输入、渲染设置、独立几何参考、逐帧身份、再现事件以及完整的多传感器核对。批次的 `edit.json` 将视频中的帧映射到原录制；视频中几何采样中心用圆圈标出，实例细节中薄荷绿色代表原实例码，HSS 框内点数注明对应的几何首帧。

机位覆盖六路实例参考，目标清单为 delivery_van、traffic_sedan、traffic_suv、parked_target 和四名过街行人。独立射线的取样距离为 65 米。射线全部先命中其他车辆且原实例完全消失时，才计为车辆造成的完整遮挡。每个机位先剔除同一实例码同时对应多个目标的票，再汇总同一个世界 tick 的机位证据。有歧义的机位不参与该票，每个 tick 最多贡献一票，至少三个不同世界帧达成唯一对应后锁定。再现事件还须在本机位有遮挡前的同码命中。每次录制独立绑定；相同车辆或行人在另一个种子的图像中可以具有不同实例码。

## 实录中的错误对照

种子 17 的实录副本在第 8,281 帧交换了停放 Tesla 的实例码 1931 与遮挡厢式车的 1708。交换后，Tesla 的投影框内仍有 37,371 个像素带有原实例码，但命中 Tesla 的参考像素中同码像素为零，验收准确报错。行人首帧 8,251 的 2276 与 2262 互换也在该帧被检出。将一帧 HSS 时间戳偏移 50 毫秒时，即使索引仍有完整的 2,400 项，时钟检查也失败。原始文件的 SHA-256 经复核一致。[实录副本错误注入](#evidence-1)

## 批次来源

逐项比对了旧批次三份实录 YAML 与本次配置。每个种子的自车出生点、严格路线的全部途经点与速度、13 路传感器、世界步长和录制设置均相同。每段使用新的 CARLA 服务、独立渲染目录和本段的世界帧号。[三条路线的逐项比对](#evidence-2)

首次西向采集在写出 787 组可见性记录后收到终止信号。该段单独封存，随后的一次服务启动也未产出完整数据。正式西向段从头录满 2,400 帧，批次验收和视频只引用完整录制。[中断记录](#evidence-3)

## 2026-12-06 实录结果

三段均通过录制前的标准。每段 120 秒，2,400 个连续世界帧，行人四条轨迹均完整到达对侧。表内事件按独立机位计数。[批次验收 JSON](#evidence-4)

| 种子与路线 | 世界帧范围 | 自车行程 | 最近检查点距离 | 车辆 / 行人再现 | 首帧漏画或错码 |
| --- | --- | ---: | ---: | ---: | ---: |
| [17 · 西向](#evidence-5) | 8058–10457 | 216.26 m | 0.36 m | 1 / 2 | 0 |
| [73 · 东向](#evidence-6) | 9166–11565 | 235.22 m | 0.18 m | 1 / 2 | 0 |
| [131 · 南向](#evidence-7) | 8888–11287 | 196.32 m | 0.18 m | 1 / 2 | 0 |

### 遮挡首帧

逐帧核对 4 辆具名车和 4 名行人在六个机位的 345,600 条记录。每段八个目标均取得唯一绑定。三条路线共用起始路段，九个完整事件来自同一辆停放 Tesla 和同一名过街行人，后者在两个机位分别经历完整遮挡。另外 19 次候选转移只达到局部遮挡。两辆匿名背景交通车参与场景及世界轨迹检查，逐像素首帧核验的对象为上述八个具名目标。

| 种子 | 目标、机位 | 原实例码 | 连续完全遮挡帧数 | 首个轮廓像素帧 | 几何确认首帧 | 首帧目标像素 | 同帧 HSS 框内点数 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 行人 return_02 · 正前 | 2276 | 52 | 8249 | 8251 | 243 | 0 |
| 17 | 行人 return_02 · 左前 | 2276 | 92 | 8275 | 8275 | 176 | 93 |
| 17 | Tesla · 左前 | 1931 | 62 | 8276 | 8281 | 4533 | 398 |
| 73 | 行人 return_02 · 正前 | 2246 | 52 | 9357 | 9359 | 243 | 0 |
| 73 | 行人 return_02 · 左前 | 2246 | 92 | 9383 | 9383 | 176 | 78 |
| 73 | Tesla · 左前 | 1931 | 62 | 9384 | 9389 | 4533 | 412 |
| 131 | 行人 return_02 · 正前 | 2258 | 52 | 9079 | 9081 | 243 | 0 |
| 131 | 行人 return_02 · 左前 | 2258 | 92 | 9105 | 9105 | 176 | 90 |
| 131 | Tesla · 左前 | 1931 | 62 | 9106 | 9111 | 4533 | 446 |

几何确认首帧上，每例都有独立射线命中原实例码。左前 Tesla 和正前行人的轮廓像素分别提前 5 帧和 2 帧出现，左前行人的像素与几何确认同步。三次正前行人再现的 HSS 目标框均为零回波，这三个世界帧各自有完整且时间一致的 HSS 点云。[西向逐帧证据](#evidence-8) · [东向逐帧证据](#evidence-9) · [南向逐帧证据](#evidence-10)

### 传感器与世界轨迹

三段实际解码 43,200 张鱼眼 RGB、43,200 张配对实例图和 7,200 帧 HSS。13 路索引缺失、重复、乱序、额外帧均为 0，各路对主时钟的最大偏差为 0 秒。六个机位在每个 tick 都完成了实例边界到真实鱼眼 RGB 的重投影。按段、机位汇总，边缘距离的中位数均为 0.955 像素，3 像素以内的平均比例为 93.21%–97.04%。

每段 154 个世界对象 ID（含地图车辆）都覆盖 2,400 帧，时间戳均与主索引一致，五辆具名车的状态与世界位置最大差值为 0 米。全体对象的最大相邻帧位移依次为 0.2921、0.2925、0.2964 米。[西向世界轨迹核对](#evidence-11) · [东向世界轨迹核对](#evidence-12) · [南向世界轨迹核对](#evidence-13)

### 演示视频

每条路线各选行人首帧、车辆首帧和路线检查点，共九个片段。六路鱼眼、原实例高亮及 HSS 取自同一世界帧，检查点展示六路环视拼接的地面 IPM。视频为 1440 × 810 H.264、20 fps、50.45 秒。独立完整解码 1,009 帧，并对照原始主索引核对了每个剪辑区间、配置哈希、事件实例及九个关键帧的画面。[观看演示](#evidence-14) · [剪辑与源帧映射](#evidence-15) · [视频复核结果](#evidence-16)

## 本地验证资料

以下路径相对于采集机上的仓库根目录。实录数据和生成的报告未纳入 Git。

- <a name="evidence-1"></a>实录副本错误注入 — `raw_data/batches/town10hd_corrected_20261206/west_avenue/record_2026_1206_1223/negative_controls.json`
- <a name="evidence-2"></a>三条路线的逐项比对 — `raw_data/batches/town10hd_corrected_20261206/route_comparison.json`
- <a name="evidence-3"></a>中断记录 — `raw_data/batches/town10hd_corrected_20261206/preflight/interrupted_west/interruption.json`
- <a name="evidence-4"></a>批次验收 JSON — `raw_data/batches/town10hd_corrected_20261206/batch_acceptance.json`
- <a name="evidence-5"></a>17 · 西向 — `raw_data/batches/town10hd_corrected_20261206/west_avenue/record_2026_1206_1223/batch_validation.json`
- <a name="evidence-6"></a>73 · 东向 — `raw_data/batches/town10hd_corrected_20261206/east_avenue/record_2026_1206_1308/batch_validation.json`
- <a name="evidence-7"></a>131 · 南向 — `raw_data/batches/town10hd_corrected_20261206/south_corridor/record_2026_1206_1403/batch_validation.json`
- <a name="evidence-8"></a>西向逐帧证据 — `raw_data/batches/town10hd_corrected_20261206/west_avenue/record_2026_1206_1223/reappearance_frames.csv`
- <a name="evidence-9"></a>东向逐帧证据 — `raw_data/batches/town10hd_corrected_20261206/east_avenue/record_2026_1206_1308/reappearance_frames.csv`
- <a name="evidence-10"></a>南向逐帧证据 — `raw_data/batches/town10hd_corrected_20261206/south_corridor/record_2026_1206_1403/reappearance_frames.csv`
- <a name="evidence-11"></a>西向世界轨迹核对 — `raw_data/batches/town10hd_corrected_20261206/west_avenue/record_2026_1206_1223/world_id_continuity.json`
- <a name="evidence-12"></a>东向世界轨迹核对 — `raw_data/batches/town10hd_corrected_20261206/east_avenue/record_2026_1206_1308/world_id_continuity.json`
- <a name="evidence-13"></a>南向世界轨迹核对 — `raw_data/batches/town10hd_corrected_20261206/south_corridor/record_2026_1206_1403/world_id_continuity.json`
- <a name="evidence-14"></a>观看演示 — `raw_data/batches/town10hd_corrected_20261206/highlights.mp4`
- <a name="evidence-15"></a>剪辑与源帧映射 — `raw_data/batches/town10hd_corrected_20261206/edit.json`
- <a name="evidence-16"></a>视频复核结果 — `raw_data/batches/town10hd_corrected_20261206/video_validation.json`
