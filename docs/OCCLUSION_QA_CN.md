# 遮挡与实例身份验收

[English version](OCCLUSION_QA.md)

## 选择测试

[YAML](../config/examples/town10hd_flow.yaml) 配主体、路线、灯、传感器和录制。日常、交通流及S2保留GPU修正，实例可选，无探针、射线或相关文件及字段。

| 目的 | 证据 |
| --- | --- |
| 完整性 | 查文件、时钟、解码、位姿、轨迹及已声明证据。无需遮挡。 |
| 自然遮挡（`--tracks-only`） | 世界框、掩膜和 HSS 核对车后行人轨迹。`first_frame_identity` 为 `null`。 |
| 首帧身份（专项） | 查轨迹与[物理可见性](TOWN10HD_CORRECTED_BATCH_CN.md)。缺现场射线或事件即失败。 |

两种遮挡验收需 Town10HD 行车、六对鱼眼及实例、HSS、多人过街，20 Hz 连续≥400帧。未必有完整事件。

### 普通段

仓库根目录同一终端用空闲端口依次录制。末条可选，`occlusion_acceptance.json` 存各镜头可见性与区间。

```sh
set -e
py=.venv/bin/python
cfg=config/examples/town10hd_flow.yaml
mkdir -p raw_data
out=$(mktemp -d "$PWD/raw_data/occlusion-qa-XXXXXXXX")
"$py" tools/config_validate.py "$cfg"
"$py" data_recorder.py --config "$cfg" --output-root "$out/normal" --port 3690 --launch-server
"$py" tools/verify_recording.py "$out"/normal/record_* --config "$cfg"
"$py" tools/occlusion_qa.py audit "$out"/normal/record_* --tracks-only
```

### 专项段

```sh
"$py" tools/occlusion_qa.py record --config "$cfg" --output-root "$out/qa" --port 3690
"$py" tools/verify_recording.py "$out"/qa/record_* --config "$cfg"
"$py" tools/occlusion_qa.py audit "$out"/qa/record_* --expected-frames 480
```

`record` 管理独占修正服务，默认 `ego_vehicle` 全部实例相机看其余具名车及过街行人。可重复 `--visibility-probes CAMERA TARGET ...` 选子集。

[QualityRecorder](../tools/quality/capture.py) 写盘后、提交前调用 `on_sample`，不改步进、脚本、主体或参数。`visibility_rays.jsonl` 逐帧存机位、世界 ID、蓝图、目标和命中。视野外或超65 m记空。

[轨迹](../tools/quality/trajectory.py)和[重现](../tools/quality/reappearance.py)逐段绑码。`reappearance_frames.csv`、`reappearance.json` 分机位记全遮、轮廓和几何首帧、同码像素及HSS框内点。轮廓可早于射线，HSS可无点。

通过后用副本测同类换码与HSS偏时50 ms，核原件哈希及 `negative_controls.json`。

```sh
"$py" tests/check_reappearance_faults.py "$out"/qa/record_*
```

## Town10HD 实录

`raw_data/audits/occlusion_quality_20261218/` CARLA 1.0两段均为Town10HD_Opt西向、同YAML哈希和Epic设置、ClearNoon、种子42、七车四人及原灯控和机位。

- 20 Hz 各录 24 s，每路须480帧有序唯一无错配。鱼眼2880、实例2880、HSS 480全解码。传感器、主体、灯与世界最大时差0 s（限1 µs）。
- 自车52.17 m（≥10 m），背景车89.26、124.83 m（一车须≥5 m）。四人连续过街。

### 自然事件

`record_2026_1220_1638`，6911–7390 帧。无探针或射线，完整性通过，严格验收失败。联合帧需影像、轨迹和HSS框内点，与几何事件分计。

| 行人 | 机位 | 遮挡 | 帧数 | 联合帧前 → 后 |
| --- | --- | --- | ---: | --- |
| `return_02` | 左前 | 7036–7127 | 92 | 7034 → 7128 |
| `return_02` | 前 | 7050–7101 | 52 | 7042 → 7127 |
| `crossing_01` | 左前 | 6948–6994 | 47 | 6944 → 6998 |

### 几何事件

`record_2026_1220_1650`，7480–7959 帧。六机位八个绑码目标23,040组含空项。车、人各须有事件。全遮连续≥3帧后，同机位几何首帧命中像素均为预锁原码，零漏画错码。

| 目标与机位 | ID/码 | 全遮帧 | 轮廓 | 几何 | 同码/命中像素 | HSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `return_02` 前 | 75/2241 | 52 | 7671 | 7673 | 243/5 | 0 |
| `return_02` 左前 | 75/2241 | 92 | 7697 | 7697 | 176/8 | 78 |
| `parked_target` 左前 | 53/1931 | 62 | 7698 | 7703 | 4533/2 | 412 |

7673帧80,935点全在框外，射线与像素确认身份。检出7703帧1931↔1708、7673帧2241↔2227及7703帧HSS偏时50 ms。三份原件哈希不变。

### 复现性

相对帧五车四人坐标差0 m。15盏OpenDRIVE灯7200条状态一致，每段换相15次。普通段亦同[旧基线](TRAFFIC_FLOW_CN.md)。

480对HSS字节一致。2880对实例图中1.89%像素类别或码不同，89.84%涉及植被。11,520对行人掩膜仅前视 `crossing_01` 的7143/7712、7149/7718各差一个路缘像素，码仍为2195，均非重现首帧。见 `report.json`、`masks.json`。

## 迁移

提交或重跑YAML删 `occlusion`，否则启动前拒绝。探针从 `RecorderOptions`、`data_recorder.py` 移至 `tools/occlusion_qa.py record`，保留 `--visibility-probes`。`tools/town10hd_batch.py --reappearance` 也用此入口。

保留 CARLA 1.0 归档、S2哈希及旧计划。未交付请求删字段重排，探针单录。
