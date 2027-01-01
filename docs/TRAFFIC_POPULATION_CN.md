# 按数量生成交通流

[English version](TRAFFIC_POPULATION.md)

## 日常配置

在[采集 YAML](../config/examples/town10hd_population.yaml)顶层添加。非法值及重名在启动前拒绝。

```yaml
other_vehicles: {count: 8, radius_m: 85, seed: 17}
pedestrians: {count: 12, radius_m: 70, seed: 73}
```

| 字段 | 规则 |
| --- | --- |
| `count` | 额外随机数，整数≥0。两个 `spawn_points` 加 `count: 8` 共10辆。固定行人同样相加。仅 `count: 0` 不启控制器。 |
| `radius_m` | 可选正数，以 `actors[0]` 配置出生点（索引或位姿）为圆心，仅限随机起点水平距离。省略则全图。 |
| `seed` | 整数0–2147483647，独立继承 `recording.seed`（42）。`tools/config_capture.py --seed` 仅改默认。控制出生点、蓝图及Traffic Manager或行人目标与过街。 |
| `pedestrians.cross_factor` | 过街概率0–1，默认0.2，受路径限制。指定端点用[固定路线](TRAFFIC_FLOW_CN.md)。 |

- 抽取空闲地图出生点和车型（含两轮车），使用当前服务的 Traffic Manager 端口。冲突时尝试剩余点，固定点不重新分配。
- OpenDRIVE 人行道按种子采样并验地面。`sampling` 为 `sidewalk` 或回退 `navigation`，后者可能不复现。`controller.ai.walker` 用蓝图步速。随机行人近目标换点，`arrived` 恒0，固定行人到达停。
- 仅录制器步进。有限重试，不越界，缺员判失败，清理主体及控制器。

## 核验与复跑

查 `dataset_info.json` 内 `background_vehicles` 请求及生成数、`background_traffic.actors` 的ID、车型、点号及右手坐标。`pedestrians.actors` 从 `walker_0001` 起列行人和控制器ID、蓝图、起点、初始目标及速度。`attempts` 计车辆和随机行人实际生成尝试，不计过滤。请求须满足100%。

`pedestrian_tracks.csv` 位姿与世界ID、解码帧有序唯一对齐（1 µs）。旧档缺车辆ID仅验数量下界。日常无探针，专项用[固定过街](../config/examples/town10hd_flow.yaml)。

从仓库根目录运行，预留四个连续端口。日常只需录制并核验主段。各段独立启动服务。

```sh
set -e
py=.venv/bin/python
cfg=config/examples/town10hd_population.yaml
mkdir -p raw_data
out=$(mktemp -d "$PWD/raw_data/population-XXXXXXXX")
"$py" tools/config_validate.py "$cfg"
"$py" data_recorder.py --config "$cfg" --output-root "$out/main" --port 3690 --launch-server
"$py" tools/verify_recording.py "$out"/main/record_* --config "$cfg"

sed 's/frame_total: 120/frame_total: 12/' "$cfg" > "$out/repeat.yaml"
sed 's/seed: 17/seed: 73/; s/radius_m: 70, seed: 73/radius_m: 70, seed: 131/' "$out/repeat.yaml" > "$out/other.yaml"
for take in repeat other; do
    "$py" tools/config_validate.py "$out/$take.yaml"
    "$py" data_recorder.py --config "$out/$take.yaml" --output-root "$out/$take" --port 3690 --launch-server
    "$py" tools/verify_recording.py "$out/$take"/record_* --config "$out/$take.yaml"
done
"$py" tests/validate_traffic_population.py "$out"/main/record_* "$out"/repeat/record_* "$out"/other/record_* > "$out/report.json"
```

## 实录

CARLA 1.0 Linux 配套wheel，Epic离屏，64次/像素。Town10HD_Opt，ClearNoon，20 Hz。主段SHA-256 `56971ae4b7d4415f6e15eb250913b67f4dabd3f3f8845442e4d4e201451054c4`。

| 段 | 车/人种子 | 帧 | 生成 | 最远起点（m） | 解码 | 时差 |
| --- | --- | --- | --- | --- | ---: | ---: |
| 主 | 17/73 | 6880–6999 | 8/12 | 83.26/66.10 | 840 | 0 s |
| 同种子 | 17/73 | 7355–7366 | 8/12 | 83.26/66.10 | 84 | 0 s |
| 换种子 | 73/131 | 8742–8753 | 8/12 | 75.34/64.49 | 84 | 0 s |

- 车辆24/24、行人36/36首次即成功。六路鱼眼和HSS各144帧，灯态2160、行人1728条，无缺失、重复、乱序或身份中断。同种子蓝图、目标、速度和起点相同（按点位和人名差0 m）。换种子两类起点均变。
- [主段](#evidence-1)≥120帧，车辆每步≤3 m，行人≤0.5 m，背景车和人各半须走>1 m。自车、车、人行程12.56、20.58–25.75、6.55–10.12 m，最大步移0.111、0.292、0.085 m。0.6 s短段仅验采样及同步。
- [副本](#evidence-2)车ID无效首帧失败，行人改ID、缺行或偏50 ms均在7361帧失败。原件哈希不变。
- [混合](#evidence-3)保留五辆具名车、两个固定点、四人过街。种子42加三车四人，达5/5及8/8。[7974–7981帧](#evidence-4)六对相机及HSS解码104条，轨迹连续，偏差0 s。
- [半径0.1 m](#evidence-5)录制和核验均退出1。`failure_reason` 为 `other_vehicles: requested 8, spawned 0`。无提交或核验帧。393项测试通过，两段480帧固定归档复验一致。

## 本地证据

本地目录 `raw_data/audits/town10hd_population_20261220/`，不入库。

- <a name="evidence-1"></a>里程 — `report.json`
- <a name="evidence-2"></a>故障 — `faults.json`
- <a name="evidence-3"></a>混合 — `mixed.yaml`
- <a name="evidence-4"></a>核验 — `mixed.verify.json`
- <a name="evidence-5"></a>容量 — `tiny.verify.json`
