# 按数量生成基础交通流

[English version](TRAFFIC_POPULATION.md)

## 开发前确定的验收标准

1. `other_vehicles` 和 `pedestrians` 均可只写 `count`、`radius_m` 和 `seed`。数量指额外随机生成的数量，可为零。保留指定停车点和显式过街路线。半径以第一台采集主体的配置出生点为圆心，按水平距离筛选随机出生点，省略时允许全图。两个种子分别默认继承 `recording.seed`，未指定则为 42。非法数量、半径、种子和重名在启动前报错。
2. 背景车辆使用地图出生点和官方 Traffic Manager。行人从地图人行道取点，由 `controller.ai.walker` 在导航网格上行走，无需逐人填写路线。生成与重试有界，不能越界补足。记录请求数、成功数、实际 ID、蓝图、出生位置、随机种子和行人初始目的地。容量不足要明确报告，禁止将缺员段判为通过。清理所有已创建的控制器和参与者。
3. 在 CARLA 1.0 Town10HD_Opt、ClearNoon、20 Hz 实录。主段含移动自车、8 辆随机背景车和 12 名随机行人，半径分别 85 m、70 m。至少录 120 帧，保留六路鱼眼 RGB、HSS 与世界轨迹。另录相同种子复跑和更换种子的短段。各段请求满足率须为 100%，出生点全部在范围内。对比同种子的出生点、蓝图和初始目的地，不依赖跨段 CARLA ID。换种子后两类参与者的抽样均应变化。
4. 逐帧核对每个真实 ID 在世界中的轨迹，行人轨迹表与世界坐标和时钟一致。无丢帧、重复、乱序、身份中断，时钟偏差 ≤1 微秒。主段逐步位移上限为车辆 3 m、行人 0.5 m，至少一半的背景车和一半的行人累计移动超过 1 m。统计静止、行驶和步行情况。所有传感器观测均须解码并按世界帧核对。
5. 覆盖零数量、手动和随机混合、半径内无可用点、种子覆盖、缺失或错配 ID 的测试。保留已有固定路线、批次、普通采集默认无探针的行为，运行全量单元测试。

## 日常配置

将以下两行放在采集 YAML 顶层即可，完整文件见 [town10hd_population.yaml](../config/examples/town10hd_population.yaml)。

```yaml
other_vehicles: {count: 8, radius_m: 85, seed: 17}
pedestrians: {count: 12, radius_m: 70, seed: 73}
```

| 参数 | 含义 |
| --- | --- |
| `count` | 额外随机生成的数量，非负整数。比如指定 2 个 `spawn_points` 再加 `count: 8`，背景车总数为 10。手动 `crossings` 与随机行人同样相加。行人只写 `count: 0` 时不启动控制器。 |
| `radius_m` | 选填正数。取第一台主体 `actors[0]` 的配置出生位置为圆心，支持地图索引和显式位置，只限制随机出生点的水平距离。省略允许全图抽样。后续运动、目的地、固定点都不受此半径限制。 |
| `seed` | 可选整数 0 至 2147483647。车辆种子控制车辆选点、车型和官方 Traffic Manager。行人种子控制人行道选点、蓝图、目标及官方过街抽样。未填写的一类独立使用 `recording.seed`，其默认值为 42。`tools/config_capture.py --seed` 只修改这个默认值。 |
| `pedestrians.cross_factor` | 官方控制器的过街概率，默认 0.2，范围 0 至 1。实际是否过街还取决于道路与路径，需要固定起终点时沿用 [crossings](TRAFFIC_FLOW_CN.md)。 |

车辆在可用地图出生点中抽样，跳过已占用的点，生成冲突时尝试剩余候选。通过官方 Traffic Manager 接管，使用当前实例对应的 TM 端口。显式点不会重新分配。车型沿用地图上的车辆蓝图库，包含两轮车。

行人优先从 OpenDRIVE 的人行道候选按种子抽取，在生成前检查地面，按蓝图推荐步速使用 `controller.ai.walker`。随机行人接近目的地后自动选择新目标，固定过街行人到达后停下。地图没有合适的人行道路点时回退到官方导航随机选点，清单的 `sampling` 分别为 `sidewalk` 和 `navigation`。后者的导航网格抽样不保证跨次复现。半径内没有足够候选时，不扩大范围。录制时只由正式录制器推进世界。

## 如何核对

在 `dataset_info.json` 中查看 `background_vehicles` 的请求数和生成数，以及 `background_traffic.actors` 里的实际 ID、蓝图、地图出生点索引和右手坐标。`pedestrians.actors` 中的随机行人名从 `walker_0001` 开始，包含实际行人和控制器 ID、蓝图、出生位置、初始目的地与速度。`attempts` 对车辆统计全部实际生成尝试，对行人只统计随机行人的生成尝试，不计候选点过滤。区分请求满足率与单次生成尝试的成功率。

使用 `tools/verify_recording.py` 解码原始观测，逐帧用世界标签比对全部车辆和行人 ID，校验 `pedestrian_tracks.csv` 的位姿、帧号和时钟。旧档没有背景车 ID 清单时，只能检查背景车数量下界。随机行人的 `arrived` 保持 0。日常录制不启动遮挡质检，原有的固定过街专项继续使用 [town10hd_flow.yaml](../config/examples/town10hd_flow.yaml)。

## 复跑

从仓库根目录执行，使用连续四个空闲端口。每段独立启动与关闭本地服务。只需要日常采集时，运行主段的录制与通用核验即可。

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

## CARLA 1.0 实测

测试使用官方 1.0 Linux 发行包和同版本 Python wheel，Epic 离屏渲染，鱼眼每像素 64 次采样。数据保存在本机 `raw_data/audits/town10hd_population_20261220/`。主段 YAML 的 SHA-256 为 `56971ae4b7d4415f6e15eb250913b67f4dabd3f3f8845442e4d4e201451054c4`。

| 录制 | 车辆 / 行人种子 | 世界帧 | 车 / 人实际生成 | 最远出生距离（车 / 人） | 解码观测 | 最大时差 |
| --- | --- | --- | --- | --- | ---: | ---: |
| 主段 | 17 / 73 | 6880–6999 | 8 / 12 | 83.26 m / 66.10 m | 840 | 0 s |
| 同种子短段 | 17 / 73 | 7355–7366 | 8 / 12 | 83.26 m / 66.10 m | 84 | 0 s |
| 换种子短段 | 73 / 131 | 8742–8753 | 8 / 12 | 75.34 m / 64.49 m | 84 | 0 s |

三个独立服务实例合计生成 24/24 辆背景车和 36/36 名行人，两类都在首次生成尝试成功。六路鱼眼每路 144 张，HSS 共 144 帧，2,160 条灯态和 1,728 条行人记录。未发现丢帧、重复、乱序或 ID 中断。同种子两段的出生位置、蓝图、行人初始目的地、步速完全一致。按地图点和行人名关联首帧世界坐标，最大水平差值为 0 m。更换种子后，两类出生位置集合均改变。

主段自车移动 12.56 m，8 辆背景车各行驶 20.58–25.75 m，12 名行人各步行 6.55–10.12 m。最大逐帧位移分别为自车 0.111 m、背景车 0.292 m、行人 0.085 m。短段只用于复核抽样与同步，未要求 0.6 秒内累计位移超过 1 m。逐个 ID 的距离和首帧位置见本地 [report.json](#evidence-1)。

在同种子短段的临时副本中，分别将背景车 ID 换成不存在的值，将第 7361 帧的一条行人记录换 ID、移除或偏移 50 ms。核验分别在首帧和第 7361 帧停止，原件哈希不变。详见 [faults.json](#evidence-2)。

### 混合与容量反例

- [混合配置](#evidence-3) 保留原交通流中的 5 辆具名车、2 个固定背景车点和 4 名过街行人，再加 3 辆随机背景车和 4 名随机行人。两类都继承种子 42。背景车 5/5、行人 8/8，世界帧 7974–7981，六路鱼眼、六路实例和 HSS 共 104 条观测均解码通过，所有轨迹连续，最大时差 0 秒。[核验报告](#evidence-4)
- 将同种子短段的车辆半径改成 0.1 m，范围内没有出生点。实录和核验均按预期返回 1，`failure_reason` 为 `other_vehicles: requested 8, spawned 0`。未越界补车，未提交任何帧，最后完成帧和核验帧均为空。[失败清单与核验报告](#evidence-5)
- 393 项单元测试通过，固定过街基线的两段 480 帧归档重新核验结果与原报告一致。

## 本地验证资料

以下路径相对于采集机上的仓库根目录。实录数据和生成的报告未纳入 Git。

- <a name="evidence-1"></a>report.json — `raw_data/audits/town10hd_population_20261220/report.json`
- <a name="evidence-2"></a>faults.json — `raw_data/audits/town10hd_population_20261220/faults.json`
- <a name="evidence-3"></a>混合配置 — `raw_data/audits/town10hd_population_20261220/mixed.yaml`
- <a name="evidence-4"></a>核验报告 — `raw_data/audits/town10hd_population_20261220/mixed.verify.json`
- <a name="evidence-5"></a>失败清单与核验报告 — `raw_data/audits/town10hd_population_20261220/tiny.verify.json`
