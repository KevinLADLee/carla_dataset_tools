# Town10HD 基础交通流

[English version](TRAFFIC_FLOW.md)

在同一份采集 YAML 中指定车辆、行人、路口配时和传感器。遮挡由车辆与行人的相对位置自然产生，日常录制没有探针开销。需要核对遮挡后第一帧是否画出原实例时，使用[独立的遮挡质检工具](OCCLUSION_QA_CN.md)。

## 如何组合

只需要基础车流和人流时，使用[按数量生成的完整示例](../config/examples/town10hd_population.yaml)。`other_vehicles` 和 `pedestrians` 各自接受 `count`、`radius_m` 和 `seed`。生成器自动选择行人起终点，按需保留少量固定的 `crossings`。详见[采样规则、清单与实录复跑](TRAFFIC_POPULATION_CN.md)。

[可直接录制的 YAML](../config/examples/town10hd_flow.yaml) 使用现有顶层字段。先选地图、车辆与机位，再按需添加过街行人和路口配时。以下片段来自示例里的一个过街方向。

```yaml
pedestrians:
  seed: 42
  cross_factor: 1.0
  crossings:
    - name: return_02
      blueprint: walker.pedestrian.0050
      start: {x: -29.4, y: -59.8, z: 1.05}
      goal: {x: -29.4, y: -76.8, z: 1.05}
      speed_mps: 1.8

traffic_lights: {red_time: 3.0, green_time: 15.0, yellow_time: 1.0, record_states: true}
```

| 需求 | 配置与行为 |
| --- | --- |
| 主车和普通交通 | 在 `actors` 配置具名车。指定 `parked: true` 停车，使用 `tm_speed_kmh` 让 Traffic Manager 控制行驶，也可固定路线。用 `other_vehicles` 增加匿名背景交通。 |
| 过街 | 每条 `crossings` 对应一个行人和一个 `controller.ai.walker`。由官方控制器导航，到达时停住。行人起终点和车辆出生点使用工具的右手坐标，严格路线的途经点使用 CARLA 原生坐标。 |
| 信号灯 | 省略 `traffic_lights` 沿用地图默认周期。只写 `{record_states: true}` 可记录默认周期。自定义配时需同时给出红、绿、黄三项秒数，作用于全图。路口灯组由 CARLA 调度，不保证每盏灯按三项之和独立循环。记录开关默认关闭。 |

正式采集由 [DataRecorder](../recorder/session.py) 推进每个世界步。[TrafficFlow](../recorder/traffic_flow.py) 在当前世界中组合 [Crossings](../recorder/pedestrians.py) 和 [TrafficLights](../recorder/traffic_lights.py)。行人控制器生成后需要一次预热同步，发生在采样开始前。采样期间没有额外 tick。组件写入失败时该帧组不进索引，恢复只承认已经提交的帧组。

## 复跑与核验

从仓库根目录运行，使用本机发行包和连续四个空闲端口。可以将同一份 YAML 直接交给 [S2 批量入口](S2_BATCH_CN.md)。

```sh
set -e
py=.venv/bin/python
cfg=config/examples/town10hd_flow.yaml
"$py" tools/config_validate.py "$cfg"
mkdir -p raw_data
out=$(mktemp -d "$PWD/raw_data/flow-XXXXXXXX")
"$py" data_recorder.py --config "$cfg" --output-root "$out" --port 3690 --launch-server
"$py" tools/verify_recording.py "$out"/record_* --config "$cfg"
```

通用核验按主索引对齐每路观测，并校验以下文件。核验通过要求输出 `passed=true` 和 `status=complete`。读取未完成的录制时只检查已提交部分，报告中会说明中断。

| 文件 | 内容 |
| --- | --- |
| `pedestrian_tracks.csv` | 世界帧、仿真时间、行人名字、世界 actor ID、姿态、是否在行车道和是否到达 |
| `traffic_light_states.csv` | 每个采样帧按数值 actor ID 升序记录灯态。清单的 `traffic_lights.actors` 保存 OpenDRIVE ID 和预热后回读的配时。报告的 `traffic_light_changes` 统计同一盏灯在相邻采样间的状态变化，跳采时中间变化可能不可见 |

## 历史基线

以下记录对应提交 `359c3d2` 的三份旧请求。历史报告中的遮挡观测由当时的 YAML 开关启用，所列配置哈希只适用于对应归档。新请求使用上面的示例，普通段与专项段的复跑结果见[本轮验收](OCCLUSION_QA_CN.md)。

下列链接指向本机保留的原始录制和报告，未纳入 Git。[汇总 JSON](#evidence-1) 含每一路的计数、配置 SHA-256、轨迹和故障注入结果。三段均由官方 CARLA 1.0 Linux 发行包及对应 Python wheel 完成，客户端和服务端均为 1.0，地图 Town10HD_Opt，天气 ClearNoon，种子 42，5 辆具名车和 2 辆背景车全部生成。录制和通用核验均退出 0，三份报告均为 `complete`、`passed=true`。

| 实录及核验 | 世界帧 | 采样 | 结果 |
| --- | --- | --- | --- |
| [完整交通流](#evidence-2) · [逐路核验](#evidence-3) | 6822–7301 | 每步，480 组 | 六路鱼眼 2,880 张、六路实例 2,880 张、HSS 480 帧，每路 480 条共 6,240 条。丢帧、重复、乱序、错配均为 0 |
| [仅车辆和地图灯态](#evidence-4) · [核验](#evidence-5) | 7750–7762 | 每 3 步，5 组 | 仅前视实例和 HSS 各 5 帧，无行人。一个机位两台车，10 条遮挡观测、75 条灯态。默认红、绿、黄分别 2、10、3 秒 |
| [仅车辆和传感器](#evidence-6) · [核验](#evidence-7) | 8427–8439 | 每 3 步，5 组 | 前视实例和 HSS 各 5 帧，没有额外行人、灯态或射线文件 |

完整配置 SHA-256 为 `cadf8702813ec3e3c69caf89500999b2768cb542b9b1691035c5aa95b8b1abce`。[时钟对照](#evidence-8)覆盖 1,920 条行人轨迹、7,200 条灯态和 23,040 条机位目标记录，三段最大时差均为 0。主段的 15 盏灯按红、绿、黄分别 3、15、1 秒设置并读回。第 7102 帧有 5 盏绿转黄，第 7122 帧这 5 盏黄转红，第 7183 帧另 5 盏红转绿。控制器自主调度，共观测到 15 次单灯状态变化。

自车行驶 52.17 m，两辆具名移动车行驶 89.26 和 124.83 m。四名行人的世界 ID 分别为 69、71、73 和 75，轨迹连续，均过街到达，终点误差小于 0.5 m。六路鱼眼每帧均与共机位实例图重投影，边界误差中位数均为 0.955 px。[运动、对齐与过街报告](#evidence-9)

### 遮挡与首帧

关联系统给八个具名目标全部绑定了实例码。[逐机位报告](#evidence-10)中有三次完整再现，涉及同一名行人和一辆车。三次均在首个几何确认帧找到遮挡前的原码，错码与漏画均为 0。有限的物理采样点可能晚于轮廓边缘露出。

| 目标与机位 | 世界 ID / 实例码 | 连续全遮挡帧 | 轮廓首帧 | 几何首帧 | 几何首帧同码命中像素 | HSS 框内点 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| return_02 正前 | 75 / 2241 | 52 | 7013 | 7015 | 5 | 0 |
| return_02 左前 | 75 / 2241 | 92 | 7039 | 7039 | 8 | 78 |
| parked_target 左前 | 53 / 1931 | 62 | 7040 | 7045 | 2 | 412 |

第 7015 帧 HSS 文件含 80,935 个点，行人框内为零。检查雷达原点到该行人包围盒中心和八角的线段，均与前方车辆包围盒相交。包围盒只提供粗略的几何解释。第 7038 帧行人框内再次测得 9 个点。同步判据是点云文件、帧号、位姿与时钟完整一致，单个目标回波单独报告。[逐帧点云复核](#evidence-11)

### 错误对照与兼容性

- 在[实录副本](#evidence-12)交换第 7045 帧车辆码 1931 与 1708、第 7015 帧行人码 2241 与 2227，并独立核对第 7045 帧 HSS 偏移 50 ms。三处均检出，原件哈希一致。
- [短段副本](#evidence-13)在第 7753 帧分别错移灯态时钟 50 ms、把射线横坐标改为 −1，两次都拒绝该帧，最后通过的帧为 7750。
- [349 项单测](#evidence-14)通过。原 A/B 和两套三路线批次生成的七份配置逐字节不变，继续使用各自原有的 CLI 探针。原 [480 帧 CLI 实录](#evidence-15)通过，历史串行和并行各 100 项的离线核验 JSON 与本轮修改前一致。此次实录限于西向主段和两段短对照。

## 本地验证资料

以下路径相对于采集机上的仓库根目录。实录数据和生成的报告未纳入 Git。

- <a name="evidence-1"></a>汇总 JSON — `raw_data/audits/traffic_flow_20261218/report.json`
- <a name="evidence-2"></a>完整交通流 — `raw_data/audits/traffic_flow_20261218/full/record_2026_1220_1614/`
- <a name="evidence-3"></a>逐路核验 — `raw_data/audits/traffic_flow_20261218/full.verify.json`
- <a name="evidence-4"></a>仅车辆和地图灯态 — `raw_data/audits/traffic_flow_20261218/vehicle_only.yaml`
- <a name="evidence-5"></a>核验 — `raw_data/audits/traffic_flow_20261218/vehicle_only.verify.json`
- <a name="evidence-6"></a>仅车辆和传感器 — `raw_data/audits/traffic_flow_20261218/plain.yaml`
- <a name="evidence-7"></a>核验 — `raw_data/audits/traffic_flow_20261218/plain.verify.json`
- <a name="evidence-8"></a>时钟对照 — `raw_data/audits/traffic_flow_20261218/full.sync.json`
- <a name="evidence-9"></a>运动、对齐与过街报告 — `raw_data/audits/traffic_flow_20261218/full/record_2026_1220_1614/occlusion_acceptance.json`
- <a name="evidence-10"></a>逐机位报告 — `raw_data/audits/traffic_flow_20261218/full/record_2026_1220_1614/reappearance.json`
- <a name="evidence-11"></a>逐帧点云复核 — `raw_data/audits/traffic_flow_20261218/lidar_7015.json`
- <a name="evidence-12"></a>实录副本 — `raw_data/audits/traffic_flow_20261218/full/record_2026_1220_1614/negative_controls.json`
- <a name="evidence-13"></a>短段副本 — `raw_data/audits/traffic_flow_20261218/flow_negative.json`
- <a name="evidence-14"></a>349 项单测 — `raw_data/audits/traffic_flow_20261218/unit-final.log`
- <a name="evidence-15"></a>480 帧 CLI 实录 — `raw_data/audits/traffic_flow_20261218/prior-ab-final.json`
