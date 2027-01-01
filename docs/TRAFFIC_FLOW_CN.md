# Town10HD 交通流

[English version](TRAFFIC_FLOW.md)

## 如何组合

日常无探针，首帧身份用[专项验收](OCCLUSION_QA_CN.md)。

- [按量](../config/examples/town10hd_population.yaml)为 `other_vehicles`、`pedestrians` 各设 `count`、`radius_m`、`seed`。[采样](TRAFFIC_POPULATION_CN.md)可加固定过街。
- [示例](../config/examples/town10hd_flow.yaml)在 `actors` 设具名车，选 `parked: true`、目标速度 `tm_speed_kmh` 或路线，另加匿名车。每人由 `controller.ai.walker` 导航到达即停。出生和过街端点右手系，严格路线用 CARLA 坐标。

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

默认地图周期，不记录。仅写 `{record_states: true}` 可记录。改全图配时须给三色秒数。灯组调度，单灯周期未必等于总和。

[录制器](../recorder/session.py)推进，[交通流](../recorder/traffic_flow.py)组合[行人](../recorder/pedestrians.py)和[灯](../recorder/traffic_lights.py)。控制器采前预热一步，采样无额外步进。写失败不提交帧组。

## 复跑与核验

根目录留连续四端口。[S2](S2_BATCH_CN.md)同配置。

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

须 `passed=true` 且 `status=complete`。中断仅核已提交组。按主索引对齐。

- `pedestrian_tracks.csv` 存帧、时间、名、ID、位姿、车道和到达。
- `traffic_light_states.csv` 每帧按数字ID排序。`traffic_lights.actors` 存OpenDRIVE ID和预热后配时。`traffic_light_changes` 计采样间变化，跳采可漏。

## 历史基线

`359c3d2` 用旧YAML探针和归档哈希。见[新验收](OCCLUSION_QA_CN.md)。[三段](#evidence-1)用CARLA 1.0 Linux、Town10HD_Opt、ClearNoon、种子42，五辆具名车和两辆背景车均生成。录制、核验均退出0。

| 实录/核验 | 帧 | 步距/组 | 解码 |
| --- | --- | --- | --- |
| [完整](#evidence-2)/[核验](#evidence-3) | 6822–7301 | 1/480 | 六对鱼眼、实例各2880，HSS 480，6240条有序匹配。 |
| [灯态](#evidence-4)/[核验](#evidence-5) | 7750–7762 | 3/5 | 前实例和HSS各五，无行人。两车10次探测、75条灯态，红绿黄2/10/3 s。 |
| [普通](#evidence-6)/[核验](#evidence-7) | 8427–8439 | 3/5 | 同上，无行人、灯态或射线记录。 |

主段SHA-256 `cadf8702813ec3e3c69caf89500999b2768cb542b9b1691035c5aa95b8b1abce`。

- [时差](#evidence-8)均0。行人1920、灯态7200、探针23,040条。15灯回读3/15/1 s。五灯7102帧绿转黄、7122转红，另五灯7183转绿。
- [路程](#evidence-9)自车及两车52.17/89.26/124.83 m。行人69/71/73/75连续过街，终点误差<0.5 m。六路边界误差中位数均0.955 px。

### 首帧

[八目标](#evidence-10)均绑码。几何首帧无漏画错码，轮廓可提前。

| 目标/机位 | ID/码 | 全遮帧 | 轮廓 | 几何 | 命中像素 | HSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| return_02 前 | 75/2241 | 52 | 7013 | 7015 | 5 | 0 |
| return_02 左前 | 75/2241 | 92 | 7039 | 7039 | 8 | 78 |
| parked_target 左前 | 53/1931 | 62 | 7040 | 7045 | 2 | 412 |

[HSS](#evidence-11) 7015帧80,935点全在框外。至框心及角点均穿车框，仅供参考。7038帧框内九点。同步查文件、帧、位姿和时钟，回波另计。

### 对照

- [副本](#evidence-12)检出7045帧车辆1931↔1708和HSS偏50 ms、7015帧人2241↔2227，原件哈希不变。
- [短段](#evidence-13)拒绝7753帧灯偏50 ms和射线x=−1，上帧7750通过。
- [349项单测](#evidence-14)、[480帧CLI](#evidence-15)通过。七份A/B和批次配置及CLI探针不变，历史串并行各100项复验JSON不变。仅新录西向及两短段。

## 本地证据

本地目录 `raw_data/audits/traffic_flow_20261218/`，不入库。

- <a name="evidence-1"></a>汇总 — `report.json`
- <a name="evidence-2"></a>主段 — `full/record_2026_1220_1614/`
- <a name="evidence-3"></a>核验 — `full.verify.json`
- <a name="evidence-4"></a>灯态 — `vehicle_only.yaml`
- <a name="evidence-5"></a>核验 — `vehicle_only.verify.json`
- <a name="evidence-6"></a>普通 — `plain.yaml`
- <a name="evidence-7"></a>核验 — `plain.verify.json`
- <a name="evidence-8"></a>时钟 — `full.sync.json`
- <a name="evidence-9"></a>运动 — `full/record_2026_1220_1614/occlusion_acceptance.json`
- <a name="evidence-10"></a>事件 — `full/record_2026_1220_1614/reappearance.json`
- <a name="evidence-11"></a>点云 — `lidar_7015.json`
- <a name="evidence-12"></a>故障 — `full/record_2026_1220_1614/negative_controls.json`
- <a name="evidence-13"></a>短段故障 — `flow_negative.json`
- <a name="evidence-14"></a>测试 — `unit-final.log`
- <a name="evidence-15"></a>CLI — `prior-ab-final.json`
