# Town10HD traffic flow

[Chinese version](TRAFFIC_FLOW_CN.md)

## Compose a scene

Record natural occlusion without probes. Use [dedicated QA](OCCLUSION_QA.md) for first-frame identity.

- [Population example](../config/examples/town10hd_population.yaml) configures `other_vehicles` and `pedestrians` separately using `count`, `radius_m` and `seed`. [Sampling](TRAFFIC_POPULATION.md) supports extra fixed crossings.
- In the [fixed example](../config/examples/town10hd_flow.yaml), name vehicles in `actors`. Choose `parked: true`, Traffic Manager (`tm_speed_kmh`) or a route. Add anonymous traffic separately. Each crossing gets a `controller.ai.walker` that stops at arrival. Spawns and crossing endpoints use right-handed coordinates. Strict route points use CARLA coordinates.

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

Omit light settings for map defaults. Recording defaults off. Use `{record_states: true}` alone to log defaults. Overrides require all three durations in seconds, map-wide. CARLA schedules groups, so individual cycles may differ from the sum.

[DataRecorder](../recorder/session.py) advances time. [TrafficFlow](../recorder/traffic_flow.py) combines [walkers](../recorder/pedestrians.py) and [lights](../recorder/traffic_lights.py). Controllers warm up one tick before sampling. No extra ticks during capture. Failed writes leave the group uncommitted.

## Repeat and verify

From the repository root reserve four consecutive ports. [S2](S2_BATCH.md) accepts the same YAML.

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

Require `passed=true` and `status=complete`. Interrupted runs report only committed groups. Match observations by master index.

- `pedestrian_tracks.csv` gives frame, time, name, actor ID, pose, lane and arrival.
- `traffic_light_states.csv` sorts each sample by numeric actor ID. `traffic_lights.actors` holds OpenDRIVE IDs and actual timings after warmup. `traffic_light_changes` counts transitions across samples. Skipped ticks can hide changes.

## Archived baseline

`359c3d2` used legacy YAML probes and archive-specific hashes. See [current tests](OCCLUSION_QA.md). [Summary](#evidence-1) covers three CARLA 1.0 Linux runs on Town10HD_Opt, ClearNoon, seed 42. Five named and two background vehicles spawned. Capture and verification exited 0, all complete.

| Run / check | Frames | Step / groups | Decoded observations |
| --- | --- | --- | --- |
| [Full](#evidence-2) / [verify](#evidence-3) | 6822–7301 | 1 / 480 | Six fisheye and six instance streams, 2880 images each set, HSS 480. All 6240 matched in order. |
| [Lights](#evidence-4) / [verify](#evidence-5) | 7750–7762 | 3 / 5 | Front instance and HSS, five each. No pedestrians. Two cars, 10 probes, 75 states. Red/green/yellow 2/10/3 s. |
| [Plain](#evidence-6) / [verify](#evidence-7) | 8427–8439 | 3 / 5 | Same inputs without walkers, lights or ray logs. |

Full YAML SHA-256 `cadf8702813ec3e3c69caf89500999b2768cb542b9b1691035c5aa95b8b1abce`.

- [Clock](#evidence-8) skew 0 across runs. Full run had 1920 walker records, 7200 states and 23,040 probe samples. All 15 lights read back 3/15/1 s. Five changed green → yellow at 7102, then red at 7122. Five others turned green at 7183.
- [Motion](#evidence-9) of ego and two cars was 52.17/89.26/124.83 m. Walkers 69/71/73/75 crossed continuously and finished <0.5 m from targets. All six views had median boundary error 0.955 px.

### First visible frame

[All eight targets](#evidence-10) bound. Each event recovered the same code at geometric return. Edges may appear earlier.

| Target / view | ID/code | Hidden frames | Outline | Geometry | Hit pixels | HSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| return_02 front | 75/2241 | 52 | 7013 | 7015 | 5 | 0 |
| return_02 front left | 75/2241 | 92 | 7039 | 7039 | 8 | 78 |
| parked_target front left | 53/1931 | 62 | 7040 | 7045 | 2 | 412 |

[HSS](#evidence-11) at 7015 had 80,935 points outside the box. A car box intersected segments to the center and corners, a rough explanation. Frame 7038 had nine in-box hits. Check synchronization by file, frame, pose and clock independently of returns.

### Controls

- [Copies](#evidence-12) caught car 1931↔1708 and a 50 ms HSS shift at 7045, pedestrian 2241↔2227 at 7015. Original hashes unchanged.
- [Short copies](#evidence-13) rejected a 50 ms light shift and ray x = −1 at 7753. Last valid frame 7750.
- [349 tests](#evidence-14) and [480-frame CLI capture](#evidence-15) passed. Seven A/B and batch configs retained bytes and CLI probes. Historical serial and parallel verification JSON matched, 100 jobs each. Only the westbound run and two short controls were new.

## Local evidence

Local files under `raw_data/audits/traffic_flow_20261218/`, excluded from Git.

- <a name="evidence-1"></a>Summary — `report.json`
- <a name="evidence-2"></a>Full — `full/record_2026_1220_1614/`
- <a name="evidence-3"></a>Check — `full.verify.json`
- <a name="evidence-4"></a>Lights — `vehicle_only.yaml`
- <a name="evidence-5"></a>Check — `vehicle_only.verify.json`
- <a name="evidence-6"></a>Plain — `plain.yaml`
- <a name="evidence-7"></a>Check — `plain.verify.json`
- <a name="evidence-8"></a>Clock — `full.sync.json`
- <a name="evidence-9"></a>Motion — `full/record_2026_1220_1614/occlusion_acceptance.json`
- <a name="evidence-10"></a>Events — `full/record_2026_1220_1614/reappearance.json`
- <a name="evidence-11"></a>HSS — `lidar_7015.json`
- <a name="evidence-12"></a>Faults — `full/record_2026_1220_1614/negative_controls.json`
- <a name="evidence-13"></a>Short faults — `flow_negative.json`
- <a name="evidence-14"></a>Tests — `unit-final.log`
- <a name="evidence-15"></a>CLI — `prior-ab-final.json`
