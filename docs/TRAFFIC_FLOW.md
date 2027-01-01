# Traffic flow in Town10HD

[Chinese version](TRAFFIC_FLOW_CN.md)

Configure vehicles, pedestrians, traffic light timing and sensors in a single capture YAML. Occlusion occurs naturally as vehicles and pedestrians move. Routine recording incurs no probe overhead. Use the [standalone occlusion checks](OCCLUSION_QA.md) to verify that the same instance appears on the first visible frame after occlusion.

## Compose a scene

For basic vehicle and pedestrian traffic, use the [complete population example](../config/examples/town10hd_population.yaml). Both `other_vehicles` and `pedestrians` accept `count`, `radius_m` and `seed`. The generator selects pedestrian start and end points automatically. You can also specify a few fixed `crossings`. See [sampling rules, manifests and rerun instructions](TRAFFIC_POPULATION.md).

The [ready-to-run YAML](../config/examples/town10hd_flow.yaml) uses the existing top-level fields. Choose the map, vehicles and camera positions first, then add pedestrian crossings and traffic light timing as needed. The excerpt below shows one crossing direction from the example.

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

| Requirement | Configuration and behavior |
| --- | --- |
| Ego vehicle and other traffic | Define named vehicles in `actors`. Use `parked: true` for a parked vehicle, `tm_speed_kmh` for Traffic Manager control or a fixed route. Add unnamed background traffic with `other_vehicles`. |
| Crossings | Each entry in `crossings` creates one pedestrian and one `controller.ai.walker`. The CARLA controller navigates to the destination and stops there. Pedestrian endpoints and vehicle spawn positions use the toolkit's right-handed coordinates. Strict route waypoints use native CARLA coordinates. |
| Traffic lights | Omit `traffic_lights` to retain the map's default cycles. Set only `{record_states: true}` to record those cycles. Custom timing requires red, green and yellow durations in seconds and applies across the map. CARLA schedules groups of lights at intersections, so an individual light's cycle may differ from the sum of the three durations. State recording is off by default. |

[DataRecorder](../recorder/session.py) advances every world step during production capture. [TrafficFlow](../recorder/traffic_flow.py) combines [Crossings](../recorder/pedestrians.py) and [TrafficLights](../recorder/traffic_lights.py) in the current world. Pedestrian controllers require one synchronization step after spawning and before sampling starts. There are no extra ticks during sampling. If a component fails to write, the recorder leaves that frame group out of the index. Recovery accepts only committed groups.

## Repeat and verify

Run from the repository root using the local release and four consecutive free ports. The same YAML also works with the [S2 batch CLI](S2_BATCH.md).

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

The standard verifier aligns each stream with the master index and checks the following files. A successful report contains `passed=true` and `status=complete`. For an incomplete recording, the verifier checks only the committed portion and reports the interruption.

| File | Contents |
| --- | --- |
| `pedestrian_tracks.csv` | World frame, simulation time, pedestrian name, world actor ID, pose, driving lane occupancy and arrival status. |
| `traffic_light_states.csv` | Light states in ascending numeric actor ID order for each sampled frame. The manifest's `traffic_lights.actors` stores OpenDRIVE IDs and timings read back after warm-up. The report's `traffic_light_changes` counts state changes for the same light between consecutive samples. Subsampling can hide intermediate transitions. |

## Historical baseline

These results cover three older requests from commit `359c3d2`. A YAML switch enabled the occlusion observations in the historical reports. The listed configuration hashes apply only to their respective archives. Use the example above for new requests. See the [updated acceptance results](OCCLUSION_QA.md) for routine and dedicated reruns.

The links below point to local raw recordings and reports excluded from Git. The [summary JSON](#evidence-1) includes counts by stream, configuration SHA-256, tracks and fault injection results. All three runs used the official CARLA 1.0 Linux release and matching Python wheel, with client and server both at 1.0, map Town10HD_Opt, ClearNoon weather and seed 42. All 5 named vehicles and 2 background vehicles spawned. Capture and standard verification both exited with code 0. All three reports showed `complete` and `passed=true`.

| Recording and verification | World frames | Sampling | Results |
| --- | --- | --- | --- |
| [Full traffic](#evidence-2) · [Per-stream checks](#evidence-3) | 6822–7301 | Every tick, 480 groups | 2,880 images from six fisheyes, 2,880 images from six instance cameras and 480 HSS frames. Each stream supplied 480 observations, for 6,240 total. Zero missing, duplicate, out-of-order or mismatched frames. |
| [Vehicles and map light states only](#evidence-4) · [Verification](#evidence-5) | 7750–7762 | Every 3 ticks, 5 groups | Front instance camera and HSS only, 5 frames each, no pedestrians. One camera and two vehicles yielded 10 occlusion observations. The run recorded 75 light states. Default red, green and yellow durations were 2, 10 and 3 seconds respectively. |
| [Vehicles and sensors only](#evidence-6) · [Verification](#evidence-7) | 8427–8439 | Every 3 ticks, 5 groups | Front instance camera and HSS each recorded 5 frames. There were no additional pedestrian, light state or ray files. |

The full configuration had SHA-256 `cadf8702813ec3e3c69caf89500999b2768cb542b9b1691035c5aa95b8b1abce`. The [clock comparison](#evidence-8) covered 1,920 pedestrian track entries, 7,200 light states and 23,040 camera-target records. The maximum offset in all three runs was 0. In the main run, all 15 lights reported the configured red, green and yellow durations of 3, 15 and 1 seconds. At frame 7102, 5 lights changed from green to yellow. At frame 7122, those 5 changed from yellow to red. At frame 7183, another 5 changed from red to green. The controller scheduled the lights autonomously, with 15 observed changes across individual lights.

The ego vehicle traveled 52.17 m, and the two named moving vehicles traveled 89.26 and 124.83 m. All four pedestrians, with world IDs 69, 71, 73 and 75, had continuous tracks and finished their crossings within 0.5 m of their destinations. Each of the six fisheyes supported reprojection from its co-located instance image on every frame. The median boundary error was 0.955 px for each camera. [Motion, alignment and crossing report](#evidence-9)

### Occlusion and the first visible frame

The association procedure bound instance codes to all eight named targets. The [per-camera report](#evidence-10) contains three complete reappearances involving one pedestrian and one vehicle. In every case, the first geometrically confirmed frame contained the pre-occlusion code, with zero incorrect codes or missing renders. A silhouette can become visible before the finite set of physical samples detects the target.

| Target and camera | World ID / instance code | Consecutive fully occluded frames | First silhouette frame | First geometric confirmation | Matching ray-hit pixels at confirmation | HSS points inside box |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| return_02 front | 75 / 2241 | 52 | 7013 | 7015 | 5 | 0 |
| return_02 front-left | 75 / 2241 | 92 | 7039 | 7039 | 8 | 78 |
| parked_target front-left | 53 / 1931 | 62 | 7040 | 7045 | 2 | 412 |

The HSS file for frame 7015 contained 80,935 points, with zero inside the pedestrian box. Segments from the LiDAR origin to the center and eight corners of that box all intersected a vehicle box in front. Bounding boxes provide only an approximate geometric explanation. Frame 7038 again contained 9 points inside the pedestrian box. Synchronization requires complete and consistent point cloud files, frame IDs, poses and timestamps. Returns for each target are reported separately. [Frame-by-frame point cloud review](#evidence-11)

### Negative controls and compatibility

- In [recording copies](#evidence-12), we swapped vehicle codes 1931 and 1708 at frame 7045 and pedestrian codes 2241 and 2227 at frame 7015. We separately shifted the HSS timestamp at frame 7045 by 50 ms. The checks detected all three changes. Original file hashes remained intact.
- In separate [short-run copies](#evidence-13), we shifted the light state timestamp by 50 ms and changed a ray's horizontal coordinate to −1 at frame 7753. Both tests rejected that frame. The last verified frame was 7750.
- [349 unit tests](#evidence-14) passed. The seven configuration files generated by the original A/B and two three-route batch workflows remained byte-identical, and those workflows retained their existing CLI probes. The original [480-frame CLI recording](#evidence-15) passed. Offline verification JSON for the historical serial and parallel batches of 100 jobs each matched the reports from before this change. New live captures covered only the westbound main run and two short controls.

## Local evidence

Paths are relative to the repository root on the capture machine. Git excludes recordings and generated reports.

- <a name="evidence-1"></a>summary JSON — `raw_data/audits/traffic_flow_20261218/report.json`
- <a name="evidence-2"></a>Full traffic — `raw_data/audits/traffic_flow_20261218/full/record_2026_1220_1614/`
- <a name="evidence-3"></a>Per-stream checks — `raw_data/audits/traffic_flow_20261218/full.verify.json`
- <a name="evidence-4"></a>Vehicles and map light states only — `raw_data/audits/traffic_flow_20261218/vehicle_only.yaml`
- <a name="evidence-5"></a>Verification — `raw_data/audits/traffic_flow_20261218/vehicle_only.verify.json`
- <a name="evidence-6"></a>Vehicles and sensors only — `raw_data/audits/traffic_flow_20261218/plain.yaml`
- <a name="evidence-7"></a>Verification — `raw_data/audits/traffic_flow_20261218/plain.verify.json`
- <a name="evidence-8"></a>clock comparison — `raw_data/audits/traffic_flow_20261218/full.sync.json`
- <a name="evidence-9"></a>Motion, alignment and crossing report — `raw_data/audits/traffic_flow_20261218/full/record_2026_1220_1614/occlusion_acceptance.json`
- <a name="evidence-10"></a>per-camera report — `raw_data/audits/traffic_flow_20261218/full/record_2026_1220_1614/reappearance.json`
- <a name="evidence-11"></a>Frame-by-frame point cloud review — `raw_data/audits/traffic_flow_20261218/lidar_7015.json`
- <a name="evidence-12"></a>recording copies — `raw_data/audits/traffic_flow_20261218/full/record_2026_1220_1614/negative_controls.json`
- <a name="evidence-13"></a>short-run copies — `raw_data/audits/traffic_flow_20261218/flow_negative.json`
- <a name="evidence-14"></a>349 unit tests — `raw_data/audits/traffic_flow_20261218/unit-final.log`
- <a name="evidence-15"></a>480-frame CLI recording — `raw_data/audits/traffic_flow_20261218/prior-ab-final.json`
