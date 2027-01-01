# Occlusion and instance identity checks

[Chinese version](OCCLUSION_QA_CN.md)

## Acceptance criteria set before development

1. Routine capture YAML describes only traffic participants, pedestrian routes, traffic lights, sensors and recording parameters. Remove `occlusion`. Reject new requests that use the old field before starting the server and explain how to migrate. Preserve the original YAML and hashes for existing CARLA 1.0 recordings so they can still be verified offline.
2. The general recorder, traffic flow and default S2 jobs must never initialize occlusion probes, cast validation rays or write ray files or corresponding manifest fields. Keep the existing GPU rendering fixes. A dedicated tool must explicitly start the occlusion capture and reuse the recorder's sample snapshots without advancing the world again or adding scenario scripts. A routine run without rays must fail the geometric check on the first frame of reappearance.
3. Use the same YAML to record one routine run and one run with probes on the westbound route in CARLA 1.0 Town10HD_Opt. Use ClearNoon, seed 42, 20 Hz and 480 frames for both. Retain 7 vehicles, 4 pedestrians using the official controller, the original traffic light cycles and the same camera positions. Match configuration hashes and rendering settings. Validate each run against its own world frames and timestamps. Actor IDs and pixel instance codes may differ across runs.
4. Fully decode all six fisheye streams, six paired instance streams and HSS for both runs, with 480 samples per stream. Missing, duplicate, out-of-order and mismatched frames must all total 0. The maximum time offset between the world snapshot and any sensor, vehicle, pedestrian or traffic light must be ≤1 µs. The ego vehicle must travel at least 10 m, at least one background vehicle must travel 5 m and all four pedestrians must reach the opposite side with continuous tracks. The raw views, tracks and HSS must also show natural occlusion and reappearance in the routine run.
5. In the run with probes, sample eight targets from six instance camera positions every frame. First lock onto the original instance code using the [existing geometric criteria](TOWN10HD_CORRECTED_BATCH.md). After at least three consecutive frames of full occlusion, check the original code and hit pixels in the first frame where geometry confirms visibility from the same camera. Require at least one vehicle and one pedestrian event. Across all complete events, the number of missing renderings and incorrect codes on that first frame must be 0. Detect both vehicle and pedestrian instance code swaps and a shifted HSS timestamp in copies of the recordings. Keep the originals unchanged.

## Routine use

Set only the actual traffic participants, sensors and world parameters in the [traffic flow YAML](../config/examples/town10hd_flow.yaml). Occlusion occurs naturally as pedestrians cross behind vehicles. Routine recording retains the visibility fix in the renderer. The six instance cameras are also raw sensors. Keep them if your dataset requires them. Routine recording casts no additional physics rays.

| Purpose | Commands | What the checks establish |
| --- | --- | --- |
| Routine capture and integrity checks | `data_recorder.py` and `tools/verify_recording.py` | Check files, per-frame timing, actual decoding, mounting positions and world trajectories. No occlusion event is required. |
| Review natural occlusions in the sample recording | `tools/occlusion_qa.py audit RUN --tracks-only` | Use world bounding boxes, instance images and HSS to check whether pedestrians rejoin the same track after occlusion. The result sets `first_frame_identity` to `null`. |
| Independently check for missing renderings or incorrect codes when vehicles and pedestrians first reappear | `tools/occlusion_qa.py record` followed by `tools/occlusion_qa.py audit RUN` | During capture, cast physics rays from the instance camera positions in the same world frame. The audit checks tracks and geometric evidence for the first frame. Missing evidence causes an immediate failure. |

Both occlusion audit modes target the Town10HD moving-ego baseline. They assume six fisheye and instance camera pairs, HSS, multiple crossing pedestrians and at least 400 consecutive frames at 20 Hz. Traffic may never produce a qualifying full occlusion. Without a qualifying event, the occlusion audit fails. You can still run the routine integrity check independently. Physics rays must be sampled before the world advances. Archived images and point clouds cannot provide equivalent evidence.

### Reproduce the routine run

Run the commands from the repository root. Both runs use the same configuration file and the same set of free ports. Wait for the first run to exit before starting the second.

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

The final command optionally analyzes natural occlusions and writes `occlusion_acceptance.json`. This file records visibility for each camera and the frame intervals classified as occluded.

### Reproduce the run with probes

```sh
"$py" tools/occlusion_qa.py record --config "$cfg" --output-root "$out/qa" --port 3690
"$py" tools/verify_recording.py "$out"/qa/record_* --config "$cfg"
"$py" tools/occlusion_qa.py audit "$out"/qa/record_* --expected-frames 480
```

`record` starts a dedicated local CARLA server and shuts it down afterward. By default, it uses the corrected rendering settings and selects all instance cameras on `ego_vehicle` to observe the other named vehicles and all crossing pedestrians. Repeat `--visibility-probes CAMERA TARGET ...` to select a subset. The full first-frame check still requires both vehicle and pedestrian events.

[QualityRecorder](../tools/quality/capture.py) uses the recording session's `on_sample` hook to write `visibility_rays.jsonl` after the corresponding sensor writes succeed and before the index is committed. Each frame records the camera position, world ID, blueprint, target and ray hits. Targets outside the field of view or more than 65 m from the camera have empty hit lists. The probes leave controllers, traffic participants and rendering parameters unchanged.

Offline verification uses [trajectory](../tools/quality/trajectory.py) and [reappearance](../tools/quality/reappearance.py). Runs with probes also produce `reappearance_frames.csv` and `reappearance.json`, recording physical occlusion, the first visible outline, the first frame with geometrically confirmed visibility, matching instance pixels and in-box HSS point counts per camera. The audit binds world IDs to pixel instance codes separately for each run. The first outline pixel may appear before the geometric sample points become visible. HSS may also temporarily miss the target. The audit reports both observations separately.

After the run with probes passes, you can swap instance codes within the same class in the first frame of reappearance and shift one HSS timestamp by 50 ms in temporary copies. The script checks that the audit identifies both frames with incorrect codes and the clock discrepancy. It also verifies the original file hashes and writes `negative_controls.json`.

```sh
"$py" tests/check_reappearance_faults.py "$out"/qa/record_*
```

## Town10HD regression results from live recordings

Recordings and audit outputs are stored locally in `raw_data/audits/occlusion_quality_20261218/`. Both runs used the CARLA 1.0 client and server and recorded for 24 seconds at 20 Hz. Each run fully decoded 2,880 fisheye RGB images, 2,880 instance images and 480 HSS frames. No frames were missing, duplicated, out of order or mismatched. The maximum offset from the world clock was 0 seconds for sensors, vehicles, pedestrians and traffic light states. The ego vehicle traveled 52.17 m and the moving background vehicles traveled 89.26 m and 124.83 m respectively. All four pedestrians reached the opposite side with continuous tracks.

The routine run `record_2026_1220_1638` covered world frames 6911–7390. Its manifest contained no probe fields and its directory contained no ray files. The routine integrity check passed. The strict audit declined to issue a first-frame verdict because ray evidence was missing. The optional track analysis confirmed three camera-specific occlusion events involving two pedestrians.

| Pedestrian | Camera | Natural occlusion interval | Occluded frames | Frames with matching images, tracks and HSS before and after occlusion |
| --- | --- | --- | ---: | --- |
| `return_02` | Front left | 7036–7127 | 92 | 7034 → 7128 |
| `return_02` | Front | 7050–7101 | 52 | 7042 → 7127 |
| `crossing_01` | Front left | 6948–6994 | 47 | 6944 → 6998 |

Joint visibility requires HSS returns inside the target box. Visibility intervals may differ by camera even when sensors are synchronized frame by frame. Interpret event counts separately. The routine run identifies events from pedestrian tracks and sensor observations. The run with probes uses independent physics rays for both vehicles and pedestrians.

The run with probes `record_2026_1220_1650` covered world frames 7480–7959. Six cameras and eight targets yielded 23,040 per-frame records, including empty records for targets outside the field of view. All eight targets were mapped to instance codes. In all three complete events, the first frame with geometrically confirmed visibility matched the instance locked before occlusion. There were no missing renderings or incorrect codes.

| Target and camera | World ID / original instance code | Fully occluded frames | First visible outline | First frame with geometric confirmation | First-frame matching pixels / hit pixels | In-box HSS points |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Pedestrian `return_02`, front | 75 / 2241 | 52 | 7671 | 7673 | 243 / 5 | 0 |
| Pedestrian `return_02`, front left | 75 / 2241 | 92 | 7697 | 7697 | 176 / 8 | 78 |
| Parked vehicle `parked_target`, front left | 53 / 1931 | 62 | 7698 | 7703 | 4,533 / 2 | 412 |

The HSS point cloud for frame 7673 contained 80,935 points, with none inside the pedestrian box. The frame passed the file, timing and decoding checks. Physics rays and camera pixels with the original instance code confirmed identity on the first frame.

In copies of the files, we swapped parked vehicle code 1931 with same-class code 1708 in frame 7703 and pedestrian code 2241 with 2227 in frame 7673. The audit identified both incorrect codes. We also shifted the HSS timestamp in frame 7703 by 50 ms. The per-stream timing check rejected the run. The hashes of all three original files remained unchanged.

Both runs used the same YAML and identical Epic rendering settings. After alignment by relative frame index within each run, the maximum difference in XYZ coordinates for five named vehicles and four pedestrians was 0 m. Matching 15 traffic lights by OpenDRIVE ID showed that all 7,200 states agreed, with 15 phase changes per run. Comparing the routine run with the [traffic flow recording](TRAFFIC_FLOW.md) made before the workflows were separated also yielded identical trajectories and traffic light states.

We also compared 480 pairs of HSS files and 2,880 pairs of instance images across six cameras. All HSS files matched byte for byte. Across the full instance images, 1.89% of pixels differed in class or instance code. Of these differences, 89.84% involved vegetation. We extracted 11,520 pairs of binary masks using the pedestrian codes bound independently in each run. Only two pairs differed, both for `crossing_01` in the front view, at frames 7143 / 7712 and 7149 / 7718. Each pair differed by one pixel at the pedestrian–road boundary. The pedestrian instance code remained 2195 in both frames. Neither difference occurred on the first frame of reappearance. This regression confirmed timing and identity continuity. Pixel-perfect reproducibility across renders is not guaranteed. See the local `report.json` and `masks.json` for details.

## Migrate legacy requests

- Remove the old `occlusion` section from new or resubmitted YAML files. The general command and `RecorderOptions` no longer accept probe parameters. In old commands that specify cameras explicitly, replace `data_recorder.py` with `tools/occlusion_qa.py record` and keep `--visibility-probes` as needed. The existing `tools/town10hd_batch.py --reappearance` option now uses this entry point.
- Leave existing archives intact. Recordings whose original YAML includes probes and published S2 batches can still be read using their original hashes. To resume an unfinished plan that includes the old field, preserve the old directory, remove the field from undelivered requests and create a separate queue. Run the dedicated command separately for jobs that need rays.
- Routine verification still checks the integrity of any declared probe evidence. A routine run without this evidence receives no passing verdict for geometric visibility.
