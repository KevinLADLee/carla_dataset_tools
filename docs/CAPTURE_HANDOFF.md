# Generate, rerun and verify a capture from one YAML file

[Chinese version](CAPTURE_HANDOFF_CN.md)

## Acceptance criteria

The 2026-12-16 checks used [T3 and T4](UPSTREAM_CAPTURE_PLAN.md#first-milestone-and-handoff) and the [Town12 example](../config/examples/capture.yaml). Each run had exclusive use of a local CARLA 1.0 world. Retain the commands, exit codes, tool versions, input SHA-256, run manifest and frame-by-frame verification results.

| Case | Pass criteria |
| --- | --- |
| A1 · Generate only | Generate and validate a self-contained YAML offline without a server. Use Town12, HardRainNight, 5 background vehicles, front RGB and a roof-mounted rotating LiDAR. Record settings must specify 10 seconds at 20 Hz for 200 steps. Leave the server stopped and create no recording directory. |
| A2 · Capture | Run the standard CLI with the original A1 file. Spawn 1 ego vehicle and 5 background vehicles. Check the unchanged archived file, both versions, map, weather, 200 identical consecutive frame IDs per stream, clocks, poses, world labels and 400 decodable observations. The local simulator replay log must also be discoverable under a relative output root. |
| A3 · Rerun | Run the same file in a separate CLI process and use a different directory. Compare the configuration hash, map, weather, sensor parameters, actual vehicle counts and complete groups. Absolute frame IDs and pixels may differ. Identify who performed the rerun. |
| A4 · Change one setting | Save a separate 5-second version. Only `recording.frame_total` may change after parsing, from 200 to 100. Capture and decode 100 groups. Leave the original and its archive intact. |
| A5 · Invalid input | Report the field path offline for misspelled fields and duplicate sensor names. Identify the line of each duplicate YAML key while allowing valid template inheritance. For a missing map, the live run must report the map name and failure status, with zero vehicles and observations. All failures must exit with a nonzero code. |
| A6 · Interrupt and retry | Use only the test entry point to suppress front camera callbacks from the fourth frame onward. Require a nonzero exit, the sensor name and the last successful frame. Only the first three groups should be readable. Retry the original configuration successfully in a new directory and keep the old directory verifiable. |

Negative controls require the frame verifier to return a nonzero exit code for a mismatched YAML file, missing files, or corrupt images or point clouds. Report success only after verifying all the data. Fault injection leaves production settings and normal rendering timeouts unchanged.

Verify existing Town10HD batches against the manifest too. Select only segments published in `batch_acceptance.json`. Check the configuration hash, first and last frames, frame count and decoded count per blueprint for each segment, then check batch totals. The three segments with seeds 17, 73 and 131 must total 7,200 groups and 93,600 observations. Exclude preliminary and interrupted attempts. Duplicate references, missing segments, mismatched configurations or incorrect totals must cause a nonzero exit.

## Background vehicle sampling discrepancy

All 25 comparisons of the A2 and A3 requests and results matched, but the first-frame spawn positions differed for all 5 background vehicles. When `recording.seed` was absent, Traffic Manager used 42 while the background sampler used Python's unseeded global random generator.

The additional check requires both defaults to be 42, gives explicit seeds precedence and keeps `pedestrians.seed` independent. Repeat the same Town12 YAML twice on the same 1.0 release. Compare the sets of five starting positions in the first-frame world labels within 1 cm. A control run with a different seed must produce a different sample. Do not claim that historical captures used a fixed default when the background seed was never recorded.

## Routine use

Work from the repository root. See [AGENTS.md](../AGENTS.md) for the environment and map setup. Configuration generation and validation use only local files. The [project skill](../.agents/skills/carla-dataset-capture/SKILL.md) distinguishes generation, editing, execution and reruns. Operators can also run these commands directly.

```sh
mkdir -p raw_data
d=$(mktemp -d "$PWD/raw_data/handoff-XXXXXXXX")
.venv/bin/python tools/config_capture.py "$d/capture.yaml"
.venv/bin/python tools/config_validate.py "$d/capture.yaml"
.venv/bin/python tools/config_capture.py "$d/short.yaml" --from-config "$d/capture.yaml" --duration 5
.venv/bin/python tools/config_capture.py "$d/alternate.yaml" --from-config "$d/capture.yaml" --seed 17
```

`--duration` specifies simulated seconds and must give a whole number of world ticks. Use `--map` for the map, `--weather` for the preset and `--background` for total background vehicles, including fixed spawns. `--seed` accepts 0 through 2147483647. An unchanged self-contained input is copied byte for byte. Edits or external route references cause the generator to serialize the YAML again and embed the route, losing the original comments and formatting. Use a new output path. The source remains unchanged. For a handoff between machines, check that the destination has the same map packs and available blueprints.

These commands start a dedicated local server. Choose four consecutive free ports and a fresh output root for each rerun. To reuse a dedicated server, supply `--host` and `--port` and omit `--launch-server`. The recorder reloads the world and must be the only client advancing it during capture.

```sh
.venv/bin/python data_recorder.py --config "$d/capture.yaml" --port 3470 --launch-server --output-root "$d/first"
.venv/bin/python tools/verify_recording.py "$d/first"/record_* --config "$d/capture.yaml"
```

Both capture and verification should exit with code 0. The read-only verifier emits JSON. Manifest fields `status` and `failure_reason` describe the original run. Fields `passed` and `error` describe the current verification. A completed run can fail verification after file corruption. For interrupted runs, `verified_frame_groups` and `last_verified_frame` cover only committed groups that passed verification. Each stream counts successfully decoded files or rows, so streams decoded before a failure in the current group may have one extra observation. The [general verifier](ARCHITECTURE.md) uses `core/` and `config/` and can run independently of the capture server and test directory.

Coordinate checks compare vehicle poses with world labels, mounted sensors with the vehicle body when relative extrinsics exist, and named pedestrian tracks with world labels. Vehicle and walker position errors must be below 1 mm. Sensor mount position errors must be below 5 mm. Rotation matrix entries must agree within 0.0001. The first-frame vehicle label count checks a lower bound on the number spawned. Static map vehicles may also carry vehicle labels, so the count alone cannot identify individual moving background vehicles. For poses without relative extrinsics, the verifier still checks clocks and finite values. See the [reader interface](RECORDING_READER.md) and [sensor acceptance criteria](SENSOR_ACCEPTANCE.md) for path, index, clock and per-frame format checks.

## Errors, retries and batches

The test entry point below suppresses `ego_vehicle/rgb_front` from the fourth sampled group onward and shortens only that sensor's timeout on the affected frame. The first two commands should exit with code 1. Retry with a new normal capture and keep the original directory.

```sh
.venv/bin/python tests/inject_sensor_timeout.py --config "$d/capture.yaml" --port 3500 --launch-server --output-root "$d/a6"
.venv/bin/python tools/verify_recording.py "$d/a6"/record_* --config "$d/capture.yaml"
.venv/bin/python data_recorder.py --config "$d/capture.yaml" --port 3510 --launch-server --output-root "$d/retry"
.venv/bin/python tools/verify_recording.py "$d/retry"/record_* --config "$d/capture.yaml"
.venv/bin/python data_recorder.py --config "$d/alternate.yaml" --port 3530 --launch-server --output-root "$d/seed17"
.venv/bin/python tests/validate_traffic_seed.py "$d/first"/record_* "$d/retry"/record_* "$d/seed17"/record_*
```

To check an existing published Town10HD batch, run `.venv/bin/python tools/verify_recording.py --batch BATCH_DIR --workers 3`. Each child process handles one segment at a time. The default mode is serial. This command verifies raw data and batch records. The [dedicated acceptance tool](TOWN10HD_CORRECTED_BATCH.md) uses physical rays to check the first visible frame after occlusion.

## Results from 2026-12-16

The test used Linux, an RTX 4090 and CARLA client and server version 1.0. The official MCP server `carla-agentic-tools 0.6.0` discovered and read `run-carla-ue58-server` over local stdio. The prerequisite check returned 0. [Environment evidence](#evidence-1) · [Capture commands, exit codes and final verification](#evidence-2)

Development took place on top of `72b8cad`. The manifest recorded `tool_worktree_dirty=true`. A2, A3, A4 and the failed A6 attempt predated the seed fix. The retry and subsequent seed comparisons used the corrected code. Evidence paths below refer to local ignored directories. Raw data stays outside Git.

| Operation | Observed result |
| --- | --- |
| A1 · Generate | Generation ran without a server and created no recording directory. The input, template and output shared SHA-256 `4fdc4d64bb3a22a7bcfaa7a429ea13ece7eb58a9ed2486aa95707d27f5f94c6a`. [Validation log](#evidence-3) |
| A2 · Capture | Frames 132–331 contained 1 ego vehicle, 5 background vehicles and 200 observations each for RGB and LiDAR. The simulator replay log was present under the relative output root. [Recording](#evidence-4) |
| A3 · Independent run | An independent agent ran the CLI from a terminal in a new session, capturing frames 129–328. All 25 checks passed, including configuration hash, settings and actual vehicle counts. A manual handoff remains pending. [Comparison](#evidence-5) |
| A4 · Duration only | Only the total tick count changed to 100 after parsing. Frames 126–225 were complete, with 100 observations per stream. A second agent generated both files using the skill. Each matched the corresponding input byte for byte. [5-second YAML](#evidence-6) |
| A5 · Failure cases | The validator and recorder CLI rejected typos, duplicate names and duplicate keys before creating recording directories. The missing map `TownMissing99` caused exit code 1 and status `failed`. No vehicles spawned and no sensor data was captured. [Offline errors](#evidence-7) · [Live error](#evidence-8) |
| A6 · Interrupt and retry | The test dropped the RGB callback at frame 102 and timed out after 1 second. Frames 99–101 were readable. The reader rejected the incomplete group at 102 even though its LiDAR file was on disk. Retrying in a new directory with the same configuration completed frames 127–326. The old directory remained readable. [Partial recording](#evidence-9) · [Retry](#evidence-10) |

Both runs with the corrected default seed produced 200 groups. The maximum matching error between the two sets of five initial vehicle positions was 0 m. Changing only the seed to 17 yielded a different distribution over another 200 groups, frames 113–312. This test covers the initial sample. It does not require identical pixels or subsequent trajectories. [Original discrepancy](#evidence-11) · [Three-way position comparison](#evidence-12)

In independent copies, we substituted the input YAML and removed or corrupted the RGB and PLY files at frame 133. All five negative controls were detected. [Results](#evidence-13) · [Three Town01_Opt frames without capture actors](#evidence-14)

The historical review covered 52 local runs with a configuration hash, version information and 1–59 complete frame groups. Of these, 51 passed across 15 sensor types, 334 groups and 1,280 observations. In `record_2026_1130_2300`, the fisheye orientation at frame 4416053 disagreed with the recorded optical extrinsics. Verification failed and the original files were retained. [Historical verification](#evidence-15) · [Unit tests](#evidence-16)

Rechecking the existing Town10HD batch with corrected rendering took 4 minutes 19 seconds using 3 decoder processes. Seeds 17, 73 and 131 each covered 2,400 frame groups. The verifier decoded 43,200 fisheye images, 43,200 instance images and 7,200 HSS point clouds. It checked the names, IDs, clocks and poses of four pedestrians in every frame. All 28,800 track records matched world snapshots. Preliminary and interrupted attempts were excluded. This offline review left the original recordings in place. [Batch report](#evidence-17)

All 243 unit tests and the project skill format check passed. All capture servers shut down.

## Local evidence

Paths are relative to the repository root on the capture machine. Git excludes recordings and generated reports.

- <a name="evidence-1"></a>Environment evidence — `raw_data/audits/handoff_20261216/official_mcp.json`
- <a name="evidence-2"></a>Capture commands, exit codes and final verification — `raw_data/audits/handoff_20261216/handoff.json`
- <a name="evidence-3"></a>Validation log — `raw_data/audits/handoff_20261216/a1.log`
- <a name="evidence-4"></a>Recording — `raw_data/audits/handoff_20261216/a2/record_2026_1216_1225/`
- <a name="evidence-5"></a>Comparison — `raw_data/audits/handoff_20261216/a3.compare.json`
- <a name="evidence-6"></a>5-second YAML — `raw_data/audits/handoff_20261216/short.yaml`
- <a name="evidence-7"></a>Offline errors — `raw_data/audits/handoff_20261216/a5_offline.json`
- <a name="evidence-8"></a>Live error — `raw_data/audits/handoff_20261216/a5.json`
- <a name="evidence-9"></a>Partial recording — `raw_data/audits/handoff_20261216/a6.json`
- <a name="evidence-10"></a>Retry — `raw_data/audits/handoff_20261216/retry.json`
- <a name="evidence-11"></a>Original discrepancy — `raw_data/audits/handoff_20261216/before_seed.json`
- <a name="evidence-12"></a>Three-way position comparison — `raw_data/audits/handoff_20261216/seeds.json`
- <a name="evidence-13"></a>Results — `raw_data/audits/handoff_20261216/a2_negative.json`
- <a name="evidence-14"></a>Three Town01_Opt frames without capture actors — `raw_data/audits/handoff_20261216/world.json`
- <a name="evidence-15"></a>Historical verification — `raw_data/audits/handoff_20261216/history.json`
- <a name="evidence-16"></a>Unit tests — `raw_data/audits/handoff_20261216/unit_final.log`
- <a name="evidence-17"></a>Batch report — `raw_data/audits/handoff_20261216/town10hd_final.json`
