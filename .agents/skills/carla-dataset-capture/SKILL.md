---
name: carla-dataset-capture
description: Generate or edit CARLA 1.0 Dataset Tools capture YAML, run or repeat single and batch captures, and verify existing raw recordings offline.
---

# CARLA 1.0 dataset capture

Run commands from the repository root containing `data_recorder.py`. Use `.venv/bin/python` and the matching CARLA 1.0 release. See [environment setup](../../../AGENTS.md#local-environment).

## Choose the requested operation

- **Generate or edit only.** Write a new YAML file, validate it offline and return a summary and a ready-to-run command. Leave the server, map and recordings untouched.
- **Record or repeat.** Use the supplied file directly. Generate one first if needed. For a repeat, prefer the archived `capture.resolved.yaml`, which freezes external routes. Otherwise use `capture.yaml`. If a profile used a map override, check `config_overrides` in the manifest, write the effective map into a new file and explain the change in the configuration hash.
- **Change one setting and record again.** To change only the duration to five seconds, use `--from-config` and `--duration 5`. Compare the resolved settings before running the new file. Keep the original file and any failed attempts.
- **Verify existing data.** Go directly to [offline verification](#offline-verification). Use only the directory specified by the user or created for this request. Never infer the target from modification times.

## Generate and validate a request

Choose unused output paths. The generator refuses to overwrite existing files.

```sh
.venv/bin/python tools/config_capture.py capture.yaml
.venv/bin/python tools/config_validate.py capture.yaml
.venv/bin/python tools/config_capture.py short.yaml --from-config capture.yaml --duration 5
.venv/bin/python tools/config_validate.py short.yaml
```

The [default template](../../../config/examples/capture.yaml) records 10 seconds at 20 Hz in Town12 with HardRainNight weather, one Tesla Model 3 and five background vehicles. Its front RGB camera is at (2, 0, 1.5) m with an 800 × 600 image and 90° field of view. The roof LiDAR is at (0, 0, 2.5) m with 32 channels, 50 m range, 320,000 points per second and 20 Hz rotation. Apply the user's changes and state which defaults remain.

- **Map and weather.** `--map` and `--weather` set `recording.map` and `recording.weather`. Use a map name available on the target server.
- **Traffic.** `--background` sets the total, including fixed vehicles in `other_vehicles.spawn_points`. The remainder goes into `other_vehicles.count`. In the [population example](../../../config/examples/town10hd_population.yaml), each `count` adds random actors to the fixed `spawn_points` or `crossings`. The optional `radius_m` limits random spawns around the first configured actor. Omitting it allows map-wide sampling. Check `background_traffic`, `pedestrians` and per-frame tracks. Random navigation sampling on maps without sidewalks may vary between runs.
- **Seeds.** `--seed` writes `recording.seed`. The effective default is 42. Check for `other_vehicles.seed` and `pedestrians.seed`, which override the seed for vehicle sampling and Traffic Manager, or pedestrian sampling and controllers, respectively. Older runs without a fixed background seed may produce different traffic.
- **Timing.** Divide the duration by `world_settings.fixed_delta_seconds` to obtain an integer `recording.frame_total`. At 0.05 s per tick, 10 s requires 200 ticks. Saving every `recording.frame_step` ticks produces `ceil(frame_total / frame_step)` frame groups. Simulation time is independent of rendering time.
- **Sensors.** Copy a suitable profile from `config/profiles/`, such as [pedestrian_occlusion.yaml](../../../config/profiles/pedestrian_occlusion.yaml) for six fisheyes and HSS. Edit `actors[].sensors[]` in the copy and keep the relevant lens parameters. When changing rates, check physics substeps, `sensor_tick` and LiDAR rotation frequency. Run `tools/config_validate.py` on the final YAML. Ask for clarification only when requirements conflict. Never silently round the duration or substitute a sensor model.

## Run a capture

1. Validate the exact file offline. With the official CARLA MCP server, call `list_skills(group="ue58")`, `read_skill(name="run-carla-ue58-server")` and `check_prerequisites(name="run-carla-ue58-server")`. If the server is unavailable, follow `$CARLA_ROOT/Skills/ue58/run-carla-ue58-server/SKILL.md`. Export `CARLA_PACKAGE_ROOT="$CARLA_ROOT"` and run `bash scripts/check_env.sh` and `bash scripts/run_server.sh detect` from that skill directory. Check the packaged server prerequisites and keep GPU rendering enabled.
2. Reuse a dedicated server only when the user has identified it for this capture. Pass `--host HOST --port PORT` and omit `--launch-server`. The recorder reloads the world and uses Traffic Manager port 8000 for a single external server. Never reload an unidentified server.
3. For local capture, select four consecutive free ports. The example uses 3470–3473. The recorder starts the server, checks its version and shuts it down. Only the recorder may advance the world clock. Keep other scripts that spawn actors or sensors or tick the world off this server.

```sh
mkdir -p raw_data
out=$(mktemp -d "$PWD/raw_data/capture-XXXXXXXX")
.venv/bin/python data_recorder.py --config capture.yaml --output-root "$out" --port 3470 --launch-server
```

## Run a batch

Submit self-contained YAML files in the requested order. The example starts a local server for each attempt. To reuse a dedicated server, replace `--launch-server` and the example port with `--host HOST --port PORT`. Check `--status` before resuming an existing batch. Use its original directory and leave the frozen configurations unchanged.

```sh
.venv/bin/python tools/capture_batch.py raw_data/queue01 first.yaml second.yaml --port 3650 --launch-server
.venv/bin/python tools/capture_batch.py raw_data/queue01 --status
.venv/bin/python tools/capture_batch.py raw_data/queue01 --wait-lock 180
.venv/bin/python tools/verify_recording.py raw_data/queue01 --batch
```

Check the plan, attempt counts, complete frame groups and decoded observations. Deliver only the recordings listed in `batch_acceptance.json`. Retain failed attempts for diagnosis. The default is two attempts per job. See [batch settings and retry limits](../../../docs/S2_BATCH.md).

For parallel capture on one host, give each instance its own user directory and four consecutive ports. The port ranges must be disjoint. For two existing dedicated servers, use `--ports 3670 3680 --start-interval 4` and omit `--launch-server`. Each Traffic Manager uses its instance's RPC port plus three. Verify the instance, world ID and source hashes for each segment. Use full job paths to distinguish identical segment names. To resume, supply the original batch directory and wait for active recorders to release their locks. See [parallel capture and capacity](../../../docs/S2_PARALLEL.md).

## Offline verification

Keep the recorder exit code. Locate the exact directory in the `Recording manifest` log entry. The dedicated output root above should contain exactly one recording. Verify only trusted local data.

```sh
.venv/bin/python tools/verify_recording.py "$out"/record_* --config capture.yaml
```

For a published Town10HD batch, run `.venv/bin/python tools/verify_recording.py --batch BATCH_DIR`. It selects and checks each accepted segment from `batch_acceptance.json`. Avoid applying one `--config` to a batch of different requests.

- **Success.** For a new capture, require both capture and verification to exit with code 0. A single recording must report `status=complete` and `passed=true`. A batch must report `passed=true` overall and each segment must be complete and pass verification. Report the YAML path, command, configuration SHA-256, map, weather, vehicle counts, actual observations per stream, verified frame groups and output directory.
- **Failure or partial capture.** Report `failure_reason`, `error`, `last_complete_frame`, `last_verified_frame` and the readable directory. If there is no manifest, report the validation or startup error. After an interruption, follow the [recovery instructions](../../../docs/S1_CAPTURE.md) to inspect the committed portion. Retry a standalone capture in a fresh output root.
