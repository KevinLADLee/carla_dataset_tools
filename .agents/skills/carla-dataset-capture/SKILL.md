---
name: carla-dataset-capture
description: Create or edit CARLA 1.0 capture YAML, record or rerun single jobs and batches, or verify raw recordings offline.
---

# CARLA 1.0 dataset capture

Run from the repository root in the [project environment](../../../AGENTS.md#local-environment). Ask only if requirements conflict.

## Choose a task

- **Generate or edit only.** Write and validate YAML offline. Return settings, retained defaults and run command. Leave servers and recordings untouched.
- **Record.** Use supplied or generated YAML. Check that only requested settings changed after resolution. Keep originals and failed attempts.
- **Repeat.** Prefer `capture.resolved.yaml` for frozen routes, otherwise `capture.yaml`. Apply any manifest override `config_overrides["recording.map"]` to a copy. Explain hash changes.
- **[Verify offline](#offline-verification).** Use only trusted local paths the user specified or this task created. Never guess by recency.

## Configure offline

Use new paths. Validate exact inputs.

```sh
.venv/bin/python tools/config_capture.py capture.yaml
.venv/bin/python tools/config_validate.py capture.yaml
.venv/bin/python tools/config_capture.py short.yaml --from-config capture.yaml --duration 5
.venv/bin/python tools/config_validate.py short.yaml
```

[Defaults](../../../config/examples/capture.yaml) · Town12, HardRainNight, Model 3, five background cars, 10 s at 20 Hz. Front RGB (2, 0, 1.5) m, 800 × 600, 90°. Roof LiDAR (0, 0, 2.5) m, 32 channels, 50 m, 320,000 points/s, 20 Hz.

- `--map`, `--weather` and `--seed` set `recording` fields. Check maps at capture. For sampling and control, `other_vehicles.seed` and `pedestrians.seed` each override `recording.seed` (default 42).
- `--background` includes fixed cars. [Population](../../../config/examples/town10hd_population.yaml) `count` adds random actors to `spawn_points` or `crossings`. Sample map-wide or within `radius_m` of actor 0. Check `background_traffic`, `pedestrians` and tracks. Legacy traffic and maps without sidewalks may vary.
- Require integer `frame_total = duration / fixed_delta_seconds` (10 simulated seconds ÷ 0.05 = 200 ticks). Save `ceil(frame_total / frame_step)` groups.
- Edit `actors[].sensors[]` in a profile copy, e.g. [six fisheyes and HSS](../../../config/profiles/pedestrian_occlusion.yaml). Preserve models and lens parameters. Check substeps, `sensor_tick` and LiDAR rotation.

## Live capture

Check prerequisites with CARLA MCP.

```text
list_skills(group="ue58")
read_skill(name="run-carla-ue58-server")
check_prerequisites(name="run-carla-ue58-server")
```

Without MCP, follow the bundled skill.

```sh
(
  export CARLA_PACKAGE_ROOT="$CARLA_ROOT"
  cd "$CARLA_ROOT/Skills/ue58/run-carla-ue58-server" || exit 1
  cat SKILL.md
  bash scripts/check_env.sh && bash scripts/run_server.sh detect
)
```

Enable GPU rendering. The recorder reloads the world. Only it may tick or spawn actors.

- Local `--launch-server` starts, version-checks and stops a server on four consecutive free ports (3470–3473).
- Reuse only user-designated dedicated servers. Replace launch and port flags with `--host HOST --port PORT`. External serial Traffic Manager (TM) uses 8000.

```sh
mkdir -p raw_data
out=$(mktemp -d "$PWD/raw_data/capture-XXXXXXXX")
.venv/bin/python data_recorder.py --config capture.yaml --output-root "$out" --port 3470 --launch-server
```

## Run a batch

Submit standalone YAML in order ([two attempts](../../../docs/S2_BATCH.md) by default). Check status before resuming in place with frozen inputs and `--wait-lock`.

```sh
.venv/bin/python tools/capture_batch.py raw_data/queue01 first.yaml second.yaml --port 3650 --launch-server
.venv/bin/python tools/capture_batch.py raw_data/queue01 --status
.venv/bin/python tools/capture_batch.py raw_data/queue01 --wait-lock 180
.venv/bin/python tools/verify_recording.py raw_data/queue01 --batch
```

[Parallel instances](../../../docs/S2_PARALLEL.md) need separate user directories and disjoint four-port ranges (TM = RPC + 3). For existing servers use `--ports 3670 3680 --start-interval 4` without launch. Check instance, world ID and source hashes by full job path.

## Offline verification

Keep exit codes. Find the take via `Recording manifest`. Glob exactly one take. `--config` checks original `capture.yaml` bytes. Batches including Town10HD use `--batch` instead.

```sh
.venv/bin/python tools/verify_recording.py "$out"/record_* --config capture.yaml
```

- **Success.** New runs need exit 0 from capture and verification. Require `status=complete` and `passed=true` per take. Require batch success. Check plan and attempts. Deliver only `batch_acceptance.json` selections. Report YAML path, command, SHA-256, map, weather, vehicle counts, observations per stream, verified groups and directory.
- **Failure.** Report startup or validation errors without a manifest. Otherwise give `failure_reason`, `error`, `last_complete_frame`, `last_verified_frame` and readable path. [Inspect committed data](../../../docs/S1_CAPTURE.md). Retry standalone captures in fresh directories.
