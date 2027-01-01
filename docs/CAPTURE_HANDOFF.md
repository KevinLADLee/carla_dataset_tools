# Generate, rerun and verify a capture request

[Chinese version](CAPTURE_HANDOFF_CN.md)

## Routine use

From the [configured repository](../AGENTS.md), generate or edit a [Town12 request](../config/examples/capture.yaml) offline. The [capture skill](../.agents/skills/carla-dataset-capture/SKILL.md) separates generation, editing, execution and reruns. Match maps and blueprints on the receiving host.

```sh
mkdir -p raw_data
d=$(mktemp -d "$PWD/raw_data/handoff-XXXXXXXX")
.venv/bin/python tools/config_capture.py "$d/capture.yaml"
.venv/bin/python tools/config_validate.py "$d/capture.yaml"
.venv/bin/python tools/config_capture.py "$d/short.yaml" --from-config "$d/capture.yaml" --duration 5
.venv/bin/python tools/config_capture.py "$d/alternate.yaml" --from-config "$d/capture.yaml" --seed 17
```

- Use new output paths. Verify historical captures against archived YAML because the example comments have since changed. Untouched standalone YAML copies byte for byte. Editing or embedding external routes rewrites formatting and drops comments. The source stays intact.
- `--duration` takes simulation seconds spanning whole ticks. Set `--map`, `--weather`, total `--background` including fixed spawns and `--seed` (0–2147483647).

Reserve four consecutive ports. For an existing dedicated server, use `--host HOST` instead of `--launch-server` and set `--port`. The recorder reloads the world and owns the clock. Use a fresh root per run. Require exit 0 from both commands.

```sh
.venv/bin/python data_recorder.py --config "$d/capture.yaml" --port 3470 --launch-server --output-root "$d/first"
.venv/bin/python tools/verify_recording.py "$d/first"/record_* --config "$d/capture.yaml"
```

## Read the verification report

The [offline verifier](ARCHITECTURE.md) needs `core/` and `config/`. It reads the archive without changes. Its JSON report separates recorded `status` and `failure_reason` from current `passed` and `error`. Corruption fails even a completed capture. `verified_frame_groups` and `last_verified_frame` cover fully verified commits. A stream may count one more decoded observation in the failing group.

[Frame checks](RECORDING_READER.md) compare vehicles and named pedestrians with world labels (<1 mm) and mounted sensors with vehicle extrinsics (<5 mm). Rotation matrix errors must stay below 0.0001 per element. Without extrinsics, check time and finite poses. Static labels make the first vehicle count only a lower-bound check. [Sensor decoding](SENSOR_ACCEPTANCE.md)

## Test failure and retry

Only the test drops `ego_vehicle/rgb_front` callbacks from group 4 and shortens that wait. Expect exit 1 twice. Keep the failed directory and retry normally.

```sh
.venv/bin/python tests/inject_sensor_timeout.py --config "$d/capture.yaml" --port 3500 --launch-server --output-root "$d/a6"
.venv/bin/python tools/verify_recording.py "$d/a6"/record_* --config "$d/capture.yaml"
.venv/bin/python data_recorder.py --config "$d/capture.yaml" --port 3510 --launch-server --output-root "$d/retry"
.venv/bin/python tools/verify_recording.py "$d/retry"/record_* --config "$d/capture.yaml"
.venv/bin/python data_recorder.py --config "$d/alternate.yaml" --port 3530 --launch-server --output-root "$d/seed17"
.venv/bin/python tests/validate_traffic_seed.py "$d/first"/record_* "$d/retry"/record_* "$d/seed17"/record_*
```

For existing batches, verify only entries published in `batch_acceptance.json`. Serial by default, each worker decodes one take at a time. Reject duplicates, missing takes, YAML hash or frame range mismatches, incorrect sensor or batch totals. [Ray-based reappearance checks](TOWN10HD_CORRECTED_BATCH.md) run separately.

```sh
.venv/bin/python tools/verify_recording.py --batch BATCH_DIR --workers 3
```

## Handoff acceptance · 2026-12-16

[T3/T4](UPSTREAM_CAPTURE_PLAN.md#first-milestone-and-handoff) ran on Linux, RTX 4090, CARLA 1.0 client and server, dirty tree at `72b8cad`. Official MCP `carla-agentic-tools 0.6.0` passed server preflight. [Environment](#evidence-1) · [Commands, versions, exits and reports](#evidence-2)

| Case | Expected behavior and observed result |
| --- | --- |
| A1 [Generate](#evidence-3) | Offline, no server or recording directory. Town12, HardRainNight, 20 Hz × 10 s. At the time, input, example and output shared SHA-256 `4fdc4d64bb3a22a7bcfaa7a429ea13ece7eb58a9ed2486aa95707d27f5f94c6a`. |
| A2 [Record](#evidence-4) | CLI archived the exact YAML and replay log under a relative root. Spawned 1 ego vehicle and 5 background vehicles. Front RGB and roof LiDAR each decoded 200 synchronized frames, 132–331. |
| A3 [Rerun](#evidence-5) | Independent agent, fresh CLI, frames 129–328. All 25 checks matched including hash, scene, sensors and counts. Human handoff remains open. |
| A4 [Edit](#evidence-6) | Shortening the run to 5 s changed only `recording.frame_total` from 200 to 100. Both streams decoded frames 126–225. Original archives intact. A separate agent reproduced both YAML files byte for byte. |
| A5 Reject | [Offline](#evidence-7) typos and duplicate names produced field paths, duplicate keys line numbers. No recording. [TownMissing99](#evidence-8) exited 1 with no vehicles or observations. |
| A6 [Timeout](#evidence-9) | After 1 s, frames 99–101 readable, 102 excluded despite LiDAR on disk. [Retry](#evidence-10) passed 127–326 without changing the original. |

**Seeds.** A2, A3, A4 and the A6 fault predate the fix. [All five spawns differed](#evidence-11) because only Traffic Manager used 42. Background sampling now shares its default or explicit seed. `pedestrians.seed` stays independent. [Two 200-group runs](#evidence-12) had 0 m initial position error (≤1 cm required). Seed 17 changed them in frames 113–312. No guarantee covers pixels, later paths, absolute IDs or unseeded archives.

- [Five controls](#evidence-13) caught wrong YAML and missing or corrupt RGB and PLY at frame 133. [Town01_Opt world only, three frames](#evidence-14) · [243 unit tests](#evidence-16)
- [History](#evidence-15) covered 1–59 groups per take with hashes and versions. Of 52 short runs, 51 passed (15 types, 334 groups, 1,280 observations). `record_2026_1130_2300` retained a fisheye orientation mismatch at frame 4416053.
- [Town10HD](#evidence-17) took 4 min 19 s with three workers. Seeds 17, 73 and 131 yielded 2,400 groups each. Verified 93,600 observations in 7,200 groups (43,200 images each from fisheye and instance cameras, plus 7,200 HSS clouds). Matched 28,800 track rows for four pedestrians to world snapshots. Excluded preflight and interrupted takes.

## Local evidence

Relative to `raw_data/audits/handoff_20261216/` on the capture host. Git excludes these files.

- <a name="evidence-1"></a>Environment — `official_mcp.json`
- <a name="evidence-2"></a>Run log — `handoff.json`
- <a name="evidence-3"></a>A1 — `a1.log`
- <a name="evidence-4"></a>A2 — `a2/record_2026_1216_1225/`
- <a name="evidence-5"></a>A3 — `a3.compare.json`
- <a name="evidence-6"></a>A4 — `short.yaml`
- <a name="evidence-7"></a>A5 offline — `a5_offline.json`
- <a name="evidence-8"></a>A5 live — `a5.json`
- <a name="evidence-9"></a>A6 — `a6.json`
- <a name="evidence-10"></a>Retry — `retry.json`
- <a name="evidence-11"></a>Before fix — `before_seed.json`
- <a name="evidence-12"></a>Seeds — `seeds.json`
- <a name="evidence-13"></a>Controls — `a2_negative.json`
- <a name="evidence-14"></a>World — `world.json`
- <a name="evidence-15"></a>History — `history.json`
- <a name="evidence-16"></a>Tests — `unit_final.log`
- <a name="evidence-17"></a>Batch — `town10hd_final.json`
