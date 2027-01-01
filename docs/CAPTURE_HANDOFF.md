# Generate, rerun and verify a capture request

[Chinese version](CAPTURE_HANDOFF_CN.md)

## Routine use

After [setup](USER_GUIDE.md#installation), run from the repository root. The [scene script](examples/scene.sh) uses ports 3470–3473 to record the [Town12 example](../config/examples/capture.yaml) and verify all 200 frame groups. It prints a fresh recording path under `raw_data/`.

```sh
bash docs/examples/scene.sh config/examples/capture.yaml
```

**Customize offline.** Generate a five-second version and check it before recording. Use a new filename on each run. The generator refuses to overwrite files.

```sh
uv run tools/config_capture.py raw_data/short.yaml --duration 5
uv run tools/config_validate.py raw_data/short.yaml
```

To record it, run `bash docs/examples/scene.sh raw_data/short.yaml`. For an existing dedicated server, [use the recorder directly](USER_GUIDE.md#record-a-scene). It reloads the world and owns the clock. Match maps and blueprints on the receiving host. [Capture skill](../.agents/skills/carla-dataset-capture/SKILL.md)

- Use `--from-config` to copy your own YAML. Unchanged standalone files keep their exact bytes. Editing or embedding routes drops comments in the copy. Verify older recordings against the archived YAML.
- `--duration` takes simulation seconds spanning whole ticks. Set `--map`, `--weather`, total `--background` including fixed spawns and `--seed` (0–2147483647).

## Read the verification report

The [offline verifier](ARCHITECTURE.md) needs `core/` and `config/`. It reads the archive without changes. Its JSON report separates recorded `status` and `failure_reason` from current `passed` and `error`. Corruption fails even a completed capture. `verified_frame_groups` and `last_verified_frame` cover fully verified commits. A stream may count one more decoded observation in the failing group.

[Frame checks](RECORDING_READER.md) compare vehicles and named pedestrians with world labels (<1 mm) and mounted sensors with vehicle extrinsics (<5 mm). Rotation matrix errors must stay below 0.0001 per element. Without extrinsics, check time and finite poses. Static labels make the first vehicle count only a lower-bound check. [Sensor decoding](SENSOR_ACCEPTANCE.md)

## Test failure and retry

Use the [retry example](examples/retry.sh) to capture a baseline, drop `ego_vehicle/rgb_front` callbacks from group 4, retry normally and compare seed 17. Each run uses four ports starting at 3470, 3500, 3510 or 3530 in turn.

```sh
bash docs/examples/retry.sh
```

Only the injected run and its verification should exit 1. Check `fault.json` for three verified groups. All other steps must exit 0. The original and failed takes stay in the printed directory.

For existing batches, verify only entries published in `batch_acceptance.json`. Serial by default, each worker decodes one take at a time. Reject duplicates, missing takes, YAML hash or frame range mismatches, incorrect sensor or batch totals. [Ray-based reappearance checks](TOWN10HD_CORRECTED_BATCH.md) run separately.

The [batch demo](S2_BATCH.md#run-and-resume) prints a verification command with the exact directory. Use `--workers 3` for three parallel decoders.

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
