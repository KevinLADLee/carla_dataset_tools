# Generate traffic by count

[Chinese version](TRAFFIC_POPULATION_CN.md)

## Routine configuration

Add these top-level entries to [capture YAML](../config/examples/town10hd_population.yaml). Reject invalid values and duplicate names before launch.

```yaml
other_vehicles: {count: 8, radius_m: 85, seed: 17}
pedestrians: {count: 12, radius_m: 70, seed: 73}
```

| Field | Rule |
| --- | --- |
| `count` | Extra random actors, integer ≥0. Two `spawn_points` plus `count: 8` gives 10 vehicles. Add fixed walkers similarly. `count: 0` alone starts no controllers. |
| `radius_m` | Optional positive horizontal radius from configured `actors[0]` spawn (index or pose). Limits random starts only. Omit for the full map. |
| `seed` | Integers 0–2147483647 independently default to `recording.seed` (42). `tools/config_capture.py --seed` changes only this fallback. Seeds select starts and blueprints, plus Traffic Manager or walker goals and crossings. |
| `pedestrians.cross_factor` | Probability 0–1, default 0.2. Paths constrain crossings. Use [fixed routes](TRAFFIC_FLOW.md) for specific endpoints. |

- Sample free map points and vehicle blueprints including two-wheelers. Use the server's Traffic Manager port. Retry collisions on remaining points. Never move fixed spawns.
- Check ground on seeded OpenDRIVE sidewalks. `sampling` reports `sidewalk` or fallback `navigation`, which may vary between runs. `controller.ai.walker` uses blueprint speed. Random walkers retarget near arrival and keep `arrived` at 0. Fixed walkers stop.
- Only the recorder ticks. Bound attempts, stay in range, reject shortfalls and clean up actors and controllers.

## Verify and repeat

In `dataset_info.json` check `background_vehicles` requested/spawned counts and `background_traffic.actors` IDs, models, spawn indices and right-handed positions. `pedestrians.actors` lists walkers from `walker_0001` with actor/controller IDs, blueprint, start, initial goal and speed. `attempts` counts vehicle and random walker spawn calls, excluding filtering. Require 100% fulfillment regardless of retries.

Match `pedestrian_tracks.csv` poses to world IDs and decoded sensor frames, ordered and unique within 1 µs. Legacy runs without vehicle IDs support only a count floor. Routine capture has no probes. Use [fixed crossings](../config/examples/town10hd_flow.yaml) for dedicated tests.

From the repository root, reserve four consecutive ports. For routine use stop after main verification. Each run starts a separate server.

```sh
set -e
py=.venv/bin/python
cfg=config/examples/town10hd_population.yaml
mkdir -p raw_data
out=$(mktemp -d "$PWD/raw_data/population-XXXXXXXX")
"$py" tools/config_validate.py "$cfg"
"$py" data_recorder.py --config "$cfg" --output-root "$out/main" --port 3690 --launch-server
"$py" tools/verify_recording.py "$out"/main/record_* --config "$cfg"

sed 's/frame_total: 120/frame_total: 12/' "$cfg" > "$out/repeat.yaml"
sed 's/seed: 17/seed: 73/; s/radius_m: 70, seed: 73/radius_m: 70, seed: 131/' "$out/repeat.yaml" > "$out/other.yaml"
for take in repeat other; do
    "$py" tools/config_validate.py "$out/$take.yaml"
    "$py" data_recorder.py --config "$out/$take.yaml" --output-root "$out/$take" --port 3690 --launch-server
    "$py" tools/verify_recording.py "$out/$take"/record_* --config "$out/$take.yaml"
done
"$py" tests/validate_traffic_population.py "$out"/main/record_* "$out"/repeat/record_* "$out"/other/record_* > "$out/report.json"
```

## Live results

CARLA 1.0 Linux, matching wheel, Epic offscreen, 64 samples/pixel. Town10HD_Opt, ClearNoon, 20 Hz. Main SHA-256 `56971ae4b7d4415f6e15eb250913b67f4dabd3f3f8845442e4d4e201451054c4`.

| Run | Vehicle/walker seeds | Frames | Spawned | Farthest starts (m) | Decoded | Skew |
| --- | --- | --- | --- | --- | ---: | ---: |
| Main | 17/73 | 6880–6999 | 8/12 | 83.26/66.10 | 840 | 0 s |
| Repeat | 17/73 | 7355–7366 | 8/12 | 83.26/66.10 | 84 | 0 s |
| Other | 73/131 | 8742–8753 | 8/12 | 75.34/64.49 | 84 | 0 s |

- All 24/24 vehicles and 36/36 walkers spawned on first attempt. Six fisheyes and HSS each had 144 frames, with 2160 light states and 1728 walker records. No gaps, duplicates, disorder or lost IDs. Same seeds reproduced blueprints, goals, speeds and starts (0 m difference by spawn and name). Both start sets changed with new seeds.
- [Main](#evidence-1) requires ≥120 frames, ≤3 m per vehicle step and ≤0.5 m per walker step. Half of each background group must exceed 1 m. Ego, vehicles and walkers traveled 12.56, 20.58–25.75 and 6.55–10.12 m. Maximum steps were 0.111, 0.292 and 0.085 m. Short 0.6 s runs test sampling and timing only.
- [Copies](#evidence-2) failed on the first frame for an unknown car ID or at 7361 for a changed, absent or 50 ms offset walker row. Original hashes held.
- [Mixed](#evidence-3) retained five named cars, two fixed starts and four crossings. Adding three cars and four walkers with seed 42 gave 5/5 and 8/8. [Frames 7974–7981](#evidence-4) decoded 104 observations across six camera pairs and HSS with continuous tracks and 0 s skew.
- [Radius 0.1 m](#evidence-5) forced both commands to exit 1. `failure_reason` was `other_vehicles: requested 8, spawned 0`. No frames committed or verified. 393 tests passed. Two archived 480-frame fixed runs matched prior reports.

## Local evidence

Local files under `raw_data/audits/town10hd_population_20261220/`, excluded from Git.

- <a name="evidence-1"></a>Distances — `report.json`
- <a name="evidence-2"></a>Faults — `faults.json`
- <a name="evidence-3"></a>Mixed — `mixed.yaml`
- <a name="evidence-4"></a>Check — `mixed.verify.json`
- <a name="evidence-5"></a>Capacity — `tiny.verify.json`
