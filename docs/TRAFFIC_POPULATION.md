# Generate traffic by population size

[Chinese version](TRAFFIC_POPULATION_CN.md)

## Acceptance criteria set before development

1. Both `other_vehicles` and `pedestrians` must work with just `count`, `radius_m` and `seed`. The count specifies additional random actors and may be zero. Retain fixed parking points and explicit crossings. Filter random spawn points by horizontal distance from the first recording actor's configured spawn position. Omitting the radius allows sampling across the map. Each population independently inherits `recording.seed`, which defaults to 42. Reject invalid counts, radii, seeds and duplicate names before launch.
2. Background vehicles use map spawn points and CARLA Traffic Manager. Pedestrians start on map sidewalks and use `controller.ai.walker` to navigate the mesh without individually defined routes. Bound the number of spawn attempts and retries. Never expand the radius to fill a shortfall. Record requested and actual counts, actor IDs, blueprints, spawn positions, seeds and initial pedestrian destinations. Report insufficient capacity explicitly and reject underfilled runs. Clean up every controller and actor created.
3. Record on CARLA 1.0 Town10HD_Opt in ClearNoon weather at 20 Hz. The main run includes a moving ego vehicle, 8 random background vehicles within 85 m and 12 random pedestrians within 70 m. Record at least 120 frames of six fisheye RGB views, HSS and world tracks. Add short runs with the same seeds and with different seeds. Every run must fulfill 100% of requests with all spawns in range. Compare spawn locations, blueprints and initial destinations across same-seed runs independently of CARLA IDs. Changing the seeds must change the sample for both populations.
4. Verify each actual ID's world track frame by frame. The pedestrian track table must match world positions and timestamps. Require no missing, duplicate or out-of-order frames, no identity gaps and at most 1 µs of clock offset. In the main run, displacement per step must be at most 3 m for vehicles and 0.5 m for pedestrians. At least half of each background population must travel more than 1 m in total. Report stationary, driving and walking counts. Decode every sensor observation and check its world frame.
5. Test zero counts, mixed manual and random populations, no available points within the radius, seed overrides, and missing or mismatched IDs. Preserve the existing fixed routes, batches and default probe-free behavior of routine capture. Run all unit tests.

## Routine configuration

Add the following two lines at the top level of the capture YAML. See [town10hd_population.yaml](../config/examples/town10hd_population.yaml) for a complete example.

```yaml
other_vehicles: {count: 8, radius_m: 85, seed: 17}
pedestrians: {count: 12, radius_m: 70, seed: 73}
```

| Parameter | Meaning |
| --- | --- |
| `count` | Nonnegative integer specifying additional random actors. For example, 2 fixed `spawn_points` plus `count: 8` gives 10 background vehicles. Manual `crossings` and random pedestrians also add together. Setting only `count: 0` for pedestrians starts no controllers. |
| `radius_m` | Optional positive number. Center the radius on the configured spawn position of `actors[0]`, supplied as a map index or explicit location. It limits the horizontal distance of random spawn points only. Omitting it allows map-wide sampling. Subsequent movement, destinations and fixed points are unrestricted. |
| `seed` | Optional integer from 0 to 2147483647. The vehicle seed controls spawn selection, vehicle models and CARLA Traffic Manager. The pedestrian seed controls sidewalk sampling, blueprints, destinations and CARLA's crossing decisions. Each population without an explicit seed uses `recording.seed`, which defaults to 42. `tools/config_capture.py --seed` changes only this shared default. |
| `pedestrians.cross_factor` | Crossing probability for the CARLA controller, from 0 to 1 with a default of 0.2. Whether a pedestrian actually crosses depends on roads and paths. Use [crossings](TRAFFIC_FLOW.md) for fixed endpoints. |

Vehicle sampling skips occupied map spawn points and tries the remaining candidates after spawn conflicts. CARLA Traffic Manager takes control using the current instance's TM port. Explicit spawn points stay fixed. The vehicle blueprint library available on the map includes two-wheelers.

For pedestrians, the recorder first samples OpenDRIVE sidewalk candidates using the seed. It checks the ground before spawning and uses `controller.ai.walker` at the blueprint's recommended walking speed. Random pedestrians choose another destination as they approach their goal. Pedestrians on fixed crossings stop on arrival. If the map has no suitable sidewalk waypoints, the recorder falls back to CARLA's random navigation points. The manifest's `sampling` field distinguishes `sidewalk` from `navigation`. Navigation mesh sampling may vary between runs. The search radius stays fixed even when too few candidates are available. Only the production recorder advances the world during capture.

## Verify the recording

In `dataset_info.json`, check requested and spawned counts under `background_vehicles`. Inspect `background_traffic.actors` for actual IDs, blueprints, map spawn indices and right-handed coordinates. In `pedestrians.actors`, random pedestrian names start at `walker_0001`. Each entry gives the actual pedestrian and controller IDs, blueprint, spawn position, initial destination and speed. For vehicles, `attempts` counts all actual spawn attempts. For pedestrians it counts only random pedestrian spawn attempts. Filtering candidates does not count as an attempt. Report request fulfillment and per-attempt spawn success separately.

Use `tools/verify_recording.py` to decode raw observations, compare all vehicle and pedestrian IDs against world labels on every frame and check poses, frame IDs and timestamps in `pedestrian_tracks.csv`. For older archives without background vehicle rosters, only a lower bound on vehicle count can be checked. Random pedestrians retain `arrived` at 0. Routine runs leave the occlusion checks off. Continue using [town10hd_flow.yaml](../config/examples/town10hd_flow.yaml) for the dedicated fixed-crossing test.

## Repeat the runs

Run from the repository root with four consecutive free ports. Each segment starts and stops its own local server. For a routine capture, run only the main recording and standard verification commands.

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

## CARLA 1.0 measurements

These tests used the official 1.0 Linux release and matching Python wheel with offscreen Epic rendering and 64 samples per fisheye pixel. The data remains local in `raw_data/audits/town10hd_population_20261220/`. The main YAML had SHA-256 `56971ae4b7d4415f6e15eb250913b67f4dabd3f3f8845442e4d4e201451054c4`.

| Run | Vehicle / pedestrian seeds | World frames | Vehicles / pedestrians spawned | Farthest spawn (vehicles / pedestrians) | Observations decoded | Maximum offset |
| --- | --- | --- | --- | --- | ---: | ---: |
| Main | 17 / 73 | 6880–6999 | 8 / 12 | 83.26 m / 66.10 m | 840 | 0 s |
| Short, same seeds | 17 / 73 | 7355–7366 | 8 / 12 | 83.26 m / 66.10 m | 84 | 0 s |
| Short, changed seeds | 73 / 131 | 8742–8753 | 8 / 12 | 75.34 m / 64.49 m | 84 | 0 s |

Three independent server instances spawned 24/24 background vehicles and 36/36 pedestrians. Every spawn succeeded on the first attempt. Each of six fisheyes recorded 144 images. The runs also produced 144 HSS frames, 2,160 light state records and 1,728 pedestrian records. There were no missing, duplicate or out-of-order frames or identity gaps. Same-seed runs matched exactly on spawn positions, blueprints, initial pedestrian destinations and walking speeds. Matching first-frame world coordinates by map point and pedestrian name yielded a maximum horizontal difference of 0 m. Both populations had different sets of spawn locations after the seed change.

In the main run, the ego vehicle traveled 12.56 m, the 8 background vehicles traveled 20.58–25.75 m each and the 12 pedestrians walked 6.55–10.12 m each. Maximum frame-to-frame displacements were 0.111 m for the ego vehicle, 0.292 m for background vehicles and 0.085 m for pedestrians. The short runs checked only sampling and synchronization. They had no requirement to travel more than 1 m in 0.6 seconds. See the local [report.json](#evidence-1) for distance and initial position by ID.

In temporary copies of the short same-seed run, we replaced a background vehicle ID with a nonexistent value. At frame 7361, we separately changed the ID of a pedestrian record, removed the record and shifted its timestamp by 50 ms. Verification stopped at the first frame for the vehicle fault and at frame 7361 for each pedestrian fault. Original file hashes remained unchanged. See [faults.json](#evidence-2).

### Mixed populations and insufficient capacity

- The [mixed configuration](#evidence-3) retained the original 5 named vehicles, 2 fixed background spawn points and 4 crossing pedestrians. It added 3 random background vehicles and 4 random pedestrians. Both populations inherited seed 42. The run spawned 5/5 background vehicles and 8/8 pedestrians. All 104 observations from six fisheyes, six instance references and HSS decoded for world frames 7974–7981. Tracks remained continuous and the maximum clock offset was 0 s. [Verification report](#evidence-4)
- Reducing the vehicle radius to 0.1 m in the short same-seed run left no spawn points in range. Capture and verification both exited with the expected code 1. The `failure_reason` field contained `other_vehicles: requested 8, spawned 0`. No vehicle spawned outside the radius and no frames were committed. The last complete and last verified frame fields were both empty. [Failure manifest and verification report](#evidence-5)
- All 393 unit tests passed. Rechecking two archived 480-frame fixed-crossing runs reproduced the original reports.

## Local evidence

Paths are relative to the repository root on the capture machine. Git excludes recordings and generated reports.

- <a name="evidence-1"></a>report.json — `raw_data/audits/town10hd_population_20261220/report.json`
- <a name="evidence-2"></a>faults.json — `raw_data/audits/town10hd_population_20261220/faults.json`
- <a name="evidence-3"></a>mixed configuration — `raw_data/audits/town10hd_population_20261220/mixed.yaml`
- <a name="evidence-4"></a>Verification report — `raw_data/audits/town10hd_population_20261220/mixed.verify.json`
- <a name="evidence-5"></a>Failure manifest and verification report — `raw_data/audits/town10hd_population_20261220/tiny.verify.json`
