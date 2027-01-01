# Occlusion and reappearance in Town10HD production capture

[Chinese version](TOWN10HD_RENDER_AB_CN.md)

## Acceptance criteria set before capture

1. Use the standalone QA tool to run the production capture session twice, each time on a dedicated CARLA 1.0 server. Use identical Town10HD_Opt YAML, seed, route, weather, Epic quality, blocking fisheye readback and 64 samples per pixel. Run the control with the engine's stock occlusion settings. Load the three verified corrections from a separate user directory for the experimental run. Archive the launch arguments, original render settings and hashes for each run.
2. Record 480 consecutive world frames per run with a 0.05 s fixed step. The ego vehicle must travel at least 10 m and at least one background vehicle must travel 5 m. Two pedestrians must cross using CARLA controllers. Decode all six fisheyes, six co-located instance cameras and HSS frame by frame. Check world objects, vehicle status and pedestrian tracks. Each stream must contain 480 observations with no missing, duplicate or mismatched frames. The maximum error relative to the master clock is 1 µs.
3. Each run must include at least one vehicle and one pedestrian reappearance. At the same instance camera, use the dynamic actor's world pose and independent line-of-sight samples to establish visibility, occlusion for at least three consecutive frames, and renewed visibility. Save the independent reference, raw instance codes and pixel counts per frame. Report the first frame in which rays hit the target again and the first in which the same instance reappears in the image. Reference rays sample predefined points inside the target. Count out-of-view and geometrically inconclusive frames separately. An object's edge may become visible before any of the finite set of rays hits it.
4. Use only independent geometric matches from before occlusion to associate actors with instance codes. The corrected run must render the same instance on the first frame in which geometry confirms renewed visibility. Later frames cannot fill a gap. Compare the runs by relative frame, target and camera. Report successes and failures separately, including any zero-delay results with stock settings. The checks must detect swapped instance codes after reappearance or a timestamp shift in a single stream.

At the front-left co-located cameras and the front cameras, sample nine fixed points inside each named target. Cast physical rays through the nearest pixel centers. Geometric visibility requires at least two rays to hit a surface of the target's semantic class inside that actor's bounding box in the current frame. Geometric occlusion requires at least three valid rays, all hitting other vehicles first. Report whether the instance image still contains any visible edges. On reappearance, verify the original code inside the projected box and require at least one confirmed ray-hit pixel with that code. Evaluate the first frame of confirmed geometric visibility immediately, with no grace period.

## Repeat the comparison

Run from the repository root. This scene includes a westbound ego vehicle, a parked van, a more distant Tesla, background traffic and two groups of pedestrians crossing in opposite directions. The reverse crossing provides a verifiable frontal view of the same pedestrian before occlusion. Choose a fresh output directory for each run. Run the two captures sequentially with exclusive use of the same GPU.

```bash
audit=$(mktemp -d -p raw_data town10-render-XXXXXX)
py=.venv/bin/python
"$py" tests/validate_render_reappearance.py scene "$audit/scene.yaml"
targets=(parked_target crossing_01 crossing_02 return_01 return_02 traffic_sedan traffic_suv)
for mode in stock capture; do
    "$py" tools/occlusion_qa.py record --config "$audit/scene.yaml" --output-root "$audit/$mode" \
        --port 3108 --launch-server "$mode" \
        --visibility-probes ego_vehicle/instance_front_left "${targets[@]}" \
        --visibility-probes ego_vehicle/instance_front "${targets[@]}"
    OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=2 "$py" tests/validate_occlusion_recording.py "$audit/$mode"/record_*
    "$py" tests/validate_render_reappearance.py audit "$audit/$mode"/record_*
done
"$py" tests/check_reappearance_faults.py "$audit/capture"/record_*
"$py" tests/compare_town_render.py "$audit/stock"/record_* "$audit/capture"/record_* "$audit/comparison.json"
```

`--launch-server` alone selects the corrected configuration. Explicitly pass `stock` to reproduce the control. Before starting the server, the launcher writes `Saved/Config/Linux/Engine.ini` in a separate user directory. The recording archive retains that file, the launch arguments and SHA-256. For a running server, the manifest records `external` and the operator who started the server manages its rendering settings. In batch mode, `--launch-server` starts a corrected server per segment and checks the render configuration hash on resume.

`visibility_rays.jsonl` records sample pixels, semantic hits, hit coordinates and whether each hit lands inside the bounding box on every frame for selected targets within 65 m. `reappearance_frames.csv` retains inconclusive and out-of-view frames. To bind an instance, a majority of hit pixels must agree on the semantic class and instance code. The projected box must also contain at least 5 pixels and at least 80% of the instance's pixels in that frame. The binding becomes fixed after 3 qualifying frames. Full occlusion additionally requires the bound instance code to disappear from the entire image for at least 3 consecutive frames. The report records the first visible pixel and the first geometric confirmation separately, both as absolute frame IDs and as ticks relative to the recording start (starting at 0). To count HSS returns inside a target box, transform that frame's PLY to world coordinates and exclude the bottom 18 cm of the box. Field of view and occlusion affect this count. A complete, timely point cloud can contain zero returns inside the box.

## Local recording results

We ran both captures on 2026-12-06 with CARLA 1.0 Linux Shipping, an RTX 4090, Town10HD_Opt, ClearNoon and seed 42. The shared capture YAML had SHA-256 `cfc164c2f8c83b3ae1ed73fa8c0479c58223b012f2919b55ca6fe32d5dacf8a4`. We recorded world actor IDs and 16-bit image instance codes separately and established their correspondence independently in each run. [Capture YAML](#evidence-1)

In the camera placement check, vehicles already obscured both original pedestrians as they entered the reference view. Their identities could not be established before occlusion. Both comparison runs added two pedestrians crossing in reverse, with all four using CARLA controllers. The vehicle of interest was the parked Tesla behind the van. A background sedan and SUV were also moving. We retained the preliminary recording separately. [Original scene check](#evidence-2)

The stock run covered frames 7104–7583 and the corrected run covered 7514–7993. Each had 480 frames spanning 23.95 seconds between first and last timestamps. For each run we decoded 2,880 fisheye RGB images, 2,880 instance references and 480 HSS frames, for 12,480 raw observations in total. Across 13 streams there were no missing, duplicate or out-of-order frames. Maximum sensor and world track error relative to the master clock was 0 s. We reprojected semantic boundaries from the co-located instance images onto all six fisheye views in all 480 frames. Each had a median distance of 0.955 pixels to the measured RGB edge. The mean fraction within 3 pixels ranged from 91.37% to 96.53% with stock settings and 91.35% to 96.55% with corrections. [Stock verification](#evidence-3) · [Corrected verification](#evidence-4)

In each run the ego vehicle traveled 52.17 m. The background sedan and SUV traveled 89.26 m and 124.83 m respectively. All four pedestrians reached the opposite side. Comparing relative ticks, the maximum difference between runs in the world positions of the five named vehicles and four pedestrians was 0 m. The position error between vehicle status records and world objects was also 0 m in both runs. [Comparison summary](#evidence-5)

| Target and instance camera | World ID / image code | Longest full occlusion in frames | Absolute frame of first geometric confirmation (stock / corrected) | First image tick / first geometric tick (both runs) | Target pixels / HSS points in box at confirmation (both runs) |
| --- | --- | ---: | --- | --- | --- |
| Tesla, front-left | 53 / 1931 | 62 | 7327 / 7737 | 218 / 223 | 4,533 / 412 |
| Reverse crossing pedestrian return_02, front-left | 75 / 2241 | 92 | 7321 / 7731 | 217 / 217 | 176 / 78 |
| Same pedestrian, front | 75 / 2241 | 52 | 7297 / 7707 | 191 / 193 | 243 / 0 |

In both runs, the three reappearances had 2, 8 and 5 reference pixels respectively where the ray hit the target and the image carried the original instance code. The clearest first-frame comparison was the front-left pedestrian. After 92 frames of absence, the geometry and image recovered on the same tick. In the other two events the silhouette appeared first. The front pedestrian had no HSS returns in the box at reappearance, although the complete point cloud arrived on time. [Stock per-target frame CSV](#evidence-6) · [Corrected per-target frame CSV](#evidence-7)

Both runs of this moving Epic scene recovered the original instance on the first geometrically visible frame. The three camera-level events involved two physical targets. An earlier fixed-camera comparison with two vehicles at Low quality reproduced a one-frame delay with stock settings. Two repeat runs passed with the corrections used here. [Original Low-quality counterexample and retest](CONTROLLED_TARGETS.md#occlusion-between-cars-of-the-same-class)

In copies of each recording, we swapped two vehicle instance codes (1931 and 1844) on the first reappearance frame, then swapped two pedestrian codes (2241 and 2227). The checks identified the exact camera and absolute frame for each identity error. They also detected a 0.05 s increase in one HSS timestamp while the frame ID and total sample count stayed unchanged. We confirmed the original PNG and pose table SHA-256 hashes were intact. [Stock fault injection](#evidence-8) · [Corrected fault injection](#evidence-9)

The production recorder rechecks the world frame ID after physical ray sampling. A separate three-frame capture using the default dedicated server option covered frames 8080–8082. All three sets of references aligned with the master index and all 39 observations decoded. These results are separate from the comparison totals. [Three-frame regression](#evidence-10)

## Local evidence

Paths are relative to the repository root on the capture machine. Git excludes recordings and generated reports.

- <a name="evidence-1"></a>Capture YAML — `raw_data/audits/town10-render-LaDZDJ/matched-scene.yaml`
- <a name="evidence-2"></a>Original scene check — `raw_data/audits/town10-render-LaDZDJ/stock/record_2026_1206_0022/reappearance.json`
- <a name="evidence-3"></a>Stock verification — `raw_data/audits/town10-render-LaDZDJ/matched-stock/record_2026_1206_0033/occlusion_acceptance.json`
- <a name="evidence-4"></a>Corrected verification — `raw_data/audits/town10-render-LaDZDJ/matched-capture/record_2026_1206_0045/occlusion_acceptance.json`
- <a name="evidence-5"></a>Comparison summary — `raw_data/audits/town10-render-LaDZDJ/comparison.json`
- <a name="evidence-6"></a>Stock per-target frame CSV — `raw_data/audits/town10-render-LaDZDJ/matched-stock/record_2026_1206_0033/reappearance_frames.csv`
- <a name="evidence-7"></a>Corrected per-target frame CSV — `raw_data/audits/town10-render-LaDZDJ/matched-capture/record_2026_1206_0045/reappearance_frames.csv`
- <a name="evidence-8"></a>Stock fault injection — `raw_data/audits/town10-render-LaDZDJ/matched-stock/record_2026_1206_0033/negative_controls.json`
- <a name="evidence-9"></a>Corrected fault injection — `raw_data/audits/town10-render-LaDZDJ/matched-capture/record_2026_1206_0045/negative_controls.json`
- <a name="evidence-10"></a>Three-frame regression — `raw_data/audits/town10-render-LaDZDJ/guard-smoke.json`
