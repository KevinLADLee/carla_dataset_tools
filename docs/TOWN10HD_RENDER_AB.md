# Town10HD occlusion rendering comparison

[Chinese version](TOWN10HD_RENDER_AB_CN.md)

## Repeat the test

Ensure `raw_data/` exists at the repository root. From there run production QA twice on one GPU, sequentially with fresh outputs and dedicated servers. Use the same westbound Town10HD_Opt scene, actors, route, seed, weather, Epic settings, 64 samples/pixel and blocking fisheye readback.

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

`--launch-server` applies three corrections by default. Pass `stock` for the control. Archive the isolated `Saved/Config/Linux/Engine.ini`, launch arguments and SHA-256. Operators manage `external` servers. Batch capture freezes the rendering hash for resume.

## Rules

- Per run, decode 480 consecutive 0.05 s frames from six fisheye/instance pairs and HSS. Verify actors, vehicle status, tracks and world objects. Require unique matching frames with ≤1 µs skew. Ego travels ≥10 m, a background vehicle ≥5 m and two controlled walkers cross.
- Aim nine front and front-left rays per target at nearest pixel centers. `visibility_rays.jsonl` records pixels, hit classes, positions and box membership within 65 m. Visibility requires ≥2 same-class hits inside the current actor box.
- Bind codes before occlusion. Require a hit-pixel majority agreeing on class and code, ≥5 pixels and ≥80% inside the projected box across three qualifying frames. Full occlusion requires ≥3 valid rays all blocked by vehicles and zero original-code pixels anywhere for ≥3 consecutive frames.
- At first geometric return in that view require the original code inside the box at ≥1 hit pixel, without grace. Compare at least one vehicle and walker per run by target, camera and zero-based tick. Record failures and successes. `reappearance_frames.csv` distinguishes absolute frames, outlines, geometry, uncertain and out-of-view cases. Count world-transformed HSS hits above the bottom 18 cm. Zero returns can be valid.

## 2026-12-06 results

CARLA 1.0 Linux Shipping, RTX 4090, ClearNoon, seed 42. [Scene SHA-256](#evidence-1) `cfc164c2f8c83b3ae1ed73fa8c0479c58223b012f2919b55ca6fe32d5dacf8a4`.

[Preflight](#evidence-2) showed both walkers entering view already hidden. Adding two reverse crossings allowed prior identity checks. The parked Tesla sat behind a van. Bind world IDs to 16-bit image codes separately per run.

| Check | [Stock](#evidence-3) | [Corrected](#evidence-4) |
| --- | --- | --- |
| Frames in 23.95 s | 7104–7583 | 7514–7993 |
| Mean boundary fraction within 3 px | 91.37%–96.53% | 91.35%–96.55% |

[Both runs](#evidence-5) decoded 2880 fisheyes, 2880 instances and 480 HSS each, 12,480 observations total. All 13 streams aligned, 0 s skew. Each view's median boundary error was 0.955 px. Ego/sedan/SUV traveled 52.17/89.26/124.83 m. Four walkers crossed. Five named vehicles and four walkers matched between runs, and vehicle status matched world positions, all within 0 m.

| Target / camera | ID/code | Hidden frames | First geometric frame [stock](#evidence-6)/[corrected](#evidence-7) | Outline/geometry ticks | Pixels/HSS | Same-code hits |
| --- | --- | ---: | --- | --- | --- | ---: |
| Tesla front left | 53/1931 | 62 | 7327/7737 | 218/223 | 4533/412 | 2 |
| return_02 front left | 75/2241 | 92 | 7321/7731 | 217/217 | 176/78 | 8 |
| return_02 front | 75/2241 | 52 | 7297/7707 | 191/193 | 243/0 | 5 |

Both Epic runs recovered the same codes without delay. Two outlines appeared before geometric confirmation. The front HSS file arrived intact. A [fixed Low-quality test](CONTROLLED_TARGETS.md#occlusion-between-cars-of-the-same-class) showed one frame of stock lag and passed two corrected repeats.

- [Stock](#evidence-8) and [corrected](#evidence-9) copies detected vehicle 1931↔1844, walker 2241↔2227 and HSS +0.05 s despite unchanged counts and IDs. Original hashes held.
- A [separate test](#evidence-10) rechecked world frame IDs after ray casts, frames 8080–8082. All three references aligned and 39 observations decoded.

## Local evidence

Local files under `raw_data/audits/town10-render-LaDZDJ/`, excluded from Git.

- <a name="evidence-1"></a>Scene — `matched-scene.yaml`
- <a name="evidence-2"></a>Preflight — `stock/record_2026_1206_0022/reappearance.json`
- <a name="evidence-3"></a>Stock — `matched-stock/record_2026_1206_0033/occlusion_acceptance.json`
- <a name="evidence-4"></a>Corrected — `matched-capture/record_2026_1206_0045/occlusion_acceptance.json`
- <a name="evidence-5"></a>Comparison — `comparison.json`
- <a name="evidence-6"></a>Stock events — `matched-stock/record_2026_1206_0033/reappearance_frames.csv`
- <a name="evidence-7"></a>Corrected events — `matched-capture/record_2026_1206_0045/reappearance_frames.csv`
- <a name="evidence-8"></a>Stock faults — `matched-stock/record_2026_1206_0033/negative_controls.json`
- <a name="evidence-9"></a>Corrected faults — `matched-capture/record_2026_1206_0045/negative_controls.json`
- <a name="evidence-10"></a>Frame check — `guard-smoke.json`
