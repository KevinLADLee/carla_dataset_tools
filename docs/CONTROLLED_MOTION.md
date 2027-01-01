# Unnamed actors and motion tests

[Chinese version](CONTROLLED_MOTION_CN.md)

2026-12-05 · Matched CARLA 1.0 client and server. Use fixed synchronous steps and save effective settings, world frames, simulation times, independent references and per-frame measurements. All results were recomputed offline. [Camera formats](SENSOR_CAMERAS.md) · [Radar conventions](SENSOR_LIDAR_NAV_V2X.md)

## Gates and results

Town02_Opt except radar. Each control must fail after corruption.

| World frames | Required check | Observed |
| --- | --- | --- |
| [Default 68801–68803](#evidence-1) | Shorten only the duration. Use `dataset_info.json` and indices alone to find 6 actors and 7 streams. Check types, payloads, poses and frames within 1 µs. Keep same-name sensors distinct. | Five vehicles, one roadside unit, 63/63 background vehicles. Decoded 18 PNGs from six RGB streams and three nonempty LiDAR PLYs. Zero clock skew. Rejected the old incomplete manifest. |
| [Flow 514389–514411](#evidence-2) | Fixed textured target. Static median displacement <0.5 px. In each moving frame, match ≥12 unoccluded interior RGB features displaced 5–20 px along one axis. Median vector error <2 px. Convert raw flow to pixels right and down with `(u × W / 2, −v × H / 2)`. | Seven static medians were zero. Four frames per direction, 2,803 pairs (171–177/frame), worst median 0.6051 px. Swapping axes or negating both failed all 16 frames. |
| [DVS 41–82](#evidence-3) | Fix pose, exposure and thresholds, disable threshold noise. Log callbacks, pixels, nanoseconds and polarities. A co-located RGB camera checks the middle lamp of OpenDRIVE light 465 through three on/off cycles. Require ON on brightening and OFF on darkening. | All 42 callbacks arrived. Dominant polarity matched RGB in every window and first frame. [Inverting polarity](#evidence-4) failed all six windows while RGB passed. |
| [Radar 275463–275522](#evidence-5) | Town10HD_Opt, fixed radar, one gravity-free vehicle stationary, approaching then receding at 4 m/s, 20 frames each. Confirm ≥1 hit per phase using world rays and the box. Project same-frame velocity onto each ray with CARLA's sign. Error ≤0.25 m/s per hit. | All 400 hits per phase passed. Worst speed error 2.40 × 10⁻⁷ m/s, static range error 0.1241 m. Negating all 800 moving hits failed each. [Controls](#evidence-6) also caught a single sign flip and one pose shifted by a tick. |

## Six DVS transitions

[Window report](#evidence-7). Each frame lasts 0.05 s. Compare P95 grayscale in the fixed RGB region just before each change and at the end of the window. The six initial dark frames produced 40,581 events even without threshold noise.

| World frames | Stimulus | RGB grayscale | Window ON/OFF | First frame ON/OFF |
| --- | --- | --- | --- | --- |
| 47–52 | Brighten | 114 → 255 | 24,237 / 18,084 | 14,942 / 7,029 |
| 53–58 | Darken | 255 → 113 | 24,340 / 31,841 | 6,831 / 14,283 |
| 59–64 | Brighten | 113 → 255 | 25,194 / 17,783 | 15,825 / 6,708 |
| 65–70 | Darken | 255 → 112 | 25,337 / 31,382 | 7,438 / 14,425 |
| 71–76 | Brighten | 112 → 255 | 24,314 / 18,104 | 14,840 / 6,798 |
| 77–82 | Darken | 255 → 113 | 24,999 / 31,465 | 6,840 / 14,545 |

## Rerun

**Terminal 1.** From the repository root start an empty, dedicated CARLA server. Reserve ports 2000–2003 and Traffic Manager port 8000. Wait for `Ready`.

```sh
uv run docs/examples/server.py
```

**Terminal 2.** From the same root run the four tests in sequence. The script records three default frames, checks optical flow and DVS, then loads an empty Town10HD_Opt for radar. DVS and radar use the production writers.

```sh
bash docs/examples/motion.sh record
```

The script rechecks the saved data and prints a `Replay offline` command for that exact directory under `raw_data/`. Stop the server with Ctrl+C in terminal 1. Use the printed command to repeat the checks without CARLA.

## Local evidence

Paths start at `raw_data/audits/manifest-motion-qh0clu/` on the capture host. Git excludes data and reports.

- <a name="evidence-1"></a>`manifest/acceptance.json`
- <a name="evidence-2"></a>`flow/record_2026_1205_2244/motion_flow_acceptance.json`
- <a name="evidence-3"></a>`dvs/record02/measurements.csv`
- <a name="evidence-4"></a>`dvs/inverted-control.json`
- <a name="evidence-5"></a>`radar/recording/per_hit.csv`
- <a name="evidence-6"></a>`radar/negative_faults.json`
- <a name="evidence-7"></a>`dvs/record02/acceptance.json`
