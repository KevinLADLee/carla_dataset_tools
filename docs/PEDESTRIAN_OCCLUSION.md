# Town10HD pedestrian occlusion with a moving ego vehicle

[Chinese version](PEDESTRIAN_OCCLUSION_CN.md)

## Scene and rerun instructions

Start Town10HD_Opt offscreen with [blocking GPU readback](https://carla-ue5.readthedocs.io/en/latest/core_rt_lens/) and one ticking client. Run at the repository root and substitute the recorded directory.

```sh
.venv/bin/python data_recorder.py --profile pedestrian_occlusion
.venv/bin/python tests/validate_occlusion_recording.py raw_data/record_YYYY_MMDD_HHMM
.venv/bin/python tools/preview_recording.py raw_data/record_YYYY_MMDD_HHMM --occlusion --full
```

- [Traffic](https://carla-ue5.readthedocs.io/en/latest/core_actors/) includes a parked van, two named moving vehicles with status logs and two extra spawns. Traffic Manager targets 8 km/h (`tm_speed_kmh`). Check actual speed in vehicle status. Two controlled pedestrians start on the same side at different points and speeds. Identify them by actor ID even with shared blueprints.
- [Sensors](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/) pair six 640 × 480 Kannala–Brandt fisheyes at 64 samples/pixel with 1200 × 900 pinhole instance cameras (125° horizontal). HSS logs raw PLY and pose per frame.

## Acceptance and report

Require ≥400 consecutive 0.05 s ticks (20 s), ego travel ≥10 m and one background vehicle ≥5 m. At least two walkers must cross a mapped crosswalk and lane, finish within 1.5 m on the far side and move ≤speed × Δt + 0.15 m per tick. Decode all images and clouds. Join sensors, world objects, ego and walkers once per frame within 1 µs. Check IDs, poses and extrinsics.

Read `occlusion_acceptance.json`.

| Field | Rule |
| --- | --- |
| `events` | Require ≥1 same-camera, same-ID event. Visible, fully hidden and visible again must each last ≥3 consecutive frames. Count both endpoints. Allow ≤10 uncertain frames per side. Leaving view ends the event. Separate out-of-view, poor coverage and ambiguous cases. |
| `frames` | Record world positions, projected boxes, visibility, counts, fractions, possible occluders and PLY rows. Bind instance codes one-to-one by unambiguous votes. Within both views require ≥5 instance pixels and ≥80% projected inside the fisheye box for visibility. Full occlusion requires zero target pixels, a vehicle box blocking the torso and ≥5 vehicle pixels in the projected 3 × 3 neighborhood. |
| `joint_before` / `joint_after` | Last and first visible frames with ≥3 HSS points inside the oriented box, excluding the bottom 18 cm. Transform by current HSS pose. Count hidden-frame returns too, as viewpoints differ. |
| `rgb_boundary_alignment` | Median projected semantic boundary distance to a brightness edge and fraction within 3 pixels per camera. Tests geometry only. |

Deliver raw data, the report and a decoded MP4. Synchronize all six views, world tracks, predicted boxes, RGB inset, orange in-box points and the event strip naming camera, walker and phase.

## Live run

2026-12-04 · `raw_data/record_2026_1204_2240` · CARLA 1.0 · `001a5cd`. Manifest includes the unfinished offline validator state and YAML SHA-256.

- 480 frames 1495574–1496053 spanned 23.95 s (24.00 s at 20 Hz). All 6240 observations decoded with 0 s maximum skew. Ego, sedan and SUV traveled 44.63, 98.79 and 124.83 m. Both extra spawns succeeded.
- Walkers 306 / 308 traveled 16.56 / 18.30 m with 116 / 131 crosswalk-lane frames and 0.45 / 0.48 m endpoint errors. Both met speed limits.
- Five events across front and front-left views include overlapping times. Longest, front-left, van 288 hid walker 308 (36768) during 1495655–1495725, 71 frames (3.55 s). HSS had no hits in 63 frames and up to 68 in the other 8. At 1495730 (7.80 s), the same instance returned with 385 pixels, 84.42% inside and 81 hits.
- All 480 frames per view yielded boundaries. Mean fractions within 3 pixels ranged from 91.61% to 96.67%. `occlusion_preview.mp4` decoded to 576 H.264 frames, 1440 × 810 at 24 fps. Actors removed and async mode restored.
