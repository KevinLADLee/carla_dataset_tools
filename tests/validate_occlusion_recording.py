"""Audit a moving Town10HD crossing using world labels, paired cameras and HSS."""

import argparse
import csv
import json
import sys
from collections import Counter
from dataclasses import dataclass
from itertools import groupby, product
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.instances import instance_ids
from config.config_manager import ConfigManager
from tests.validate_pedestrian_recording import WorldLabels, check, pose, project
from tests.validate_sensor_recording import aligned_rows, validate_recording
from tools.preview_recording import Recording, Stream, inside

SIGNS = np.array(list(product((-1, 1), repeat=3)))


@dataclass
class Box:
    center: np.ndarray
    axes: np.ndarray
    extent: np.ndarray

    @classmethod
    def from_object(cls, obj):
        rot, origin = pose(obj.transform.to_dict())
        box = obj.bounding_box
        return cls(
            origin + rot @ box.location.get_vector().ravel(),
            rot @ box.rotation.get_rotation_matrix(),
            box.extent.get_vector().ravel(),
        )

    def corners(self):
        return (SIGNS * self.extent) @ self.axes.T + self.center

    def blocks(self, origin, target):
        """Segment/OBB slab intersection, strictly in front of the target."""
        start = (origin - self.center) @ self.axes
        delta = (target - origin) @ self.axes
        parallel = np.abs(delta) < 1e-9
        if np.any(parallel & (np.abs(start) > self.extent)):
            return False
        active = ~parallel
        if not np.any(active):
            return False
        a = (-self.extent[active] - start[active]) / delta[active]
        b = (self.extent[active] - start[active]) / delta[active]
        return max(0.0, np.minimum(a, b).max()) < min(0.999, np.maximum(a, b).min())


def instances(raw, ref, lens):
    """Reproject the pixels of each pedestrian instance to its paired fisheye."""
    y, x = np.where(raw[:, :, 2] == 12)
    codes = instance_ids(raw[y, x])
    rays = np.column_stack(
        ((x + 0.5 - ref["cx"]) / ref["fx"], (y + 0.5 - ref["cy"]) / ref["fy"], np.ones(len(x)))
    )
    result = {}
    for code in np.unique(codes):
        uv, valid = project(rays[codes == code], lens)
        result[int(code)] = (uv[valid], len(uv))
    return result


def rgb_boundary_alignment(raw, rgb_path, ref, lens):
    """Distance from reprojected class boundaries to actual edges in the raw fisheye."""
    gray = cv2.imread(str(rgb_path), cv2.IMREAD_GRAYSCALE)
    check(gray is not None, f"Unreadable fisheye {rgb_path}")
    stride = 4
    classes = raw[::stride, ::stride, 2]
    y1, x1 = np.where(classes[:, 1:] != classes[:, :-1])
    y2, x2 = np.where(classes[1:, :] != classes[:-1, :])
    x = np.r_[x1 + 0.5, x2] * stride
    y = np.r_[y1, y2 + 0.5] * stride
    if not len(x):
        return None
    rays = np.column_stack(
        ((x + 0.5 - ref["cx"]) / ref["fx"], (y + 0.5 - ref["cy"]) / ref["fy"], np.ones(len(x)))
    )
    uv, valid = project(rays, lens)
    uv = np.unique(np.rint(uv[valid]).astype(int), axis=0)
    uv = uv[np.all((uv >= 0) & (uv < [lens["width"], lens["height"]]), axis=1)]
    if not len(uv):
        return None
    edges = cv2.Canny(gray, 35, 90)
    distances = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)[uv[:, 1], uv[:, 0]]
    return {
        "samples": len(uv),
        "median_px": round(float(np.median(distances)), 3),
        "within_3px": round(float(np.mean(distances <= 3)), 4),
    }


def view(box, vehicles, camera, ref, lens, raw, pixels):
    rot, origin = camera
    rays = (box.corners() - origin) @ rot
    uv, valid = project(rays, lens)
    evidence = {"coverage": "outside" if not np.any(valid) else "edge", "matches": {}}
    if not np.all(valid):
        return evidence
    hull = cv2.convexHull(uv.astype("float32")).reshape(-1, 2)
    evidence["hull"] = hull.round(2).tolist()
    uv_ref = rays[:, :2] / rays[:, 2, None] * [ref["fx"], ref["fy"]] + [ref["cx"] - 0.5, ref["cy"] - 0.5]
    if not np.all((uv_ref >= 0) & (uv_ref < [ref["width"], ref["height"]])):
        evidence["coverage"] = "reference_edge"
        return evidence
    evidence["coverage"] = "common"
    for code, (points, count) in pixels.items():
        # cv2.convexHull returns counterclockwise vertices in image XY.
        within = np.ones(len(points), dtype=bool)
        for a, b in zip(hull, np.roll(hull, -1, axis=0)):
            within &= (b[0] - a[0]) * (points[:, 1] - a[1]) >= (b[1] - a[1]) * (points[:, 0] - a[0])
        inside_count = int(within.sum())
        evidence["matches"][code] = (count, inside_count / count)
    center = (box.center - origin) @ rot
    x, y = np.rint(
        center[:2] / center[2] * [ref["fx"], ref["fy"]] + [ref["cx"] - 0.5, ref["cy"] - 0.5]
    ).astype(int)
    patch = raw[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2, 2]
    evidence["vehicle_pixels"] = int(np.count_nonzero(np.isin(patch, [14, 15, 16])))
    blockers = [
        (np.linalg.norm(v.center - origin), actor)
        for actor, v in vehicles.items()
        if v.blocks(origin, box.center)
    ]
    evidence["blocker"] = min(blockers)[1] if blockers else None
    return evidence


def bind(candidates, people):
    # Only uncontested, strongly overlapping observations vote. IDs must be distinct.
    votes = {name: Counter() for name in people}
    for frame in candidates:
        for lens in next(iter(frame["people"].values()))["views"]:
            proposals = {}
            for name in people:
                matches = frame["people"][name]["views"][lens]["matches"]
                for code, (count, fraction) in matches.items():
                    if count >= 5 and fraction >= 0.8:
                        proposals.setdefault(code, []).append(name)
            for code, names in proposals.items():
                if len(names) == 1:
                    votes[names[0]][code] += 1
    mapping = {}
    for name, tally in votes.items():
        best = tally.most_common()
        check(
            best and best[0][1] >= 3 and (len(best) == 1 or best[0][1] > best[1][1]),
            f"No unique instance association for {name}: {tally}",
        )
        mapping[name] = best[0][0]
    check(len(set(mapping.values())) == len(people), "Two walkers bound to the same instance")
    return mapping, {name: dict(t) for name, t in votes.items()}


def events_for(rows, name, camera):
    def state(i):
        return rows[i]["people"][name]["views"][camera]["state"]

    groups = [(label, list(items)) for label, items in groupby(range(len(rows)), key=state)]

    # Allow a short interval of partial pixels at each visibility boundary.
    def flank(j, step):
        k = j + step
        while 0 <= k < len(groups) and groups[k][0] == "uncertain" and len(groups[k][1]) <= 10:
            k += step
        if 0 <= k < len(groups) and groups[k][0] == "visible" and len(groups[k][1]) >= 3:
            return groups[k][1]
        return []

    events = []
    for j, (label, indices) in enumerate(groups):
        if label != "occluded" or len(indices) < 3:
            continue

        before, after = flank(j, -1), flank(j, 1)
        if not before or not after:
            continue

        def joint(group):
            return [rows[i]["frame"] for i in group if rows[i]["people"][name]["hss_returns"] >= 3]

        pre, post = joint(before), joint(after)
        if pre and post:
            endpoints = lambda group: [rows[group[0]]["frame"], rows[group[-1]]["frame"]]
            events.append(
                {
                    "person": name,
                    "camera": camera,
                    "before": endpoints(before),
                    "hidden": endpoints(indices),
                    "after": endpoints(after),
                    "joint_before": pre[-1],
                    "joint_after": post[0],
                }
            )
    return events


def analyze(root):
    run = Recording(root)
    config = ConfigManager().load_config(run.root / "capture.yaml")
    decoded = validate_recording(run.root, config)
    check(
        run.meta["map"].rsplit("/", 1)[-1] == "Town10HD_Opt" and run.ipm and len(run.streams) == 6,
        "Expected six Town10HD fisheyes",
    )
    frames = [int(r["frame"]) for r in run.frames]
    times = np.array(run.times)
    check(
        len(frames) >= 400
        and np.all(np.diff(frames) == 1)
        and np.allclose(np.diff(times), 0.05, atol=1e-6, rtol=0),
        "Expected at least 20 seconds of consecutive 20 Hz frames",
    )
    rigs = run.root / run.actor
    people = run.meta["pedestrians"]["actors"]
    plans = {p["name"]: p for p in config["pedestrians"]["crossings"]}
    check(
        len(people) >= 2
        and set(people) == set(plans)
        and len({p["actor_id"] for p in people.values()}) == len(people),
        "Expected all configured walkers with unique IDs",
    )
    vehicle_ids = {}
    distances = {}
    vehicle_tracks = {}
    max_vehicle_position_error = 0.0
    max_vehicle_rotation_error = 0.0
    offsets = []

    def aligned(path):
        out = aligned_rows(path, frames, times)
        offsets.append(max(abs(float(r["timestamp"]) - t) for r, t in zip(out, times)))
        return out

    for a in config["actors"]:
        rig = run.root / a["name"]
        actor = json.loads((rig / "vehicle_metadata.json").read_text())["carla_actor_id"]
        vehicle_ids[a["name"]] = actor
        status = aligned(rig / "vehicle_status.csv")
        vehicle_tracks[actor] = status
        xy = np.array([[float(row[k]) for k in "xy"] for row in status])
        distances[a["name"]] = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
    tracks = {name: [] for name in people}
    track_file = inside(run.root, run.meta["pedestrians"]["trajectory_file"])
    with track_file.open(newline="") as file:
        for row in csv.DictReader(file):
            tracks[row["name"]].append(row)
    paths = {}
    polys = [np.array(p, "float32") for p in run.meta["pedestrians"]["map_crosswalks_xy"]]
    for name, rows in tracks.items():
        check(
            [int(r["frame"]) for r in rows] == frames
            and all(int(r["actor_id"]) == people[name]["actor_id"] for r in rows),
            f"Frame or identity mismatch: {name}",
        )
        offsets.append(max(abs(float(r["timestamp"]) - t) for r, t in zip(rows, times, strict=True)))
        xy = np.array([[float(row[k]) for k in "xy"] for row in rows])
        steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        plan = plans[name]
        errors = [
            float(np.linalg.norm(xy[i] - [plan[key][k] for k in "xy"]))
            for key, i in [("start", 0), ("goal", -1)]
        ]
        lane = [bool(int(row["driving_lane"])) for row in rows]
        crossing = sum(
            on and any(cv2.pointPolygonTest(p, tuple(pos), False) >= 0 for p in polys)
            for on, pos in zip(lane, xy)
        )
        paths[name] = {
            "actor_id": people[name]["actor_id"],
            "distance_m": float(steps.sum()),
            "crosswalk_lane_frames": crossing,
            "start_error_m": errors[0],
            "goal_error_m": errors[1],
            "continuous": bool(np.all(steps <= plan["speed_mps"] * np.diff(times) + 0.15)),
            "crossed": bool(
                max(errors) <= 1.5
                and np.linalg.norm(xy[-1] - xy[0]) >= 5
                and crossing
                and not lane[0]
                and not lane[-1]
                and int(rows[-1]["arrived"])
            ),
        }
    sensors = []
    for lens in run.streams:
        ref = Stream(rigs, lens.name.replace("fisheye_", "instance_"), "instance_segmentation")
        sensors.append((lens, ref, aligned(lens.folder / "poses.csv"), aligned(ref.folder / "poses.csv")))
    lidar = Stream(rigs, "hss_lidar", "hss_lidar")
    lidar_poses = aligned(lidar.folder / "poses.csv")
    indexes = list(run.root.glob("*/objects_index.csv"))
    check(len(indexes) == 1, "Expected one world object index")
    index = indexes[0]
    objects = aligned(index)
    rows = []
    for i, frame in enumerate(frames):
        entry = run.indices[frame]
        path = inside(index.parent, objects[i]["pkl_file"])
        check(path.name == f"{frame:010d}.pkl", "World path and frame disagree")
        with path.open("rb") as file:
            labels = WorldLabels(file).load()
        ids = {*vehicle_ids.values(), *(p["actor_id"] for p in people.values())}
        chosen = [obj for obj in labels if obj.carla_id in ids]
        check(
            len(chosen) == len(ids) and {obj.carla_id for obj in chosen} == ids,
            "Missing/ambiguous dynamic ID",
        )
        check(
            all(obj.frame == frame and abs(obj.timestamp - times[i]) <= 1e-6 for obj in chosen),
            "Stale world label",
        )
        lookup = {obj.carla_id: obj for obj in chosen}
        for actor, track in vehicle_tracks.items():
            rotation, position = pose(lookup[actor].transform.to_dict())
            expected_rotation, expected_position = pose(track[i])
            position_error = float(np.linalg.norm(position - expected_position))
            rotation_error = float(np.max(np.abs(rotation - expected_rotation)))
            check(position_error <= 0.01 and rotation_error <= 0.002,
                  f"Vehicle {actor}: trajectory/world disagree at {frame}")
            max_vehicle_position_error = max(max_vehicle_position_error, position_error)
            max_vehicle_rotation_error = max(max_vehicle_rotation_error, rotation_error)
        vehicles = {
            actor: Box.from_object(lookup[actor])
            for actor in vehicle_ids.values()
            if actor != vehicle_ids[run.actor]
        }
        lr, lp = pose(lidar_poses[i])
        points_world = lidar.read(entry) @ lr.T + lp
        boxes = {}
        row = {"frame": frame, "timestamp": times[i], "people": {}, "rgb_alignment": {}}
        for name, person in people.items():
            obj = lookup[person["actor_id"]]
            rot, loc = pose(obj.transform.to_dict())
            tr, tl = pose(tracks[name][i])
            check(
                obj.label_type == "pedestrian"
                and np.allclose(rot, tr, atol=0.002, rtol=0)
                and np.allclose(loc, tl, atol=0.01, rtol=0),
                f"{name}: snapshot/world disagree at {frame}",
            )
            box = boxes[name] = Box.from_object(obj)
            local = (points_world - box.center) @ box.axes
            hits = np.flatnonzero(
                np.all(np.abs(local) <= box.extent, axis=1) & (local[:, 2] > -box.extent[2] + 0.18)
            )
            target_lidar = (box.center - lp) @ lr
            row["people"][name] = {
                "xyz": box.center.tolist(),
                "lidar_xyz": target_lidar.tolist(),
                "hss_returns": len(hits),
                "hss_indices": hits.tolist(),
                "views": {},
            }
        for lens, ref, poses, refs in sensors:
            cam = pose(poses[i])
            rr, rp = pose(refs[i])
            check(
                np.linalg.norm(cam[1] - rp) < 0.02 and np.max(np.abs(cam[0] - rr)) < 0.002,
                f"{ref.name}: reference mount mismatch",
            )
            fx, px = lens.metadata["camera_info"], ref.metadata["camera_info"]
            raw = cv2.imread(str(inside(ref.folder, entry[ref.name + "_file"])), cv2.IMREAD_UNCHANGED)
            rgb_path = inside(lens.folder, entry[lens.name + "_file"])
            row["rgb_alignment"][lens.name] = rgb_boundary_alignment(raw, rgb_path, px, fx)
            pixels = instances(raw, px, fx)
            for name, box in boxes.items():
                row["people"][name]["views"][lens.name] = view(box, vehicles, cam, px, fx, raw, pixels)
        rows.append(row)
    boundary_summary = {}
    for lens in run.streams:
        measured = [r["rgb_alignment"][lens.name] for r in rows if r["rgb_alignment"][lens.name] is not None]
        boundary_summary[lens.name] = {
            "frames": len(measured),
            "median_px": (float(np.median([v["median_px"] for v in measured])) if measured else None),
            "mean_within_3px": (float(np.mean([v["within_3px"] for v in measured])) if measured else None),
        }
    mapping, votes = bind(rows, people)
    for row in rows:
        for name, data in row["people"].items():
            for v in data["views"].values():
                count, fraction = v.pop("matches").get(mapping[name], (0, 0.0))
                state = v.pop("coverage")
                if state == "common":
                    if count >= 5 and fraction >= 0.8:
                        state = "visible"
                    elif count == 0 and v["blocker"] is not None and v["vehicle_pixels"] >= 5:
                        state = "occluded"
                    else:
                        state = "uncertain"
                v.update(state=state, instance_pixels=count, in_box_fraction=round(fraction, 4))
    events = [e for name in people for lens in run.streams for e in events_for(rows, name, lens.name)]
    events.sort(key=lambda e: e["hidden"][1] - e["hidden"][0], reverse=True)
    by_frame = {r["frame"]: r for r in rows}
    name_by_id = {actor: name for name, actor in vehicle_ids.items()}
    for event in events:
        name = event["person"]
        camera = event["camera"]
        first, last = event["hidden"]
        hidden = [by_frame[frame]["people"][name] for frame in range(first, last + 1)]
        counts = [data["hss_returns"] for data in hidden]
        event["blockers"] = dict(Counter(name_by_id[data["views"][camera]["blocker"]] for data in hidden))
        event["hss_during_occlusion"] = {
            "min": min(counts),
            "max": max(counts),
            "zero_frames": counts.count(0),
        }
        event["relative_start_s"] = round(float(by_frame[first]["timestamp"] - times[0]), 6)
        event["duration_s"] = round((last - first + 1) * 0.05, 6)
    for name, path in paths.items():
        path["views"] = {
            lens.name: dict(Counter(r["people"][name]["views"][lens.name]["state"] for r in rows))
            for lens in run.streams
        }
    maximum_offset = float(max(offsets))
    checks = {
        "clock": maximum_offset <= 1e-6,
        "moving_ego": distances[run.actor] >= 10,
        "moving_traffic": any(d >= 5 for name, d in distances.items() if name != run.actor),
        "pedestrian_routes": all(p["crossed"] and p["continuous"] for p in paths.values()),
        "occlusion_and_joint_reappearance": bool(events),
    }
    return {
        "run": run.root.name,
        "config_sha256": run.meta["config_sha256"],
        "checks": checks,
        "decoded": decoded,
        "first_frame": frames[0],
        "last_frame": frames[-1],
        "samples": len(frames),
        "max_clock_offset_s": maximum_offset,
        "vehicles_m": distances,
        "max_vehicle_position_error_m": max_vehicle_position_error,
        "max_vehicle_rotation_matrix_error": max_vehicle_rotation_error,
        "vehicle_ids": vehicle_ids,
        "tracks": paths,
        "instance_ids": mapping,
        "association_votes": votes,
        "rgb_boundary_alignment": boundary_summary,
        "events": events,
        "frames": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    args = parser.parse_args()
    result = analyze(args.recording)
    report = args.recording / "occlusion_acceptance.json"
    with TemporaryDirectory(dir=report.parent, prefix=".occlusion-") as temp:
        fresh = Path(temp) / report.name
        fresh.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
        fresh.replace(report)
    print(json.dumps({k: v for k, v in result.items() if k != "frames"}, indent=2))
    return 0 if all(result["checks"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
