"""Audit a moving Town10HD crossing using world labels, paired cameras and HSS."""

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby, product
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from core.instances import instance_ids
from core.recording_index import indexed_file, inside
from core.recording_reader import RecordingReader
from core.types import WorldLabels
from core.verification import segment_summary, verify_recording
from core.verification.checks import check
from tools._surround_ipm import (
    SurroundIPM,
    fisheye_pixels,
    fisheyes,
    pose,
    preferred_actor,
    reference_rays,
    usable_angle,
)
from tools.quality.tables import (
    aligned_rows,
    consecutive_20hz,
    csv_rows,
    frame_keys,
    xy_track,
    xyz_points,
)


@dataclass(frozen=True)
class Camera:
    name: str
    folder: Path
    metadata: dict

    def image(self, entry, frame):
        return indexed_file(self.folder, entry[self.name + "_file"], frame, self.name)


def _surround_rig(run):
    meta = run.manifest
    check(
        (ego := preferred_actor(run.root, meta)) is not None,
        "Expected a vehicle with recorded sensors",
    )
    rig, names = inside(run.root, ego), fisheyes(meta, ego)
    check(
        meta["map"].rsplit("/", 1)[-1] == "Town10HD_Opt" and len(names) == 6,
        "Expected six Town10HD fisheyes",
    )
    lenses = [
        Camera(name, inside(rig, name), run.calibration(ego, name)) for name in names
    ]
    check(
        footprint := run.actor_metadata(ego).get("footprint_xy_m"),
        "Expected vehicle footprint for surround calibration",
    )
    # Apply the same optical, footprint and azimuth-gap checks as the IPM stitcher.
    SurroundIPM(lenses, footprint)
    return ego, lenses


def hss_xyz(folder, entry, frame):
    """Keep raw point order so report indices refer to the original PLY."""
    return xyz_points(indexed_file(folder, entry["hss_lidar_file"], frame, "hss_lidar"))


def project(rays, info):
    # projectPoints reflects rays in the rear hemisphere, so reject them explicitly.
    angles = np.arctan2(np.hypot(rays[:, 0], rays[:, 1]), rays[:, 2])
    uv = fisheye_pixels(rays, info)
    return uv, (angles < usable_angle(info)) & _inside_image(uv, info)


def _inside_image(uv, info):
    return np.all((uv >= 0) & (uv < [info["width"], info["height"]]), axis=-1)


SIGNS = np.array(list(product((-1, 1), repeat=3)))


@dataclass
class Box:
    center: np.ndarray
    axes: np.ndarray
    extent: np.ndarray

    @classmethod
    def from_object(cls, obj):
        (rot, origin), box = pose(obj.transform.to_dict()), obj.bounding_box
        return cls(
            origin + rot @ box.location.get_vector().ravel(),
            rot @ box.rotation.get_rotation_matrix(),
            box.extent.get_vector().ravel(),
        )

    def hss_hits(self, points):
        local = (points - self.center) @ self.axes
        return np.flatnonzero(
            np.all(np.abs(local) <= self.extent, axis=1)
            & (local[:, 2] > -self.extent[2] + 0.18)
        )

    def corners(self):
        return (SIGNS * self.extent) @ self.axes.T + self.center

    def blocks(self, origin, target):
        """Segment/OBB slab intersection, strictly in front of the target."""
        start, delta = (origin - self.center) @ self.axes, (target - origin) @ self.axes
        parallel = np.abs(delta) < 1e-9
        if parallel.all() or np.any(parallel & (np.abs(start) > self.extent)):
            return False
        active = ~parallel
        a = (-self.extent[active] - start[active]) / delta[active]
        b = (self.extent[active] - start[active]) / delta[active]
        return max(0.0, np.minimum(a, b).max()) < min(0.999, np.maximum(a, b).min())


def instances(raw, ref, lens):
    """Reproject the pixels of each pedestrian instance to its paired fisheye."""
    y, x = np.where(raw[:, :, 2] == 12)
    codes, rays = instance_ids(raw[y, x]), reference_rays(x, y, ref)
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
    (y1, x1), (y2, x2) = (
        np.nonzero(np.diff(raw[::stride, ::stride, 2], axis=d)) for d in (1, 0)
    )
    x, y = np.r_[x1 + 0.5, x2] * stride, np.r_[y1, y2 + 0.5] * stride
    if not len(x):
        return None
    uv, valid = project(reference_rays(x, y, ref), lens)
    uv = np.unique(np.rint(uv[valid]).astype(int), axis=0)
    uv = uv[_inside_image(uv, lens)]
    if not len(uv):
        return None
    distances = cv2.distanceTransform(255 - cv2.Canny(gray, 35, 90), cv2.DIST_L2, 3)[
        uv[:, 1], uv[:, 0]
    ]
    return dict(
        samples=len(uv),
        median_px=round(float(np.median(distances)), 3),
        within_3px=round(float(np.mean(distances <= 3)), 4),
    )


def pinhole(rays, ref):
    return rays[..., :2] / rays[..., 2, None] * [ref["fx"], ref["fy"]] + [
        ref["cx"] - 0.5,
        ref["cy"] - 0.5,
    ]


def view(box, vehicles, camera, ref, lens, raw, pixels):
    rot, origin = camera
    rays = (box.corners() - origin) @ rot
    uv, valid = project(rays, lens)
    evidence = {"coverage": "outside" if not np.any(valid) else "edge", "matches": {}}
    if not np.all(valid):
        return evidence
    hull = cv2.convexHull(uv.astype("float32")).reshape(-1, 2)
    evidence["hull"] = hull.round(2).tolist()
    uv_ref = pinhole(rays, ref)
    if not _inside_image(uv_ref, ref).all():
        evidence["coverage"] = "reference_edge"
        return evidence
    evidence["coverage"] = "common"
    for code, (points, count) in pixels.items():
        # cv2.convexHull returns counterclockwise vertices in image XY.
        within = np.ones(len(points), dtype=bool)
        for a, b in zip(hull, np.roll(hull, -1, axis=0)):
            within &= (b[0] - a[0]) * (points[:, 1] - a[1]) >= (b[1] - a[1]) * (
                points[:, 0] - a[0]
            )
        evidence["matches"][code] = (count, int(within.sum()) / count)
    x, y = np.rint(pinhole((box.center - origin) @ rot, ref)).astype(int)
    patch = raw[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2, 2]
    evidence["vehicle_pixels"] = int(np.count_nonzero(np.isin(patch, [14, 15, 16])))
    blockers = (
        (np.linalg.norm(v.center - origin), actor)
        for actor, v in vehicles.items()
        if v.blocks(origin, box.center)
    )
    evidence["blocker"] = min(blockers, default=(None, None))[1]
    return evidence


def winner(tally):
    top = tally.most_common(2)
    if top and top[0][1] >= 3 and (len(top) == 1 or top[0][1] > top[1][1]):
        return top[0][0]


def _strong_match(count, fraction):
    return count >= 5 and fraction >= 0.8


def bind(candidates, people):
    # Only uncontested, strongly overlapping observations vote. IDs must be distinct.
    votes = {name: Counter() for name in people}
    for frame in candidates:
        observations = frame["people"]
        for lens in next(iter(observations.values()))["views"]:
            proposals = defaultdict(list)
            for name in people:
                matches = observations[name]["views"][lens]["matches"]
                for code, match in matches.items():
                    if _strong_match(*match):
                        proposals[code].append(name)
            for code, names in proposals.items():
                if len(names) == 1:
                    votes[names[0]][code] += 1
    mapping = {name: winner(tally) for name, tally in votes.items()}
    for name, code in mapping.items():
        check(
            code is not None,
            f"No unique instance association for {name}: {votes[name]}",
        )
    check(
        len(set(mapping.values())) == len(people),
        "Two walkers bound to the same instance",
    )
    return mapping, {name: dict(t) for name, t in votes.items()}


def events_for(rows, name, camera):
    def state(row):
        return row["people"][name]["views"][camera]["state"]

    groups = [(label, list(items)) for label, items in groupby(rows, key=state)]

    def flank(j, step):
        # A brief interval of partial pixels can border an otherwise visible segment.
        k = j + step
        if (
            0 <= k < len(groups)
            and groups[k][0] == "uncertain"
            and len(groups[k][1]) <= 10
        ):
            k += step
        if 0 <= k < len(groups):
            state, group = groups[k]
            if state == "visible" and len(group) >= 3:
                return group
        return []

    def joint(group):
        return [r["frame"] for r in group if r["people"][name]["hss_returns"] >= 3]

    def endpoints(group):
        return [group[0]["frame"], group[-1]["frame"]]

    events = []
    for j, (label, hidden) in enumerate(groups):
        if label != "occluded" or len(hidden) < 3:
            continue
        before, after = flank(j, -1), flank(j, 1)
        pre, post = joint(before), joint(after)
        if pre and post:
            event = dict(
                person=name,
                camera=camera,
                before=endpoints(before),
                hidden=endpoints(hidden),
                after=endpoints(after),
                joint_before=pre[-1],
                joint_after=post[0],
            )
            events.append(event)
    return events


def _steps(xy):
    return np.linalg.norm(np.diff(xy, axis=0), axis=1)


def _classify_view(v, code):
    """A missing mask counts as occlusion only with a world blocker and vehicle pixels."""
    count, fraction = v.pop("matches").get(code, (0, 0.0))
    state = v.pop("coverage")
    if state == "common":
        if _strong_match(count, fraction):
            state = "visible"
        elif not count and v["blocker"] is not None and v["vehicle_pixels"] >= 5:
            state = "occluded"
        else:
            state = "uncertain"
    v.update(state=state, instance_pixels=count, in_box_fraction=round(fraction, 4))
    return state


def _crossing(rows, plan, actor_id, polys, times):
    xy = xy_track(rows)
    steps = _steps(xy)
    errors = [
        float(np.linalg.norm(xy[i] - [plan[key][k] for k in "xy"]))
        for key, i in [("start", 0), ("goal", -1)]
    ]
    lane = [bool(int(row["driving_lane"])) for row in rows]
    crossing = sum(
        on and any(cv2.pointPolygonTest(p, tuple(pos), False) >= 0 for p in polys)
        for on, pos in zip(lane, xy)
    )
    crossed = (
        max(errors) <= 1.5
        and np.linalg.norm(xy[-1] - xy[0]) >= 5
        and crossing
        and not lane[0]
        and not lane[-1]
        and int(rows[-1]["arrived"])
    )
    return dict(
        actor_id=actor_id,
        distance_m=float(steps.sum()),
        crosswalk_lane_frames=crossing,
        start_error_m=errors[0],
        goal_error_m=errors[1],
        continuous=bool(np.all(steps <= plan["speed_mps"] * np.diff(times) + 0.15)),
        crossed=bool(crossed),
    )


def _occlusions(rows, people, lenses, vehicle_ids):
    events = []
    for name, lens in product(people, lenses):
        events.extend(events_for(rows, name, lens.name))

    events.sort(key=lambda e: e["hidden"][1] - e["hidden"][0], reverse=True)
    by_frame = {r["frame"]: r for r in rows}
    name_by_id = {actor: name for name, actor in vehicle_ids.items()}
    for event in events:
        name, camera, (first, last) = event["person"], event["camera"], event["hidden"]
        hidden = [by_frame[frame]["people"][name] for frame in range(first, last + 1)]
        counts = [data["hss_returns"] for data in hidden]
        event["blockers"] = dict(
            Counter(name_by_id[data["views"][camera]["blocker"]] for data in hidden)
        )
        event["hss_during_occlusion"] = dict(
            min=min(counts), max=max(counts), zero_frames=counts.count(0)
        )
        event["relative_start_s"] = round(
            float(by_frame[first]["timestamp"] - rows[0]["timestamp"]), 6
        )
        event["duration_s"] = round((last - first + 1) * 0.05, 6)
    return events


def _dynamic_objects(path, ids, frame, timestamp):
    with path.open("rb") as file:
        chosen = [obj for obj in WorldLabels(file).load() if obj.carla_id in ids]
    objects = {obj.carla_id: obj for obj in chosen}
    valid_ids = len(chosen) == len(ids) and objects.keys() == ids
    check(valid_ids, "Missing/ambiguous dynamic ID")
    current = all(
        o.frame == frame and abs(o.timestamp - timestamp) <= 1e-6 for o in chosen
    )
    check(current, "Stale world label")
    return objects


def analyze(root):
    """Measure natural occlusion using synchronized images, labels, tracks and point clouds."""
    root = Path(root)
    verification = verify_recording(root)
    check(verification["passed"], verification["error"])
    decoded, run = segment_summary(verification)["decoded"], RecordingReader(root)
    config, meta, (ego, lenses) = run.config, run.manifest, _surround_rig(run)
    master = run.root / "master_index.csv"
    frames, times = frame_keys(csv_rows(master), master)
    times = np.array(times)
    check(
        len(frames) >= 400 and consecutive_20hz(frames, times),
        "Expected at least 20 seconds of consecutive 20 Hz frames",
    )
    rig = inside(run.root, ego)
    indices = aligned_rows(rig / "sensor_index.csv", frames, times)
    plans = {p["name"]: p for p in config.get("pedestrians", {}).get("crossings", [])}
    check(
        plans and not config["pedestrians"].get("count"),
        "Town10HD crossing QA requires explicit crossings only. Use verify_recording.py for random traffic.",
    )
    people = meta["pedestrians"]["actors"]
    check(
        len(people) >= 2
        and set(people) == set(plans)
        and len({p["actor_id"] for p in people.values()}) == len(people),
        "Expected all configured walkers with unique IDs",
    )
    vehicle_ids, distances, vehicle_tracks, offsets = {}, {}, {}, []
    max_position_error = max_rotation_error = 0.0

    def clock_offset(rows):
        return max(
            abs(float(r["timestamp"]) - t) for r, t in zip(rows, times, strict=True)
        )

    def aligned(path):
        rows = aligned_rows(path, frames, times)
        offsets.append(clock_offset(rows))
        return rows

    for a in config["actors"]:
        name = a["name"]
        actor = vehicle_ids[name] = run.actor_metadata(name)["carla_actor_id"]
        status = aligned(inside(run.root, name) / "vehicle_status.csv")
        vehicle_tracks[actor] = status
        distances[name] = float(_steps(xy_track(status)).sum())

    pedestrians = meta["pedestrians"]
    tracks = {name: [] for name in people}
    track_file = inside(run.root, pedestrians["trajectory_file"])
    with track_file.open(newline="") as file:
        for row in csv.DictReader(file):
            tracks[row["name"]].append(row)
    paths = {}
    polys = [np.array(p, "float32") for p in pedestrians["map_crosswalks_xy"]]
    for name, rows in tracks.items():
        actor_id = people[name]["actor_id"]
        check(
            [int(r["frame"]) for r in rows] == frames
            and all(int(r["actor_id"]) == actor_id for r in rows),
            f"Frame or identity mismatch: {name}",
        )
        offsets.append(clock_offset(rows))
        paths[name] = _crossing(rows, plans[name], actor_id, polys, times)
    sensors = []
    for lens in lenses:
        name = lens.name.replace("fisheye_", "instance_")
        ref = Camera(name, inside(rig, name), run.calibration(ego, name))
        poses = aligned(lens.folder / "poses.csv")
        refs = aligned(ref.folder / "poses.csv")
        sensors.append((lens, ref, poses, refs))
    lidar = inside(rig, "hss_lidar")
    lidar_poses = aligned(lidar / "poses.csv")
    indexes = list(run.root.glob("*/objects_index.csv"))
    check(len(indexes) == 1, "Expected one world object index")
    index = indexes[0]
    objects, rows = aligned(index), []
    # Bind world IDs before using geometry. Pixel IDs are associated separately below.
    ids = {*vehicle_ids.values(), *(p["actor_id"] for p in people.values())}
    for i, frame in enumerate(frames):
        entry, path = indices[i], inside(index.parent, objects[i]["pkl_file"])
        check(path.name == f"{frame:010d}.pkl", "World path and frame disagree")
        lookup = _dynamic_objects(path, ids, frame, times[i])
        for actor, track in vehicle_tracks.items():
            rotation, position = pose(lookup[actor].transform.to_dict())
            r, p = pose(track[i])
            position_error = float(np.linalg.norm(position - p))
            rotation_error = float(np.max(np.abs(rotation - r)))
            check(
                position_error <= 0.01 and rotation_error <= 0.002,
                f"Vehicle {actor}: trajectory/world disagree at {frame}",
            )
            max_position_error = max(max_position_error, position_error)
            max_rotation_error = max(max_rotation_error, rotation_error)
        vehicles = {
            k: Box.from_object(lookup[k])
            for k in vehicle_ids.values()
            if k != vehicle_ids[ego]
        }
        lr, lp = pose(lidar_poses[i])
        points_world = hss_xyz(lidar, entry, frame) @ lr.T + lp
        boxes = {}
        row = dict(frame=frame, timestamp=times[i], people={}, rgb_alignment={})
        for name, person in people.items():
            obj = lookup[person["actor_id"]]
            (rot, loc), (tr, tl) = pose(obj.transform.to_dict()), pose(tracks[name][i])
            check(
                obj.label_type == "pedestrian"
                and np.allclose(rot, tr, atol=0.002, rtol=0)
                and np.allclose(loc, tl, atol=0.01, rtol=0),
                f"{name}: snapshot/world disagree at {frame}",
            )
            box = boxes[name] = Box.from_object(obj)
            hits = box.hss_hits(points_world)
            row["people"][name] = dict(
                xyz=box.center.tolist(),
                lidar_xyz=((box.center - lp) @ lr).tolist(),
                hss_returns=len(hits),
                hss_indices=hits.tolist(),
                views={},
            )
        for lens, ref, poses, refs in sensors:
            cam, (rr, rp) = pose(poses[i]), pose(refs[i])
            check(
                np.linalg.norm(cam[1] - rp) < 0.02
                and np.max(np.abs(cam[0] - rr)) < 0.002,
                f"{ref.name}: reference mount mismatch",
            )
            fx, px = lens.metadata["camera_info"], ref.metadata["camera_info"]
            raw = cv2.imread(str(ref.image(entry, frame)), cv2.IMREAD_UNCHANGED)
            rgb = lens.image(entry, frame)
            row["rgb_alignment"][lens.name] = rgb_boundary_alignment(raw, rgb, px, fx)
            pixels = instances(raw, px, fx)
            for name, box in boxes.items():
                row["people"][name]["views"][lens.name] = view(
                    box, vehicles, cam, px, fx, raw, pixels
                )
        rows.append(row)
    boundary_summary = {}
    for lens in lenses:
        measured = [
            item for r in rows if (item := r["rgb_alignment"][lens.name]) is not None
        ]

        def summary(key, reduce):
            return float(reduce([v[key] for v in measured])) if measured else None

        boundary_summary[lens.name] = dict(
            frames=len(measured),
            median_px=summary("median_px", np.median),
            mean_within_3px=summary("within_3px", np.mean),
        )
    mapping, votes = bind(rows, people)
    for path in paths.values():
        path["views"] = {lens.name: {} for lens in lenses}
    for row in rows:
        for name, data in row["people"].items():
            for camera, view_data in data["views"].items():
                state = _classify_view(view_data, mapping[name])
                counts = paths[name]["views"][camera]
                counts[state] = counts.get(state, 0) + 1
    events = _occlusions(rows, people, lenses, vehicle_ids)
    maximum_offset = float(max(offsets))
    checks = dict(
        clock=maximum_offset <= 1e-6,
        moving_ego=distances[ego] >= 10,
        moving_traffic=any(d >= 5 for name, d in distances.items() if name != ego),
        pedestrian_routes=all(p["crossed"] and p["continuous"] for p in paths.values()),
        occlusion_and_joint_reappearance=bool(events),
    )
    return dict(
        run=run.root.name,
        config_sha256=meta["config_sha256"],
        checks=checks,
        decoded=decoded,
        first_frame=frames[0],
        last_frame=frames[-1],
        samples=len(frames),
        max_clock_offset_s=maximum_offset,
        vehicles_m=distances,
        max_vehicle_position_error_m=max_position_error,
        max_vehicle_rotation_matrix_error=max_rotation_error,
        vehicle_ids=vehicle_ids,
        tracks=paths,
        instance_ids=mapping,
        association_votes=votes,
        rgb_boundary_alignment=boundary_summary,
        events=events,
        frames=rows,
    )


def audit(root):
    """Publish the compact per-frame report after the entire analysis succeeds."""
    root = Path(root)
    result, report = analyze(root), root / "occlusion_acceptance.json"
    with TemporaryDirectory(dir=report.parent, prefix=".occlusion-") as temp:
        fresh = Path(temp) / report.name
        fresh.write_text(
            json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
        )
        fresh.replace(report)
    return result
