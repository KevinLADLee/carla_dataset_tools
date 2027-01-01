"""Audit first visible frames with the recorded ray hits and raw CARLA instance masks."""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import groupby, pairwise, takewhile
from pathlib import Path

import cv2
import numpy as np

from config.config_manager import ConfigManager
from core.batch_plan import atomic_json
from core.frame_sources import file_sha256
from core.instances import instance_ids
from core.recording_index import indexed_file, inside
from core.types import WorldLabels
from core.verification.checks import check, check_visibility_rays, invalid_constant
from core.verification.visibility import recorded_probes
from tools.quality.tables import aligned_rows, consecutive_20hz, csv_rows
from tools.quality.town10hd import ego_vehicle
from tools.quality.trajectory import SIGNS, Box, hss_xyz, pinhole, pose, winner

VISIBILITY = Path(__file__).resolve().parents[2] / "config/rendering/visibility.ini"
VEHICLE_TAGS = {14, 15, 16, 17, 18, 19}
EDGES = np.argwhere(np.count_nonzero(SIGNS[:, None] != SIGNS, axis=2) == 1)


def audit_stream_clocks(run, *, config=None, master_rows=None):
    """Check each sensor's own frame order, membership and timing against the master clock."""
    if master_rows is None:
        master_rows = csv_rows(run / "master_index.csv")
    master = {int(row["frame"]): float(row["timestamp"]) for row in master_rows}
    check(
        master and len(master) == len(master_rows), "Empty or duplicate master frames"
    )
    summary = {}
    if config is None:
        config = ConfigManager().load_recording(run)
    ego = ego_vehicle(config)
    for sensor in ego["sensors"]:
        name = sensor["name"]
        rows = csv_rows(run / ego["name"] / name / "poses.csv")
        frames = [int(row["frame"]) for row in rows]
        unique = set(frames)
        offsets = [
            abs(float(r["timestamp"]) - master[f])
            for r, f in zip(rows, frames)
            if f in master
        ]
        errors = dict(
            missing=len(master.keys() - unique),
            duplicates=len(frames) - len(unique),
            unexpected=len(unique - master.keys()),
            out_of_order=sum(b < a for a, b in pairwise(frames)),
        )
        stats = dict(
            samples=len(rows), **errors, max_clock_offset_s=max(offsets, default=None)
        )
        valid_time = offsets and all(math.isfinite(d) and d <= 1e-6 for d in offsets)
        check(
            not any(errors.values()) and valid_time,
            f"{name} failed the per-stream clock check: {stats}",
        )
        summary[name] = stats
    return summary


def raster_box(box, camera_pose, intr):
    rot, origin = pose(camera_pose)
    corners, near = (box.corners() - origin) @ rot, 0.05
    front = corners[:, 2] >= near
    if not np.any(front):
        return np.s_[:0, :0]
    points = corners[front]
    if not np.all(front):
        # Clip the twelve OBB edges to the camera near plane before dividing by depth.
        start, end = EDGES.T
        crossing = front[start] & ~front[end]
        a, b = corners[start[crossing]], corners[end[crossing]]
        ratio = (near - a[:, 2:]) / (b[:, 2:] - a[:, 2:])
        points = np.vstack((points, a + (b - a) * ratio))
    xy, size = pinhole(points, intr), [int(intr["width"]), int(intr["height"])]
    low = np.clip(np.floor(xy.min(axis=0)).astype(int) - 2, 0, size)
    high = np.clip(np.ceil(xy.max(axis=0)).astype(int) + 3, 0, size)
    return np.s_[low[1] : high[1], low[0] : high[0]]


def measure(camera_image, obs, obj, camera_pose, intr, code):
    ids, tags = camera_image
    expected = {12} if obj.label_type == "pedestrian" else VEHICLE_TAGS
    region = raster_box(Box.from_object(obj), camera_pose, intr)
    # Count discrete image samples, even when several physical sites round to the same pixel.
    rays = {(u, v): (label, contained) for u, v, label, contained, *_ in obs["rays"]}
    hits = [
        (u, v)
        for (u, v), (label, contained) in rays.items()
        if contained and label in expected
    ]
    blocked = sum(
        label in VEHICLE_TAGS and not contained for label, contained in rays.values()
    )
    geometry = "uncertain" if rays else "outside"
    if len(hits) >= 2:
        geometry = "visible"
    elif len(rays) >= 3 and len(rays) == blocked:
        geometry = "blocked"
    votes = Counter(int(ids[v, u]) for u, v in hits if int(tags[v, u]) in expected)
    proposal = None
    if geometry == "visible" and votes:
        candidate, n = votes.most_common(1)[0]
        if n >= 2 and n > len(hits) / 2:
            selected = ids == candidate
            in_box = np.count_nonzero(selected[region])
            if in_box >= 5 and in_box >= 0.8 * np.count_nonzero(selected):
                proposal = candidate
    pixels = image_pixels = 0
    if code is not None:
        pixels = int(
            np.count_nonzero(np.isin(tags[region][ids[region] == code], list(expected)))
        )
        image_pixels = int(np.count_nonzero(ids == code))
    return dict(
        geometry=geometry,
        rays=len(rays),
        target_hits=len(hits),
        blocker_hits=blocked,
        instance=code,
        pixels=pixels,
        image_pixels=image_pixels,
        labelled_hits=votes.get(code, 0),
        proposal=proposal,
    )


def add_camera_votes(candidates, proposals):
    """An overlap in one view must neither vote twice nor veto a clear second viewpoint."""
    for candidate, targets in candidates.items():
        if len(targets) == 1:
            proposals[targets[0]].add(candidate)


def bind_frame(proposals, codes, evidence):
    """Count distinct world frames, not cameras. Reject ambiguous or already assigned codes."""
    owners = defaultdict(list)
    for target, candidates in proposals.items():
        if target not in codes and len(candidates) == 1:
            owners[next(iter(candidates))].append(target)
    for candidate, targets in owners.items():
        if candidate in codes.values() or len(targets) != 1:
            continue
        (target,) = targets
        evidence[target][candidate] += 1
        if winner(evidence[target]) == candidate:
            codes[target] = candidate


def reappearance(rows, before, begin, end):
    current, hidden = rows[end], rows[begin:end]

    def blocked(row):
        return row["geometry"] == "blocked" and row["image_pixels"] == 0

    longest = max(
        (len(list(g)) for full, g in groupby(hidden, blocked) if full), default=0
    )
    absent = max(
        (i for i in range(begin, end) if rows[i]["image_pixels"] == 0), default=None
    )
    first_pixel = None
    if absent is not None:
        in_view = takewhile(
            lambda row: row["geometry"] != "outside", rows[absent + 1 :]
        )
        first_pixel = next((row["frame"] for row in in_view if row["pixels"]), None)
    return dict(
        {k: current[k] for k in ("camera", "target", "kind", "actor_id", "instance")},
        before=before,
        blocked_from=rows[begin]["frame"],
        complete_hidden_ticks=longest,
        first_geometry=current["frame"],
        first_pixel=first_pixel,
        delay_ticks=None if first_pixel is None else first_pixel - current["frame"],
        pixels_on_reappearance=current["pixels"],
        matching_probe_pixels=current["labelled_hits"],
    )


def transitions(rows):
    """Keep partial silhouettes in the report, but qualify only full disappearances for acceptance."""
    events, before, begin, blocked_count = [], None, None, 0
    for i, row in enumerate(rows):
        state = row["geometry"]
        if state == "blocked":
            blocked_count += 1
            if before is not None and blocked_count == 3 and begin is None:
                begin = i - 2
            continue
        blocked_count = 0
        if state == "outside":
            before = begin = None
        if state == "visible":
            if begin is not None:
                events.append(reappearance(rows, before, begin, i))
                before = begin = None
            if (
                row["instance"] is not None
                and row["pixels"] > 0
                and row["labelled_hits"] > 0
            ):
                before = row["frame"]
    return events


def audit(root, expected_frames=480):
    """Write the geometry report, preserving every complete event, including failures."""
    root = root.resolve()
    meta = json.loads((root / "dataset_info.json").read_text())
    check(
        meta.get("status") == "complete"
        and meta.get("server_version") == meta.get("client_version") == "1.0",
        "Expected a complete CARLA 1.0 run",
    )
    check(
        file_sha256(root / "capture.yaml") == meta["config_sha256"],
        "YAML hash mismatch",
    )
    config = ConfigManager().load_recording(root)
    groups = recorded_probes(config, meta)
    check(
        groups,
        "Missing visibility probes. Use tools/occlusion_qa.py to record physical rays.",
    )
    rays_file = inside(root, meta["visibility_reference"])
    check(rays_file.is_file(), f"Missing visibility rays: {rays_file}")
    renderer = json.loads((root / "render_server.json").read_text())
    ini = (root / "Engine.ini").read_bytes()
    check(
        renderer["mode"] in ("stock", "capture") and renderer == meta["renderer"],
        "Wrong render mode",
    )
    check(
        hashlib.sha256(ini).hexdigest() == renderer["sha256"], "Renderer hash mismatch"
    )
    capture = renderer["mode"] == "capture"
    expected = VISIBILITY.read_bytes() if capture else b"[SystemSettings]\n"
    check(ini == expected, "Wrong renderer configuration")
    master = csv_rows(root / "master_index.csv")
    frames = [int(r["frame"]) for r in master]
    times = [float(r["timestamp"]) for r in master]
    check(
        frames and len(frames) == expected_frames and consecutive_20hz(frames, times),
        "Unexpected master frames",
    )
    streams = audit_stream_clocks(root, config=config, master_rows=master)
    (world_index,) = root.glob("*/objects_index.csv")

    def aligned(path):
        return aligned_rows(path, frames, times)

    world = aligned(world_index)

    def labels(i, frame):
        path = indexed_file(world_index.parent, world[i]["pkl_file"], frame, "world")
        with path.open("rb") as file:
            return WorldLabels(file).load()

    cameras, expected_ids = {}, {}
    # Poses belong to individual cameras. Index rows are shared across each rig.
    indices = {}
    people = meta.get("pedestrians", {}).get("actors", {})
    for name, *targets in groups:
        (rig, camera), folder = name.split("/"), inside(root, name)
        (header,) = csv_rows(folder / "camera_info.csv")
        intr = {k: float(v) for k, v in header.items()}
        poses = aligned(folder / "poses.csv")
        if rig not in indices:
            indices[rig] = aligned(root / rig / "sensor_index.csv")
        cameras[name] = folder, camera, poses, intr, indices[rig]
        for target in targets:
            if target in expected_ids:
                continue
            if target in people:
                expected_ids[target] = people[target]["actor_id"]
            else:
                vehicle = inside(root, target) / "vehicle_metadata.json"
                expected_ids[target] = json.loads(vehicle.read_text())["carla_actor_id"]
    codes, locked_at = {}, {}
    evidence = defaultdict(Counter)
    collected = defaultdict(list)
    with rays_file.open() as lines:
        for i, frame in enumerate(frames):
            check(line := next(lines, None), f"{frame}: missing visibility sample")
            sample = json.loads(line, parse_constant=invalid_constant)
            check(
                sample["frame"] == frame
                and abs(sample["timestamp"] - times[i]) <= 1e-6,
                f"{frame}: stale probes",
            )
            check(
                set(sample["cameras"]) == set(cameras), f"{frame}: missing probe camera"
            )
            objects = {
                obj.carla_id: obj
                for obj in labels(i, frame)
                if obj.carla_id in expected_ids.values()
            }
            check(
                len(objects) == len(expected_ids),
                f"{frame}: missing or duplicate world target ID",
            )
            proposals = defaultdict(set)
            for name, *targets in groups:
                folder, camera, poses, intr, index = cameras[name]
                path = indexed_file(folder, index[i][camera + "_file"], frame, camera)
                raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                check(
                    raw is not None and raw.shape == (intr["height"], intr["width"], 4),
                    f"{frame}: bad raw image",
                )
                decoded = instance_ids(raw), raw[:, :, 2]
                h, w = raw.shape[:2]
                entries = sample["cameras"][name]
                check(set(entries) == set(targets), f"{frame}: missing probe target")
                candidates = defaultdict(list)
                for target in targets:
                    obs, actor_id = entries[target], expected_ids[target]
                    obj = objects[actor_id]
                    label = f"{frame}: {name}/{target}"
                    check_visibility_rays(obs.get("rays"), w, h, label)
                    check(
                        obs["actor_id"] == actor_id
                        and obj.frame == frame
                        and abs(obj.timestamp - times[i]) <= 1e-6,
                        f"{frame}: world identity or clock mismatch for {target}",
                    )
                    code = codes.get(target)
                    result = measure(decoded, obs, obj, poses[i], intr, code)
                    if (proposal := result["proposal"]) is not None:
                        candidates[proposal].append(target)
                    row = dict(frame=frame, timestamp=times[i], camera=name)
                    row.update(target=target, actor_id=actor_id, kind=obj.label_type)
                    row.update(result)
                    collected[name, target].append(row)
                add_camera_votes(candidates, proposals)
            # Do not let a new binding influence evidence already measured in this frame.
            bind_frame(proposals, codes, evidence)
            for target in codes:
                locked_at.setdefault(target, frame)
        check(
            next(lines, None) is None,
            "Unexpected visibility sample after last master frame",
        )
    check(
        any(row["rays"] for seq in collected.values() for row in seq),
        "No physical rays in visibility samples",
    )
    events = [event for seq in collected.values() for event in transitions(seq)]
    ego = root / "ego_vehicle"
    lidar = inside(ego, "hss_lidar")
    lidar_poses = aligned(lidar / "poses.csv")
    lidar_index = indices.get(ego.name) or aligned(ego / "sensor_index.csv")
    for event in events:
        frame, i = event["first_geometry"], event["first_geometry"] - frames[0]
        rotation, center = pose(lidar_poses[i])
        points = hss_xyz(lidar, lidar_index[i], frame) @ rotation.T + center
        box = Box.from_object(
            next(obj for obj in labels(i, frame) if obj.carla_id == event["actor_id"])
        )
        event["hss_points_in_box"] = len(box.hss_hits(points))
    complete = [event for event in events if event["complete_hidden_ticks"] >= 3]
    report = dict(
        mode=renderer["mode"],
        config_sha256=meta["config_sha256"],
        frames=[frames[0], frames[-1]],
        streams=streams,
        instance_ids=codes,
        binding_frames=locked_at,
        events=events,
        cases=len(complete),
        unbound_targets=sorted(set(expected_ids) - codes.keys()),
        geometry_counts=dict(
            Counter(r["geometry"] for seq in collected.values() for r in seq)
        ),
        both_types={event["kind"] for event in complete} == {"vehicle", "pedestrian"},
        misses=[
            event
            for event in complete
            if event["pixels_on_reappearance"] == 0
            or event["matching_probe_pixels"] == 0
        ],
    )
    with (root / "reappearance_frames.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=next(iter(collected.values()))[0])
        writer.writeheader()
        for seq in collected.values():
            writer.writerows(seq)
    atomic_json(root / "reappearance.json", report)
    return report
