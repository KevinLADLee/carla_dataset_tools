"""Check one CARLA 1.0 recording against its request, indices and world state."""

import json
import math
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np

from config.traffic import vehicle_population
from core.frame_sources import (
    SOURCE_INDEX,
    check_source,
    file_sha256,
    frame_source,
    source_summary,
)
from core.geometry import POSE_FIELDS, pose_components
from core.recording_index import complete_row, inside, same_time
from core.recording_reader import RecordingReader, index_rows

from .cameras import CAMERA_TYPES, validate_camera
from .checks import (
    check,
    check_visibility_rays,
    compare_attribute,
    finite_number,
    invalid_constant,
)
from .nonvisual import validate_nonvisual
from .population import is_actor_id, population_ids
from .visibility import recorded_probes, target_types


def _pose(row, label):
    try:
        return pose_components(row)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{label}: invalid pose ({exc})") from exc


def _world_pose(row, obj, label):
    rotation, location = _pose(row, label)
    pose = obj.transform
    check(
        math.dist(location, pose.location.get_vector().ravel()) < 0.001
        and np.max(np.abs(rotation - pose.rotation.get_rotation_matrix())) < 1e-4,
        f"{label}: pose differs from world",
    )
    return rotation, location


def _spawn_pose(point, label):
    # YAML and poses.csv share right-handed coordinates. Omitted components
    # default to zero at spawn, unlike mandatory measured CSV components.
    return _pose({k: point.get(k, 0.0) for k in POSE_FIELDS}, label)


def _roadside_pose(actor, metadata):
    point = actor["spawn_point"]
    if isinstance(point, dict):
        return _spawn_pose(point, actor["name"])
    # An integer spawn index needs the recorded CARLA (left-handed) transform.
    check(
        metadata.get("coordinate_system") == "carla_world_left_handed",
        f"{actor['name']}: missing CARLA roadside transform",
    )
    pose = {**metadata["location"], **metadata["rotation"]}
    for field in ("y", "pitch", "yaw"):
        pose[field] = -pose[field]
    return _pose(pose, actor["name"])


def _verify_plan(run, report):
    meta, config = run.manifest, run.config
    overrides = meta.get("config_overrides", {})
    check(
        not overrides
        or (meta["config_source"] == "profile" and set(overrides) == {"recording.map"}),
        f"Unexpected recording overrides {overrides}",
    )
    if overrides:
        report["warnings"].append(f"Profile map override: {overrides['recording.map']}")
    check(
        math.isclose(
            meta["frame_rate"] * config["world_settings"]["fixed_delta_seconds"], 1
        ),
        "Frame rate differs from request",
    )
    check(
        meta["weather"] == config["recording"].get("weather", "default"),
        "Weather differs from request",
    )
    check(run.sensors.keys() == meta["actors"].keys(), "Missing or unexpected actors")
    vehicle_ids, mounts, fixed_poses = {}, {}, {}
    for actor in config["actors"]:
        parent = actor["name"]
        if actor["type"].startswith("vehicle."):
            vehicle_ids[parent] = run.actor_metadata(parent)["carla_actor_id"]
        elif (
            "index_checkpoint" in meta
            or (run.root / parent / "infrastructure_metadata.json").exists()
        ):
            fixed_poses[parent] = _roadside_pose(actor, run.actor_metadata(parent))
        else:
            # Early CARLA 1.0 captures did not persist the virtual RSU metadata.
            report["warnings"].append(
                f"{parent}: no RSU metadata in pre-checkpoint recording"
            )
        for spec in actor.get("sensors", []):
            name = spec["name"]
            key = f"{parent}/{name}"
            calibration = run.calibration(parent, name)
            relative = calibration.get("transform", {}).get("relative_to_parent")
            if relative is not None:
                mounts[parent, name] = _pose(relative, f"{key} mount")
            elif spec["type"].startswith("sensor.other."):
                # Radar, IMU, GNSS and V2X metadata omit the relative transform.
                mounts[parent, name] = _spawn_pose(spec["spawn_point"], f"{key} mount")
            attrs = calibration.get("carla_blueprint", {}).get(
                "attributes", calibration.get("attributes", {})
            )
            for field, value in spec.items():
                if field not in ("name", "type", "spawn_point"):
                    check(
                        field in attrs and compare_attribute(value, attrs[field]),
                        f"{key}: expected {field}={value!r}, got {attrs.get(field)!r}",
                    )
            report["sensor_types"][key] = spec["type"]
            report["sensor_observations"][key] = 0
    check(len(vehicle_ids) == len(set(vehicle_ids.values())), "Duplicate vehicle ID")
    check(len(report["sensor_types"]) == len(meta["sensors"]), "Unexpected sensors")
    population = vehicle_population(config)
    if (
        "traffic_seed" in meta
        or "background_traffic" in meta
        or "seed" in config.get("other_vehicles", {})
    ):
        check(
            type(meta.get("traffic_seed")) is int
            and meta["traffic_seed"] == population.seed,
            "Recorded traffic seed differs from request",
        )
    for field, expected in [
        ("vehicles", len(vehicle_ids)),
        ("background_vehicles", population.requested),
    ]:
        counts = meta[field]
        check(
            all(
                type(counts[k]) is int and counts[k] == expected
                for k in ("requested", "spawned")
            ),
            f"{field}: request expects {expected}, manifest reports {counts}",
        )
    return vehicle_ids, mounts, fixed_poses


def validate_observation(kind, folder, row, name, *, aggregate=None):
    """Validate a single indexed sensor payload and its optional shared CSV row."""
    if kind in CAMERA_TYPES:
        validate_camera(kind, folder, row, name)
    else:
        validate_nonvisual(kind, folder, row, name, aggregate=aggregate)


def _decode(frame, parent, rig, actor, report):
    for name, observation in actor.observations.items():
        key = f"{parent}/{name}"
        kind = report["sensor_types"][key]
        try:
            validate_observation(
                kind, rig / name, actor.sensor_index, name, aggregate=observation.data
            )
        except Exception as exc:
            raise ValueError(f"{key} at frame {frame}: {exc}") from exc
        report["sensor_observations"][key] += 1


def _world_actors(group, expected):
    """Check each roster ID exactly once even when static labels inflate the count."""
    objects = {}
    for obj in group.objects:
        kind = expected.get(obj.carla_id)
        if kind is not None:
            check(
                type(obj.carla_id) is int
                and obj.label_type == kind
                and obj.carla_id not in objects,
                f"Duplicate or invalid {kind} ID {obj.carla_id} at frame {group.frame}",
            )
            objects[obj.carla_id] = obj
    return objects


def _check_tracks(ids, tracks, group, people):
    remaining = set(ids)
    label = f"Pedestrian track at frame {group.frame}"
    for _ in ids:
        row = next(tracks, None)
        check(
            row and row["name"] in remaining,
            f"{label}: missing, unexpected or duplicate walker",
        )
        name = row["name"]
        remaining.remove(name)
        actor_id = ids[name]
        check(
            int(row["frame"]) == group.frame
            and int(row["actor_id"]) == actor_id
            and actor_id in people
            and same_time(float(row["timestamp"]), group.timestamp),
            f"{label}: {name} ID or clock mismatch",
        )
        _world_pose(row, people[actor_id], f"{label}: {name}")


def _lights(run, stack, report):
    spec = run.config.get("traffic_lights", {})
    if not spec.get("record_states"):
        check(
            "traffic_lights" not in run.manifest,
            "Unexpected traffic lights in manifest",
        )
        return None, None
    meta = run.manifest.get("traffic_lights", {})
    actors = meta.get("actors")
    check(
        meta.get("file") == "traffic_light_states.csv" and actors,
        "Missing traffic light roster",
    )
    for key, info in actors.items():
        check(
            key.isascii()
            and key.isdecimal()
            and not key.startswith("0")
            and isinstance(info.get("opendrive_id"), str),
            f"Invalid traffic light identity: {key}",
        )
        for field in ("red_time", "green_time", "yellow_time"):
            value = info.get(field)
            check(
                finite_number(value)
                and value >= 0
                and (field not in spec or compare_attribute(spec[field], value)),
                f"Traffic light {key}: unexpected {field}={value}",
            )
    rows = index_rows(stack, inside(run.root, meta["file"]))
    check(
        rows.fieldnames == ["frame", "timestamp", "actor_id", "state"],
        "Invalid traffic light state header",
    )
    report.update(traffic_light_observations=0, traffic_light_changes=0)
    return dict.fromkeys(sorted(actors, key=int)), rows


def _check_lights(previous, rows, group, report):
    for actor_id, old in previous.items():
        row = next(rows, None)
        label = f"Traffic light {actor_id} at frame {group.frame}"
        check(
            complete_row(row)
            and row["actor_id"] == actor_id
            and row["frame"] == str(group.frame)
            and same_time(float(row["timestamp"]), group.timestamp),
            f"{label}: missing or misaligned state",
        )
        state = row["state"]
        check(
            state in {"Red", "Yellow", "Green", "Off", "Unknown"},
            f"{label}: invalid state {state!r}",
        )
        report["traffic_light_changes"] += int(old is not None and old != state)
        report["traffic_light_observations"] += 1
        previous[actor_id] = state


def _visibility(run, stack, ids, report):
    meta = run.manifest
    groups = recorded_probes(run.config, meta)
    if not groups:
        check(
            not (run.root / "visibility_rays.jsonl").is_file(),
            "Unlisted visibility reference in recording",
        )
        return None, None
    types = target_types(run.config["actors"], run.config)
    targets = {}
    for camera, *names in groups:
        info = run.calibration(*camera.split("/"))["camera_info"]
        targets[camera] = info, {name: (ids[name], types[name]) for name in names}
    report["visibility_observations"] = 0
    # Decode only committed lines. An interrupted write can leave a torn UTF-8 suffix.
    return targets, stack.enter_context(
        inside(run.root, meta["visibility_reference"]).open("rb")
    )


def _check_visibility(targets, lines, group, report):
    label, line = f"Visibility at frame {group.frame}", next(lines, None)
    check(line, f"{label}: missing sample")
    try:
        sample = json.loads(line, parse_constant=invalid_constant)
    except ValueError as exc:
        raise ValueError(f"{label}: malformed JSON ({exc})") from exc
    check(
        type(sample.get("frame")) is int
        and sample["frame"] == group.frame
        and type(sample.get("timestamp")) in (int, float)
        and same_time(sample["timestamp"], group.timestamp),
        f"{label}: clock mismatch",
    )
    cameras = sample["cameras"]
    check(cameras.keys() == targets.keys(), f"{label}: camera mismatch")
    for camera, (info, expected) in targets.items():
        observed = cameras[camera]
        check(observed.keys() == expected.keys(), f"{label}: {camera} target mismatch")
        for name, identity in expected.items():
            item = observed[name]
            check(
                (item.get("actor_id"), item.get("type")) == identity,
                f"{label}: {camera} invalid target {name}",
            )
            check_visibility_rays(
                item.get("rays"),
                info["width"],
                info["height"],
                f"{label}: {camera}/{name}",
            )
        report["visibility_observations"] += len(expected)


def _check_mounts(parent, actor, frame, pose, mounts):
    axes, xyz = pose
    for sensor, obs in actor.observations.items():
        if (parent, sensor) not in mounts:
            continue
        label = f"{parent}/{sensor} at frame {frame}"
        rotation, offset = mounts[parent, sensor]
        observed, location = _pose(obs.pose, label)
        # Allow mm-level float32 quantization on large maps such as Town12.
        check(
            np.linalg.norm(location - xyz - axes @ offset) < 0.005
            and np.max(np.abs(observed - axes @ rotation)) < 1e-4,
            f"{label}: inconsistent sensor mount",
        )


def _check_source(run, group, sources, report):
    files = (
        path
        for actor in group.actors.values()
        for obs in actor.observations.values()
        for path in (obs.path, obs.raw_path)
        if path is not None
    )
    expected = frame_source(run.root, run.manifest, group.frame, group.timestamp, files)
    check_source(next(sources, None), expected)
    report["source_frame_groups"] += 1
    report["source_files_verified"] += len(json.loads(expected["sensor_sha256"]))


def _scan(run, report, vehicle_ids, mounts, fixed_poses):
    # Advance every rig together. A group only counts once all streams decode.
    with ExitStack() as stack:
        sources = None
        if "capture_endpoint" in run.manifest:
            sources = index_rows(stack, inside(run.root, SOURCE_INDEX))
            report.update(source_frame_groups=0, source_files_verified=0)
        background, ids = population_ids(run.config, run.manifest, vehicle_ids)
        roster = dict.fromkeys([*vehicle_ids.values(), *background], "vehicle")
        roster.update(dict.fromkeys(ids.values(), "pedestrian"))
        if background:
            report["background_vehicle_ids"] = background
        report["pedestrian_ids"] = ids
        if run.config.get("pedestrians", {}).get("count"):
            report["pedestrians"] = {
                k: run.manifest["pedestrians"][k]
                for k in ("requested", "spawned", "seed")
            }
        tracks = None
        if ids:
            tracks = index_rows(stack, inside(run.root, "pedestrian_tracks.csv"))
        elif (run.root / "pedestrian_tracks.csv").exists():
            raise ValueError("Unlisted pedestrian tracks")
        previous, lights = _lights(run, stack, report)
        targets, rays = _visibility(run, stack, vehicle_ids | ids, report)
        for group in stack.enter_context(closing(run.frame_groups())):
            frame, objects = group.frame, _world_actors(group, roster)
            if sources is not None:
                _check_source(run, group, sources, report)
            if tracks is not None:
                _check_tracks(ids, tracks, group, objects)
            if lights is not None:
                _check_lights(previous, lights, group, report)
            if rays is not None:
                _check_visibility(targets, rays, group, report)
            for actor_id in background:
                obj = objects.get(actor_id)
                check(
                    obj is not None
                    and all(math.isfinite(v) for v in obj.transform.to_dict().values()),
                    f"Background vehicle {actor_id}: missing or invalid world pose at frame {frame}",
                )
            if frame == run.first_frame and not background:
                # An older take has no per-vehicle roster. Static labels make this only a lower bound.
                minimum = (
                    len(vehicle_ids) + run.manifest["background_vehicles"]["spawned"]
                )
                vehicles = {
                    o.carla_id
                    for o in group.objects
                    if o.label_type == "vehicle" and is_actor_id(o.carla_id)
                }
                check(
                    len(vehicles) >= minimum,
                    f"World has fewer than {minimum} vehicles at frame {frame}",
                )
            for parent, actor in group.actors.items():
                check(
                    group.master.get(f"has_{parent}") == "True",
                    f"{parent}: missing from master index at frame {frame}",
                )
                pose = fixed_poses.get(parent)
                if parent in vehicle_ids:
                    obj = objects.get(vehicle_ids[parent])
                    check(
                        obj is not None,
                        f"{parent}: missing from world at frame {frame}",
                    )
                    pose = _world_pose(
                        actor.vehicle_status, obj, f"{parent} at frame {frame}"
                    )
                if pose is not None:
                    _check_mounts(parent, actor, frame, pose, mounts)
                _decode(frame, parent, run.root / parent, actor, report)
            report["verified_frame_groups"] += 1
            report["last_verified_frame"] = frame
        if run.manifest["status"] == "complete":
            for name, stream in [
                ("pedestrian", tracks),
                ("source", sources),
                ("traffic light", lights),
                ("visibility", rays),
            ]:
                if stream is not None:
                    check(
                        next(stream, None) is None,
                        f"Unexpected {name} records after final frame",
                    )
    check(
        report["verified_frame_groups"] == run.count,
        "Incorrect number of decoded groups",
    )
    check(
        report["sensor_observations"] == run.manifest["sensor_observations"],
        "Decoded observation counts differ from manifest",
    )


def verify_recording(directory, config=None):
    """Return recorded status separately from the result of checking actual files."""
    root = Path(directory).resolve()
    report = dict(
        passed=False,
        recording=str(root),
        status=None,
        error=None,
        warnings=[],
        verified_frame_groups=0,
        last_verified_frame=None,
        sensor_types={},
        sensor_observations={},
    )
    try:
        meta = json.loads(
            (root / "dataset_info.json").read_bytes(), parse_constant=invalid_constant
        )
        if "capture_endpoint" in meta:
            report["capture_endpoint"] = meta["capture_endpoint"]
        # Keep diagnostic fields available even if the archive fails validation.
        for key in (
            "run_id",
            "status",
            "failure_reason",
            "map",
            "weather",
            "config_sha256",
            "config_source",
            "tool_commit",
            "tool_worktree_dirty",
            "client_version",
            "server_version",
            "requested_world_steps",
            "frame_rate",
            "frame_step",
            "vehicles",
            "background_vehicles",
            "complete_frame_groups",
            "last_complete_frame",
        ):
            report[key] = meta.get(key)
        report["requested_frame_groups"] = len(
            range(0, meta["requested_world_steps"], meta["frame_step"])
        )
        archive = inside(root, "capture.yaml")
        check(
            meta["config_file"] == "capture.yaml"
            and file_sha256(archive) == meta["config_sha256"],
            f"{archive}: archived configuration hash mismatch",
        )
        if config is not None:
            check(
                file_sha256(Path(config)) == meta["config_sha256"],
                f"{config}: requested YAML hash mismatch",
            )
        check(
            meta["status"] in ("complete", "partial", "running")
            and meta["complete_frame_groups"] > 0,
            f"Recording is {meta['status']!r}, no verifiable recording",
        )
        run = RecordingReader(root, allow_partial=True)
        check(
            meta == run.manifest,
            "Recording changed during verification, retry after the recorder exits",
        )
        report.update(source_summary(meta))
        report["first_complete_frame"] = run.first_frame
        report["seed"] = meta.get("traffic_seed", run.config["recording"].get("seed"))
        if report["seed"] is None and meta["background_vehicles"]["requested"]:
            report["warnings"].append(
                "No fixed background vehicle seed in this recording"
            )
        vehicles, mounts, fixed_poses = _verify_plan(run, report)
        _scan(run, report, vehicles, mounts, fixed_poses)
        check(
            meta["status"] == "complete",
            f"Recording is {meta['status']!r}, verified committed prefix only",
        )
        report["passed"] = True
    except Exception as exc:
        report["error"] = str(exc) or type(exc).__name__
    return report
