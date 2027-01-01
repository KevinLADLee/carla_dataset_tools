"""Select on-disk CARLA runs and sensor rigs for label export."""

import argparse
import json
import sys
from pathlib import Path

from core.geometry import Location, Rotation, Transform
from core.publication import discover_recordings
from core.recording_index import LabelFrames, inside, sensor_catalog
from param import RAW_DATA_PATH

RGB_TYPES = {"sensor.camera.rgb", "sensor.camera.rt_lens"}


def sensor_metadata(rig, name):
    return json.loads((inside(rig, name) / "sensor_metadata.json").read_text())


def camera_model(info, kind):
    # Only conventional RGB recordings can omit an explicit lens model.
    default = "pinhole" if kind == "sensor.camera.rgb" else "unknown"
    return info.get("camera_model", default)


def observations(root, actor, names, *, world=False):
    """Join sensor observations by absolute master frame, never by directory order."""
    reader = LabelFrames(root, actor, names, world=world)
    return map(reader.read, reader.clock)


def export_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--record",
        "-r",
        required=True,
        help="Rawdata Record ID. e.g. record_2022_0113_1337",
    )
    parser.add_argument(
        "--vehicle",
        "-v",
        default="all",
        help="Vehicle name. e.g. `vehicle.tesla.model3_1`. Default to all vehicles. ",
    )
    return parser


def recording_path(name):
    path = Path(name)
    if path.is_absolute() or path.is_dir():
        return path.resolve()
    return (Path(RAW_DATA_PATH) / path).resolve()


def output_key(root):
    try:
        return root.relative_to(RAW_DATA_PATH).as_posix()
    except ValueError:
        # External S2 batches can have identical minute-based run names.
        # Keep the job and attempt in the default KITTI / YOLO destination.
        if len(root.parents) >= 4 and root.parents[2].name == "jobs":
            batch = root.parents[3]
            if (batch / "batch_plan.json").is_file():
                return (Path(batch.name) / root.relative_to(batch)).as_posix()
        return root.name


def export_rigs(name, vehicle, sensor_types, *, paired_types=None):
    """Discover complete sensor pairs per recording. Never hide a failed calibration or file read."""
    root = recording_path(name)
    runs = discover_recordings(root)
    if not runs:
        raise ValueError(f"No complete recording in {root}")
    for run in runs:
        catalog = sensor_catalog(run)
        actors = []
        for actor, sensors in catalog.items():
            if vehicle != "all" and actor != vehicle:
                continue
            kinds = set(sensors.values())
            if not kinds & sensor_types:
                continue
            if paired_types and not kinds & paired_types:
                message = f"{run}/{actor}: missing required sensor from {sorted(paired_types)}"
                if vehicle != "all":
                    raise ValueError(message)
                print(f"Skipping {message}", file=sys.stderr)
                continue
            actors.append(actor)
        if not actors:
            raise ValueError(f"{run}: no suitable rig for {vehicle!r}")
        for actor in actors:
            yield run, actor


def pose_transform(row):
    return Transform(
        Location(*(float(row[k]) for k in ("x", "y", "z"))),
        Rotation(**{k: float(row[k]) for k in ("roll", "pitch", "yaw")}),
    )
