"""Select on-disk CARLA runs and sensor rigs for label export."""

from pathlib import Path

from core.geometry import Transform, Location, Rotation
from core.publication import discover_recordings
from core.recording_index import sensor_catalog
from param import RAW_DATA_PATH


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
        if len(root.parents) >= 4 and root.parents[2].name == 'jobs':
            batch = root.parents[3]
            if (batch / 'batch_plan.json').is_file():
                return (Path(batch.name) / root.relative_to(batch)).as_posix()
        return root.name


def export_rigs(name, vehicle, sensor_types):
    root = recording_path(name)
    runs = discover_recordings(root)
    if not runs:
        raise ValueError(f'No complete recording in {root}')
    for run in runs:
        catalog = sensor_catalog(run)
        actors = [actor for actor, sensors in catalog.items() if set(sensors.values()) & sensor_types]
        if vehicle != 'all':
            actors = [vehicle] if vehicle in actors else []
        if not actors:
            raise ValueError(f'{run}: no suitable rig for {vehicle!r}')
        for actor in actors:
            yield run, actor


def pose_transform(row):
    return Transform(Location(*(float(row[k]) for k in ('x', 'y', 'z'))),
                     Rotation(**{k: float(row[k]) for k in ('roll', 'pitch', 'yaw')}))
