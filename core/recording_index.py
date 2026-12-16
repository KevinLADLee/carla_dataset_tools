"""Frame-keyed access to committed CARLA recording indices."""

import csv
from itertools import islice
import json
import math
import os
from pathlib import Path

import cv2

from core.instances import instance_ids
from core.index_checkpoint import verify_checkpoint


def committed_limit(root, manifest):
    """Never let a partial capture expose extra rows left by the last writer."""
    if 'index_checkpoint' in manifest:
        verify_checkpoint(root, manifest)
    if manifest.get('status') in ('partial', 'running', 'failed'):
        return manifest.get('complete_frame_groups')
    return None


def table(path, limit=None):
    with path.open('rb') as stream:
        rows = csv.DictReader(line.decode('utf-8') for line in stream)
        return list(islice(rows, limit))


def indexed(path, limit=None):
    result = {}
    for row in table(path, limit):
        frame = int(row['frame'])
        if frame in result:
            raise ValueError(f'Duplicate frame {frame} in {path}')
        result[frame] = row
    return result


def inside(root, relative):
    path = (root / relative).resolve()
    if not relative or Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f'Invalid indexed path {relative!r} in {root}')
    return path


def at_frame(rows, frame, timestamp, label):
    row = rows.get(frame)
    try:
        actual = float(row['timestamp']) if row is not None else math.nan
    except (KeyError, TypeError, ValueError):
        actual = math.nan
    if not math.isclose(actual, timestamp, rel_tol=0, abs_tol=1e-6):
        raise ValueError(f'Missing or misaligned {label} at frame {frame} (expected {timestamp:.9f} s)')
    return row


def discover_recordings(directory):
    """List complete runs. A finished batch manifest selects its production takes."""
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise ValueError(f'Recording directory does not exist: {directory}')
    recordings = set()
    for parent, dirs, files in os.walk(directory):
        root = Path(parent)
        if 'dataset_info.json' in files:
            dirs.clear()
            if (root / 'master_index.csv').is_file() and json.loads(
                (root / 'dataset_info.json').read_text()
            ).get('status', 'complete') == 'complete':
                recordings.add(root)
        elif 'batch_acceptance.json' in files:
            report = json.loads((root / 'batch_acceptance.json').read_text())
            if report.get('status') == 'passed':
                dirs.clear()
                for segment in report['segments']:
                    run = inside(root, segment['recording'])
                    if not (run / 'master_index.csv').is_file() or json.loads(
                        (run / 'dataset_info.json').read_text()
                    ).get('status') != 'complete':
                        raise ValueError(f'Incomplete recording in batch manifest: {run}')
                    recordings.add(run)
        dirs[:] = [name for name in dirs if not name.startswith('.') and name != 'preflight']
    return sorted(recordings)


def sensor_catalog(root):
    manifest = json.loads((root / 'dataset_info.json').read_text())
    catalog = {}
    for key, spec in manifest['sensors'].items():
        catalog.setdefault(spec['parent'], {})[key.rsplit('/', 1)[-1]] = spec['type']
    return catalog


def select_sensor(sensors, requested, types, purpose):
    candidates = [name for name, kind in sensors.items() if kind in types]
    if requested is not None and requested in candidates:
        return requested
    if requested is None and len(candidates) == 1:
        return candidates[0]
    raise ValueError(f'{purpose}: select one of {candidates} (requested {requested!r})')


def indexed_file(directory, name, frame, label):
    if not name or not Path(name).stem.isdecimal() or int(Path(name).stem) != frame:
        raise ValueError(f'{label} at frame {frame}: invalid indexed filename {name!r}')
    path = inside(directory, name)
    if not path.is_file():
        raise ValueError(f'{label} at frame {frame}: missing {path}')
    return path


class LabelFrames:
    """Look up image, point cloud and world snapshot paths and poses by absolute frame."""

    def __init__(self, root, actor, sensors, *, world=False):
        self.root = Path(root).resolve()
        manifest = json.loads((self.root / 'dataset_info.json').read_text())
        limit = committed_limit(self.root, manifest)
        rig = inside(self.root, actor)
        self.sensor_types = sensor_catalog(self.root).get(actor, {})
        self.directories = {}
        self.poses = {}
        for name in sensors:
            if name not in self.sensor_types:
                raise ValueError(f'Unknown sensor {actor}/{name}, available: {list(self.sensor_types)}')
            self.directories[name] = inside(rig, name)
            self.poses[name] = indexed(self.directories[name] / 'poses.csv', limit)
        self.actor = actor
        self.index = indexed(rig / 'sensor_index.csv', limit)
        self.clock = {frame: float(row['timestamp']) for frame, row in indexed(self.root / 'master_index.csv', limit).items()}
        step = manifest.get('frame_step')
        previous, prev_time = None, -math.inf
        for frame, stamp in self.clock.items():
            if previous is not None and step is not None and frame != previous + step:
                raise ValueError(f'Master clock expected frame {previous + step}, got {frame}')
            if (previous is not None and frame <= previous) or not math.isfinite(stamp) or stamp <= prev_time:
                raise ValueError(f'Invalid master clock at frame {frame}')
            previous, prev_time = frame, stamp
        count = manifest.get('complete_frame_groups')
        if count is not None and len(self.clock) != count:
            raise ValueError(f'Master clock has {len(self.clock)} frames, manifest declares {count}')
        if not self.clock:
            raise ValueError(f'Empty master clock in {self.root}')
        self.world = None
        if world:
            indices = list(self.root.glob('others.world_*/objects_index.csv'))
            if len(indices) != 1:
                raise ValueError(f'Expected one world objects index in {self.root}')
            self.world_dir = indices[0].parent
            self.world = indexed(indices[0], limit)

    def read(self, frame):
        stamp = self.clock[frame]
        label = f'{self.actor} sensor index ({", ".join(self.directories)})'
        entry = at_frame(self.index, frame, stamp, label)
        files, poses = {}, {}
        for name, directory in self.directories.items():
            poses[name] = at_frame(self.poses[name], frame, stamp, name)
            files[name] = indexed_file(directory, entry.get(name + '_file'), frame, name)
        result = dict(frame=frame, timestamp=stamp, files=files, poses=poses)
        if self.world is not None:
            row = at_frame(self.world, frame, stamp, 'world objects')
            result['object_labels_path'] = indexed_file(self.world_dir, row.get('pkl_file'), frame, 'world objects')
        return result

    def instance_mask(self, frame, sensor):
        """Read a selected reference camera at the given world frame. Return class tags and uint16 instance codes."""
        if sensor not in self.directories or self.sensor_types[sensor] != 'sensor.camera.instance_segmentation':
            raise ValueError(f'{sensor}: select a raw instance segmentation sensor')
        path = self.read(frame)['files'][sensor]
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise ValueError(f'{sensor} at frame {frame}: unreadable instance mask {path}')
        try:
            codes = instance_ids(raw)
        except ValueError as exc:
            raise ValueError(f'{sensor} at frame {frame}: {exc}') from exc
        return raw[..., 2], codes
