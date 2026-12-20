"""Frame-keyed access to committed CARLA recording indices."""

from collections import Counter
import csv
import hashlib
from itertools import islice
import json
import math
import os
from pathlib import Path

import cv2

from core.batch_plan import attempt_path, read_plan
from core.frame_sources import SOURCE_INDEX, check_attempt_endpoint, source_summary, validate_instances
from core.instances import instance_ids
from core.index_checkpoint import verify_checkpoint


CAPTURE_BATCH_FORMAT = 'capture-batch-v1'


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


def _job_batch(root):
    # Also recognize orphaned job trees if a plan was moved or deleted. Town10HD
    # has its own older batch_plan.json containing the pedestrian route plan.
    if (root / 'jobs').is_dir() and any((root / 'jobs').glob('job-*')):
        return True
    path = root / 'batch_plan.json'
    if not path.is_file():
        return False
    frozen = json.loads(path.read_bytes())
    return 'jobs' in frozen or 'plan' not in frozen or 'config_sha256' not in frozen


def published_runs(root, publication):
    """Bind the ordered publication to its immutable inputs, never to scheduler state."""
    segments = publication.get('segments')
    if publication.get('status') != 'passed' or not isinstance(segments, list) or not segments:
        raise ValueError('Expected a published, nonempty batch')
    if any(not isinstance(s, dict) or not isinstance(s.get('recording'), str) for s in segments):
        raise ValueError('Expected a recording path for every batch segment')
    runs = [inside(root, spec['recording']) for spec in segments]
    if len(set(runs)) != len(runs):
        raise ValueError('Duplicate recording in batch')
    if 'format' not in publication and not _job_batch(root):
        return runs
    if publication.get('format') != CAPTURE_BATCH_FORMAT:
        raise ValueError(f'Expected {CAPTURE_BATCH_FORMAT} publication')
    plan = read_plan(root)
    if 'pool' in plan and plan['pool']['instances'] != publication.get('instances'):
        raise ValueError('Published instances differ from frozen plan')
    if 'instances' in publication:
        validate_instances(publication['instances'])
    if publication.get('plan_sha256') != plan['plan_sha256']:
        raise ValueError('Batch plan_sha256 mismatch')
    if len(segments) != len(plan['jobs']):
        raise ValueError('Batch segment count differs from plan')
    if (type(publication.get('total_frames')) is not int
            or publication['total_frames'] != sum(job['frames'] for job in plan['jobs'])):
        raise ValueError('Batch total_frames mismatch')
    for job, spec, run in zip(plan['jobs'], segments, runs, strict=True):
        job_id, attempt = job['job_id'], spec.get('attempt')
        for key in ('job_id', 'config_sha256', 'frames'):
            if spec.get(key) != job[key]:
                raise ValueError(f'{job_id}: {key} differs from batch plan')
        if type(attempt) is not int or not 1 <= attempt <= plan['max_attempts']:
            raise ValueError(f'{job_id}: invalid attempt')
        check_attempt_endpoint(plan, publication.get('instances'), job_id, attempt, spec)
        relative = attempt_path(job, attempt) / run.name
        if (not run.name.startswith('record_') or spec['recording'] != relative.as_posix()
                or run != root / relative):
            raise ValueError(f'{job_id}: recording is outside its declared attempt')
        if (any(type(spec.get(k)) is not int for k in ('frames', 'first_frame', 'last_frame', 'seed'))
                or not isinstance(spec.get('decoded'), dict)
                or any(type(n) is not int or n < 1 for n in spec['decoded'].values())):
            raise ValueError(f'{job_id}: invalid recording summary')
    return runs


def _discovered_batch(root):
    manifest = root / 'batch_acceptance.json'
    if not manifest.is_file():
        return []
    publication = json.loads(manifest.read_bytes())
    if publication.get('status') != 'passed':
        return []
    runs = published_runs(root, publication)
    for spec, run in zip(publication['segments'], runs, strict=True):
        meta = json.loads((run / 'dataset_info.json').read_bytes())
        if not (run / 'master_index.csv').is_file() or meta.get('status') != 'complete':
            raise ValueError(f'Incomplete recording in batch manifest: {run}')
        if publication.get('format') == CAPTURE_BATCH_FORMAT:
            evidence = source_summary(meta)
            if evidence and not inside(run, SOURCE_INDEX).is_file():
                raise ValueError(f'Missing frame sources in published run: {run}')
            if ('capture_endpoint' in meta) != ('capture_endpoint' in spec) or any(
                    spec.get(field) != value for field, value in evidence.items()):
                raise ValueError(f'Frame source differs from batch publication: {run}')
            digest = hashlib.sha256(inside(run, 'capture.yaml').read_bytes()).hexdigest()
            counts, decoded = {}, Counter()
            for key, sensor in meta['sensors'].items():
                counts[f"{sensor['parent']}/{key.rsplit('/', 1)[-1]}"] = spec['frames']
                decoded[sensor['type']] += spec['frames']
            if (digest != spec['config_sha256'] or digest != meta['config_sha256']
                    or meta['config_source'] != 'file' or meta.get('failure_reason') is not None
                    or meta['run_id'] != run.name or meta['traffic_seed'] != spec['seed']
                    or meta['complete_frame_groups'] != spec['frames']
                    or meta['last_complete_frame'] != spec['last_frame']
                    or spec['first_frame'] + (spec['frames'] - 1) * meta['frame_step'] != spec['last_frame']
                    or counts != meta['sensor_observations'] or dict(decoded) != spec['decoded']):
                raise ValueError(f'Recording differs from batch publication: {run}')
    return runs


def discover_recordings(directory):
    """List complete runs. A finished batch manifest selects its production takes."""
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise ValueError(f'Recording directory does not exist: {directory}')
    # A caller can point directly at jobs/, a retry, or even a complete but
    # rejected recording. The enclosing batch is still the publication boundary.
    for ancestor in directory.parents:
        if _job_batch(ancestor):
            return [run for run in _discovered_batch(ancestor) if run.is_relative_to(directory)]
    recordings = set()
    for parent, dirs, files in os.walk(directory):
        root = Path(parent)
        if 'batch_acceptance.json' in files:
            published = _discovered_batch(root)
            if published or _job_batch(root):
                dirs.clear()
                recordings.update(published)
        elif ('batch_plan.json' in files or 'jobs' in dirs) and _job_batch(root):
            dirs.clear()
        elif 'dataset_info.json' in files:
            dirs.clear()
            if (root / 'master_index.csv').is_file() and json.loads(
                (root / 'dataset_info.json').read_text()
            ).get('status', 'complete') == 'complete':
                recordings.add(root)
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
