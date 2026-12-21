"""A recording publishes one consistent prefix across its append-only CSV indices."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile

from core.frame_sources import SOURCE_INDEX


def inside(root, relative):
    path = (root / relative).resolve()
    if not relative or Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f'Invalid indexed path {relative!r} in {root}')
    return path


def invalid_constant(value):
    raise ValueError(f'Non-finite manifest value: {value}')


@contextmanager
def recording_lock(root):
    """Exclude recovery for the entire writer lifetime, including final status publication."""
    import fcntl
    fd = os.open(root, os.O_DIRECTORY | os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Active recorder or recovery in {root}') from exc
        yield
    finally:
        os.close(fd)


def write_manifest(root, metadata):
    """Replace the only commit marker *after* every index append has succeeded."""
    with tempfile.NamedTemporaryFile(mode='w', dir=root, prefix='.manifest-', encoding='utf-8',
                                     delete=False) as stream:
        try:
            json.dump(metadata, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(stream.name, Path(root) / 'dataset_info.json')
        finally:
            Path(stream.name).unlink(missing_ok=True)


def verify_checkpoint(root, manifest):
    """Validate committed bytes without decoding or trusting a torn, unpublished tail."""
    root = Path(root).resolve()
    state = manifest['index_checkpoint']
    count = manifest['complete_frame_groups']
    if (state.get('version') != 1 or type(count) is not int or count < 0
            or count != manifest.get('total_frames')):
        raise ValueError(f'{root}: inconsistent checkpoint')
    files = state['files']
    if (not count and files) or (count and 'master_index.csv' not in files):
        raise ValueError(f'{root}: missing or unexpected master checkpoint')
    if count:
        if ('capture_endpoint' in manifest) != (SOURCE_INDEX in files):
            raise ValueError(f'{root}: missing or unexpected frame source checkpoint')
        step = manifest.get('frame_step', 1)
        last_size = state['last_segment_groups']
        if (not 1 <= last_size <= state['segment_frames']
                or count != (state['segments'] - 1) * state['segment_frames'] + last_size
                or manifest['last_complete_frame'] != state['last_segment_first_frame'] + (last_size - 1) * step):
            raise ValueError(f'{root}: inconsistent checkpoint frame range')
        for key in manifest['sensor_observations']:
            if key.split('/')[0] + '/sensor_index.csv' not in files:
                raise ValueError(f'{root}: missing checkpoint for {key}')
    for relative, spec in files.items():
        path = inside(root, relative)
        known_index = (path.name in ('master_index.csv', 'sensor_index.csv', 'objects_index.csv')
                       if relative != SOURCE_INDEX else path == root / SOURCE_INDEX)
        if spec['bytes'] <= 0 or not path.is_file() or not known_index:
            raise ValueError(f'Invalid checkpoint path or length: {relative}')
        remaining = spec['bytes']
        digest = hashlib.sha256()
        lines = 0
        with path.open('rb') as stream:
            while remaining:
                block = stream.read(min(remaining, 1024 * 1024))
                if not block:
                    raise ValueError(f'{path}: truncated committed index')
                digest.update(block)
                lines += block.count(b'\n')
                remaining -= len(block)
            if manifest.get('status') == 'complete' and stream.read(1):
                raise ValueError(f'{path}: unexpected tail on complete recording')
        if digest.hexdigest() != spec['sha256']:
            raise ValueError(f'{path}: checkpoint hash mismatch')
        # Index values are numbers, bounded identifiers or recorder-generated paths.
        if lines != count + 1:
            raise ValueError(f'{path}: expected {count} committed rows, found {lines - 1}')


def interrupted_status(manifest):
    """A recording interrupted at any stage exposes only its committed prefix."""
    return 'partial' if manifest['complete_frame_groups'] else 'failed'


def recover_interrupted(root):
    """Mark an orphaned run partial. Keep the original payload and uncommitted tail for diagnosis."""
    root = Path(root)
    with recording_lock(root):
        manifest = json.loads((root / 'dataset_info.json').read_bytes(), parse_constant=invalid_constant)
        if manifest.get('status') != 'running' or 'index_checkpoint' not in manifest:
            raise ValueError(f'{root}: expected an interrupted checkpointed recording')
        verify_checkpoint(root, manifest)
        manifest.update(status=interrupted_status(manifest),
                        failure_type='InterruptedError',
                        failure_reason='Recorder stopped before finalization. Only the checkpoint is readable.')
        write_manifest(root, manifest)
        return manifest
