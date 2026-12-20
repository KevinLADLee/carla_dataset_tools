"""Storage and provenance for one recording request. Requires no live server."""
import hashlib
from itertools import count
import logging
import os
from pathlib import Path
import subprocess
import time

import yaml

from param import ROOT_PATH


def reserve_directory(root):
    """Create a fresh output even for concurrent starts within the same minute."""
    timestamp = time.strftime("%Y_%m%d_%H%M")
    for attempt in count():
        name = timestamp if attempt == 0 else f"{timestamp}_{attempt}"
        directory = Path(root) / f"record_{name}"
        try:
            directory.mkdir(parents=True)
        except FileExistsError:
            continue
        return directory


def archive_request(directory, config, source_bytes, config_source):
    """Preserve exact validated YAML and freeze externally referenced waypoints."""
    if source_bytes is None:
        source_bytes = yaml.safe_dump(config, sort_keys=False).encode('utf-8')
    (directory / 'capture.yaml').write_bytes(source_bytes)
    fields = dict(config_file='capture.yaml', config_sha256=hashlib.sha256(source_bytes).hexdigest(),
                  config_source=config_source, config_overrides={})
    if config_source == 'profile' and 'CARLA_MAP' in os.environ:
        fields['config_overrides']['recording.map'] = config['recording']['map']
    if any('route' in actor for actor in config.get('actors', [])):
        request = yaml.safe_load(source_bytes)
        if any('from_file' in actor.get('route', {}) for actor in request['actors']):
            resolved = yaml.safe_dump(config, sort_keys=False).encode('utf-8')
            (directory / 'capture.resolved.yaml').write_bytes(resolved)
            fields.update(resolved_config_file='capture.resolved.yaml',
                          resolved_config_sha256=hashlib.sha256(resolved).hexdigest())
    return fields


def tool_revision():
    commit = dirty = None
    try:
        options = dict(cwd=ROOT_PATH, capture_output=True, text=True, check=True, timeout=3)
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], **options).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain'], **options).stdout)
    except (OSError, subprocess.SubprocessError):
        logging.getLogger(__name__).warning("Git revision or worktree status unavailable for %s", ROOT_PATH)
    return dict(tool_commit=commit, tool_worktree_dirty=dirty)
