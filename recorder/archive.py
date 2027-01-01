import hashlib
import logging
import subprocess
import time
from itertools import count
from pathlib import Path

import yaml

from config.capture import CaptureRequest
from param import ROOT_PATH


def reserve_directory(root):
    """Create a fresh output even for concurrent starts within the same minute."""
    timestamp = time.strftime("%Y_%m%d_%H%M")
    for attempt in count():
        directory = Path(root) / (
            f"record_{timestamp}_{attempt}" if attempt else f"record_{timestamp}"
        )
        try:
            directory.mkdir(parents=True)
        except FileExistsError:
            continue
        return directory


def archive_request(directory, request: CaptureRequest):
    """Preserve exact validated YAML and freeze externally referenced waypoints."""
    config = request.config
    (directory / "capture.yaml").write_bytes(request.source_bytes)
    fields = dict(
        config_file="capture.yaml",
        config_sha256=request.sha256,
        config_source=request.config_source,
        config_overrides={},
    )
    if request.map_override is not None:
        fields["config_overrides"]["recording.map"] = request.map_override
    if any("route" in actor for actor in config.get("actors", [])):
        if any(
            "from_file" in actor.get("route", {})
            for actor in yaml.safe_load(request.source_bytes)["actors"]
        ):
            resolved = yaml.safe_dump(config, sort_keys=False).encode("utf-8")
            (directory / "capture.resolved.yaml").write_bytes(resolved)
            fields.update(
                resolved_config_file="capture.resolved.yaml",
                resolved_config_sha256=hashlib.sha256(resolved).hexdigest(),
            )
    return fields


def tool_revision():
    commit = dirty = None
    try:
        options = dict(
            cwd=ROOT_PATH, capture_output=True, text=True, check=True, timeout=3
        )
        commit = subprocess.run(["git", "rev-parse", "HEAD"], **options).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], **options).stdout)
    except (OSError, subprocess.SubprocessError):
        logging.getLogger(__name__).warning(
            "Git revision or worktree status unavailable for %s", ROOT_PATH
        )
    return dict(tool_commit=commit, tool_worktree_dirty=dirty)
