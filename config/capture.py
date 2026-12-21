"""Inputs shared by single and scheduled captures. No simulator or CLI imports."""
from dataclasses import dataclass, fields
import hashlib
from pathlib import Path
import sys

import yaml

from config.validation import ConfigValidationError


@dataclass(frozen=True)
class CaptureRequest:
    """One validated YAML and its effective settings. Treat the nested config as read-only."""
    config: dict
    source_bytes: bytes
    config_source: str
    map_override: str | None = None

    @classmethod
    def from_mapping(cls, config, *, source_bytes=None, config_source="in_memory"):
        """Adapt the dict-based Python API without consulting the current environment."""
        if source_bytes is None:
            if config_source in ('file', 'profile'):
                raise ValueError("A file-based recording requires the validated configuration source bytes")
            source_bytes = yaml.safe_dump(config, sort_keys=False).encode('utf-8')
        override = None
        if config_source == 'profile':
            requested = yaml.safe_load(source_bytes)['recording'].get('map')
            if config['recording']['map'] != requested:
                override = config['recording']['map']
        return cls(config, source_bytes, config_source, override)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.source_bytes).hexdigest()


@dataclass(frozen=True)
class RecorderOptions:
    """Process and endpoint options kept separate from the capture YAML."""
    host: str = '127.0.0.1'
    port: int = 2000
    tm_port: int | None = None
    launch_server: str | None = None
    batch_token: str | None = None
    output_root: Path | None = None

    @classmethod
    def from_args(cls, args):
        """Select only runtime options, even when a CLI adds its own arguments."""
        return cls(**{f.name: getattr(args, f.name, f.default) for f in fields(cls)})

    @property
    def traffic_manager_port(self) -> int:
        tm = self.tm_port
        if tm is None:
            tm = self.port + 3 if self.launch_server else 8000
        if not 1 <= tm <= 65535 or self.port <= tm <= self.port + 2:
            raise ConfigValidationError(f'Invalid or overlapping Traffic Manager port {tm}')
        if self.launch_server and tm != self.port + 3:
            raise ConfigValidationError('Managed server reserves RPC port + 3 for Traffic Manager')
        return tm

    def command(self, config: Path) -> list[str]:
        """Run the same request in an isolated recorder process."""
        script = Path(__file__).resolve().parents[1] / 'data_recorder.py'
        args = [sys.executable, str(script), '--config', str(config)]
        if self.output_root is not None:
            args.extend(['--output-root', str(self.output_root)])
        args.extend(['--host', self.host, '--port', str(self.port)])
        if self.launch_server:
            args.extend(['--launch-server', self.launch_server])
        if self.tm_port is not None:
            args.extend(['--tm-port', str(self.tm_port)])
        if self.batch_token is not None:
            args.extend(['--batch-token', self.batch_token])
        return args
