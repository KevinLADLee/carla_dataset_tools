"""Shared process and endpoint options for single and scheduled captures."""
from dataclasses import dataclass
from pathlib import Path
import sys


@dataclass(frozen=True)
class RecorderOptions:
    """Process and endpoint options kept separate from the capture YAML."""
    host: str = '127.0.0.1'
    port: int = 2000
    tm_port: int | None = None
    launch_server: str | None = None
    batch_token: str | None = None
    output_root: Path | None = None
    visibility_probes: list[list[str]] | None = None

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
        for group in self.visibility_probes or ():
            args.extend(['--visibility-probes', *group])
        return args
