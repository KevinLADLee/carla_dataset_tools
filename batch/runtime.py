"""Resolve a single server or a pool and hold its reservations across recorder processes."""

import fcntl
import ipaddress
import math
import os
import socket
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

from config.capture import RecorderOptions
from core import check
from core.batch_plan import initial_reservation
from core.frame_sources import validate_instances

from .state import read_json

ROOT = Path(__file__).resolve().parents[1]
LOCK_DIR = Path("/tmp") / f"carla-capture-batch-{os.getuid()}"
LIMITS = dict(min_free_gib=1, gib_per_sim_hour=0, retry_delay=2, start_interval=0)


def _limit(field, value):
    check(
        math.isfinite(value) and value >= 0, f"{field} must be non-negative and finite"
    )
    return value


@dataclass(frozen=True, kw_only=True)
class BatchOptions:
    """Unspecified fields inherit persisted values when resuming a batch."""

    host: str | None = None
    port: int | None = None
    ports: tuple[int, ...] | None = None
    launch_server: str | None = None
    max_attempts: int | None = None
    wait_lock: float = 0
    min_free_gib: float | None = None
    gib_per_sim_hour: float | None = None
    retry_delay: float | None = None
    start_interval: float | None = None

    def __post_init__(self):
        if self.port is not None and self.ports is not None:
            raise ValueError("Specify either port or ports")
        for field in ("wait_lock", *LIMITS):
            value = getattr(self, field)
            if value is not None:
                _limit(field, value)


@dataclass(frozen=True)
class Runtime:
    server: RecorderOptions
    instances: list[dict] | None
    limits: dict

    @property
    def settings(self):
        server = dict(
            host=self.server.host,
            port=self.server.port,
            launch_server=self.server.launch_server,
        )
        return dict(server=server, limits=self.limits)

    def target(self, output, endpoint):
        if endpoint is None:
            return replace(self.server, output_root=output)
        return replace(
            self.server,
            output_root=output,
            port=endpoint["port"],
            tm_port=endpoint["tm_port"],
            batch_token=endpoint["token"],
        )


def resolve(options, state, pool):
    """Validate the original pool even if a crash preceded the first state write."""
    check(
        isinstance(state, dict) and isinstance(state.get("server", {}), dict),
        "Invalid saved batch settings",
    )
    if pool and not state:
        first = pool["instances"][0]
        state = dict(
            instances=pool["instances"],
            limits=pool["limits"],
            server=dict(
                host=first["host"],
                port=first["port"],
                launch_server=pool["launch_server"],
            ),
        )
    saved, previous = state.get("server", {}), state.get("instances")

    def setting(field, defaults, default=None):
        # Zero is a valid explicit override for delays and disk reservations.
        value = getattr(options, field)
        return defaults.get(field, default) if value is None else value

    host = setting("host", saved, RecorderOptions.host)
    if not isinstance(host, str) or not host.strip():
        raise ValueError("Expected a nonempty CARLA host")
    port = setting("port", saved, RecorderOptions.port)
    launch = setting("launch_server", saved)
    if (
        type(port) is not int
        or not 1 <= port <= 65532
        or launch not in (None, "capture", "stock")
    ):
        raise ValueError("Invalid RPC port or render mode")
    ports = options.ports
    if previous is not None:
        validate_instances(previous)
        if options.port is not None:
            raise ValueError(
                "Use --ports to resume a parallel batch or omit server options"
            )
        if ports is None:
            ports = [item["port"] for item in previous]
    instances = None
    if ports is not None:
        instances = [dict(host=host, port=p, tm_port=p + 3) for p in ports]
        validate_instances(instances)
        if state and (instances != previous or launch != saved.get("launch_server")):
            raise ValueError("Cannot change the instance pool or launch mode on resume")
        port = ports[0]
    if pool and (pool["instances"] != instances or pool["launch_server"] != launch):
        raise ValueError("Server settings differ from the frozen plan")
    if not instances and not launch and port <= 8000 <= port + 2:
        raise ValueError("External CARLA port range overlaps Traffic Manager port 8000")
    limits = {}
    for field, default in LIMITS.items():
        value = setting(field, state.get("limits", {}), default)
        limits[field] = _limit(field, value)
    return Runtime(
        RecorderOptions(host=host, port=port, launch_server=launch), instances, limits
    )


def _endpoints(runtime):
    server = runtime.server
    address = ipaddress.ip_address(socket.gethostbyname(server.host))
    host = (
        "127.0.0.1" if address.is_loopback or address.is_unspecified else str(address)
    )
    ports = (
        [item["port"] for item in runtime.instances]
        if runtime.instances
        else [server.port]
    )
    endpoints = {(host, p) for port in ports for p in range(port, port + 3)}
    # Traffic Manager listens on the recorder machine even for a remote server.
    for port in ports:
        tm = port + 3 if runtime.instances else server.traffic_manager_port
        endpoints.update(((host, tm), ("127.0.0.1", tm)))
    return sorted(endpoints)


def acquire(fd, name, deadline):
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Batch or server still active: {name}. Use --wait-lock SECONDS."
                )
            time.sleep(0.1)


@contextmanager
def exclusive(root, options):
    """The recorder inherits the locks, including across a scheduler SIGKILL."""
    deadline = time.monotonic() + options.wait_lock
    with ExitStack() as stack:
        directory = os.open(root, os.O_DIRECTORY | os.O_RDONLY)
        # Close only our references. LOCK_UN would also unlock an orphaned recorder.
        stack.callback(os.close, directory)
        acquire(directory, root, deadline)
        state_path = root / "batch_state.json"
        pool, defaults = initial_reservation(root)
        state = read_json(state_path) if state_path.exists() else defaults
        runtime = resolve(options, state, pool)
        # A private TMPDIR must not partition locks for the same CARLA world.
        LOCK_DIR.mkdir(mode=0o700, exist_ok=True)
        check(
            not LOCK_DIR.is_symlink() and LOCK_DIR.stat().st_uid == os.getuid(),
            f"Unsafe lock directory: {LOCK_DIR}",
        )
        fds = [directory]
        for host, port in _endpoints(runtime):
            endpoint = LOCK_DIR / f"{host}-{port}"
            server = stack.enter_context(endpoint.open("a"))
            acquire(server.fileno(), endpoint, deadline)
            fds.append(server.fileno())
        yield runtime, tuple(fds)
