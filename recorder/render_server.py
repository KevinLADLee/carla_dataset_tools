"""Own one offscreen Linux CARLA server for the lifetime of a recording."""

import hashlib
import ipaddress
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import carla

ROOT = Path(__file__).resolve().parents[1]
VISIBILITY = ROOT / "config/rendering/visibility.ini"
LENS_COMMANDS = (
    "r.PathTracing.MaxFramePassCount 64,carla.RTLens.SyncModeBlockingReadback 1"
)


def stop_process_group(process):
    # The distribution's shell wrapper may exit while its Unreal child still owns the GPU.
    for sig, timeout in ((signal.SIGTERM, 15), (signal.SIGKILL, 5)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            process.poll()
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                process.wait(timeout=5)
                return
            time.sleep(0.1)
    process.wait(timeout=5)


@contextmanager
def launch(directory, host, port, mode):
    if sys.platform != "linux":
        raise RuntimeError("Managed CARLA startup requires the Linux Shipping package")
    import fcntl

    if mode not in {"capture", "stock"}:
        raise ValueError(f"Unknown render mode {mode!r}")
    if not ipaddress.ip_address(socket.gethostbyname(host)).is_loopback:
        raise ValueError("--launch-server requires a local host")
    if not 1 <= port <= 65532:
        raise ValueError(
            "The server needs four consecutive ports in the TCP port range"
        )
    package = Path(
        os.environ.get("CARLA_ROOT", ROOT.parent / "CARLA_1.0/Carla-1.0-Linux-Shipping")
    ).resolve()
    executable = package / "CarlaUnreal.sh"
    if not executable.is_file():
        raise FileNotFoundError(
            f"CARLA_ROOT does not contain CarlaUnreal.sh: {package}"
        )
    directory = Path(directory)
    source = VISIBILITY.read_bytes() if mode == "capture" else b"[SystemSettings]\n"
    with ExitStack() as stack:
        locks = Path(tempfile.gettempdir()) / f"carla-capture-ports-{os.getuid()}"
        locks.mkdir(mode=0o700, exist_ok=True)
        for number in range(port, port + 4):
            fcntl.flock(
                stack.enter_context((locks / str(number)).open("a")),
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(("127.0.0.1", number))
        user_dir = stack.enter_context(
            tempfile.TemporaryDirectory(prefix="carla-capture-")
        )
        config = Path(user_dir) / "Saved/Config/Linux/Engine.ini"
        config.parent.mkdir(parents=True)
        config.write_bytes(source)
        (directory / "Engine.ini").write_bytes(source)
        command = [
            str(executable),
            "-RenderOffScreen",
            "-quality-level=Epic",
            "-nosound",
            f"-carla-rpc-port={port}",
            f"-UserDir={user_dir}",
            f"-ExecCmds={LENS_COMMANDS}",
        ]
        launch_info = dict(
            mode=mode,
            arguments=command,
            engine_ini="Engine.ini",
            sha256=hashlib.sha256(source).hexdigest(),
        )
        log = stack.enter_context((directory / "render_server.log").open("w"))
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        stack.callback(stop_process_group, process)
        launch_info["launcher_pid"] = process.pid
        (directory / "render_server.json").write_text(
            json.dumps(launch_info, indent=2) + "\n"
        )
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(
                    f"CARLA server exited before becoming ready. See {log.name}"
                )
            try:
                # A client created before the RPC socket exists can keep a failed connection.
                with socket.create_connection((host, port), timeout=1):
                    pass
                client = carla.Client(host, port)
                client.set_timeout(2)
                version = client.get_server_version()
            except (OSError, RuntimeError):
                time.sleep(0.25)
                continue
            if version != "1.0":
                raise RuntimeError(f"Expected CARLA 1.0, received {version}")
            break
        else:
            raise TimeoutError(
                f"CARLA did not start within 120 seconds. See {log.name}"
            )
        yield launch_info
