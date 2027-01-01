"""Keep one dedicated offscreen CARLA server running for a second terminal."""

import argparse
import signal
import sys
from pathlib import Path
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from recorder.render_server import launch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--port", type=int, default=2000, help="First of four free ports"
    )
    args = parser.parse_args()
    output = ROOT / "raw_data"
    output.mkdir(exist_ok=True)
    logs = mkdtemp(prefix="server-", dir=output)
    print(f"Server logs: {logs}", flush=True)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        with launch(logs, "127.0.0.1", args.port, "capture"):
            print(f"Ready on port {args.port}. Press Ctrl+C to stop.", flush=True)
            while True:
                signal.pause()
    except KeyboardInterrupt:
        print("Server stopped.")
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Server startup failed: {exc}\n")


if __name__ == "__main__":
    main()
