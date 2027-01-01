"""Record a short drive, verify every frame and render an RGB and LiDAR preview."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from config.capture import RecorderOptions
from config.config_manager import ConfigManager, ConfigValidationError
from core.verification import verify_recording
from recorder.session import DataRecorder
from tools.config_capture import generate_config
from tools.preview_recording import Recording, render


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--duration", default="3", help="Simulated seconds")
    parser.add_argument("--map", default="Town01_Opt", help="Installed CARLA map")
    parser.add_argument("--weather", default="ClearNoon", help="CARLA weather preset")
    parser.add_argument(
        "--port", type=int, default=3470, help="First of four free ports"
    )
    args = parser.parse_args(argv)

    # The recorder archives the original YAML as capture.yaml in its own new directory.
    with TemporaryDirectory() as directory:
        scene = Path(directory) / "scene.yaml"
        generate_config(
            scene, duration=args.duration, map_name=args.map, weather=args.weather
        )
        request = ConfigManager().load_request(scene)
        options = RecorderOptions(port=args.port, launch_server="capture")
        print(
            f"Recording {args.duration} s in {args.map} ({args.weather})...", flush=True
        )
        run = DataRecorder(options).record(request)
        print(f"Recording saved to {run}", flush=True)
        report = verify_recording(run, scene)
        if not report["passed"]:
            raise SystemExit(f"Verification failed: {report['error']}")

    print(
        f"Verified {report['verified_frame_groups']} frame groups. Rendering preview...",
        flush=True,
    )
    preview = run / "preview.mp4"
    render(Recording(run), preview, max_seconds=15, full=False)
    print(f"Open {preview}")


if __name__ == "__main__":
    try:
        main()
    except (ConfigValidationError, OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Demo failed: {exc}") from exc
