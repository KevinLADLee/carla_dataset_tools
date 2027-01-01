"""Collect optional physics evidence or audit a Town10HD traffic-flow recording offline."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.capture import RecorderOptions
from config.config_manager import ConfigManager, ConfigValidationError
from core.verification.visibility import validate_probes
from tools.quality.town10hd import FLOW, probe_groups


def record(args):
    """Only this explicit command loads the simulator and attaches a ray observer."""
    request = ConfigManager().load_request(args.config)
    groups = validate_probes(
        request.config, args.visibility_probes or probe_groups(request.config)
    )
    from core.logger import configure_global_logging
    from tools.quality.capture import QualityRecorder

    configure_global_logging()
    directory = QualityRecorder(RecorderOptions.from_args(args), groups).record(request)
    return dict(recording=str(directory), cameras=len(groups), status="complete")


def audit(root, *, tracks_only=False, expected_frames=None):
    """An ordinary take has no physical ground truth for the first visible frame."""
    from tools.quality import reappearance, trajectory

    count = ConfigManager().load_recording(root)["recording"]["frame_total"]
    if expected_frames is not None and count != expected_frames:
        raise ValueError(
            f"Expected {expected_frames} world steps, recording requested {count}"
        )
    geometry = None if tracks_only else reappearance.audit(root, count)
    tracks = trajectory.audit(root)
    checks = dict(tracks["checks"])
    result = dict(
        recording=str(root),
        frames=tracks["samples"],
        decoded=tracks["decoded"],
        max_clock_offset_s=tracks["max_clock_offset_s"],
        crossings=tracks["instance_ids"],
        joint_events=len(tracks["events"]),
        checks=checks,
        first_frame_identity=None,
    )
    if geometry is not None:
        checks["vehicle_and_pedestrian_returns"] = geometry["both_types"]
        checks["no_first_frame_misses"] = not geometry["misses"]
        codes = geometry["instance_ids"]
        selected = codes.keys() | set(geometry["unbound_targets"])
        walkers = tracks["instance_ids"]
        checks["walker_ids_match"] = all(
            codes.get(k) == walkers[k] for k in selected & walkers.keys()
        )
        result["first_frame_identity"] = {
            k: geometry[k] for k in ("cases", "misses", "unbound_targets")
        }
    result["passed"] = all(checks.values())
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    live = modes.add_parser(
        "record", help="Start a dedicated local server and record first-hit rays"
    )
    live.add_argument(
        "--config",
        type=Path,
        default=FLOW,
        help="Ordinary capture YAML (default: Town10HD flow)",
    )
    live.add_argument("--output-root", type=Path, required=True)
    live.add_argument("--host", default="127.0.0.1")
    live.add_argument("--port", type=int, default=2000)
    live.add_argument(
        "--launch-server",
        choices=("capture", "stock"),
        nargs="?",
        const="capture",
        default="capture",
        help="Managed renderer mode. Use stock for a renderer comparison only.",
    )
    live.add_argument(
        "--visibility-probes",
        nargs="+",
        action="append",
        metavar="NAME",
        help="Instance camera rig/name followed by named targets. Repeat per camera. "
        "Defaults to ego_vehicle instance cameras, other vehicles and crossing walkers.",
    )
    offline = modes.add_parser(
        "audit", help="Check trajectories and geometric first-frame identity"
    )
    offline.add_argument("recording", type=Path)
    offline.add_argument("--expected-frames", type=int)
    offline.add_argument(
        "--tracks-only",
        action="store_true",
        help="For ordinary recordings, verify natural occlusion without claiming geometric identity",
    )
    args = parser.parse_args(argv)
    try:
        if args.mode == "record":
            # Keep the JSON result separate from the live recorder's progress log.
            with redirect_stdout(sys.stderr):
                result = record(args)
        else:
            result = audit(
                args.recording,
                tracks_only=args.tracks_only,
                expected_frames=args.expected_frames,
            )
    except (
        ConfigValidationError,
        ValueError,
        RuntimeError,
        OSError,
        KeyError,
        ImportError,
    ) as exc:
        result = dict(passed=False, error=str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0 if result.get("passed", True) else 1


if __name__ == "__main__":
    sys.exit(main())
