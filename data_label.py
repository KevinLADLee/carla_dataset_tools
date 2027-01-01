"""Check frame and timestamp alignment of raw camera, LiDAR and world inputs for labeling."""

import argparse
import sys
from pathlib import Path

from core.publication import discover_recordings
from core.recording_index import LabelFrames, sensor_catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Recording or batch directory")
    parser.add_argument("--actor", help="Rig name (default: all camera/LiDAR rigs)")
    parser.add_argument(
        "--sensor", action="append", help="Select a stream by name (repeatable)"
    )
    parser.add_argument(
        "--with-world", action="store_true", help="Include world snapshots"
    )
    args, failed = parser.parse_args(), False
    try:
        runs = discover_recordings(args.recording)
        if not runs:
            raise ValueError(f"No complete recordings in {args.recording}")
        for run in runs:
            label = (
                run.relative_to(args.recording.resolve()) if len(runs) > 1 else run.name
            )
            catalog = {
                a: [
                    n
                    for n, t in sensors.items()
                    if t.startswith(("sensor.camera.", "sensor.lidar."))
                ]
                for a, sensors in sensor_catalog(run).items()
            }
            actors = (
                [args.actor]
                if args.actor
                else [a for a, names in catalog.items() if names]
            )
            if not actors:
                raise ValueError(f"No camera or LiDAR rigs in {run}")
            for actor in actors:
                supported = catalog.get(actor, [])
                names = args.sensor or supported
                if not names or set(names) - set(supported):
                    raise ValueError(
                        f"{run}/{actor}: choose camera or LiDAR streams from {supported}"
                    )
                reader, valid = LabelFrames(run, actor, names, world=args.with_world), 0
                for frame in reader.clock:
                    try:
                        reader.read(frame)
                        valid += 1
                    except (ValueError, OSError) as exc:
                        print(f"{label}: {exc}", file=sys.stderr)
                        failed = True
                print(
                    f"{label}/{actor}: {valid}/{len(reader.clock)} frames, {len(names)} sensors"
                )
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Label check failed: {exc}\n")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
