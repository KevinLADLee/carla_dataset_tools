"""Check frame and timestamp alignment of raw camera, LiDAR and world inputs for labeling."""

import argparse
import sys
from pathlib import Path

from core.publication import discover_recordings
from core.recording_index import LabelFrames, sensor_catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path, help='Recording or batch directory')
    parser.add_argument('--actor', help='Rig name (default: all camera/LiDAR rigs)')
    parser.add_argument('--sensor', action='append', help='Select a stream by name (repeatable)')
    parser.add_argument('--with-world', action='store_true', help='Include world snapshots')
    args = parser.parse_args()
    failed = False
    try:
        runs = discover_recordings(args.recording)
        if not runs:
            raise ValueError(f'No complete recordings in {args.recording}')
        for run in runs:
            label = run.relative_to(args.recording.resolve()) if len(runs) > 1 else run.name
            catalog = sensor_catalog(run)
            actors = [args.actor] if args.actor else [
                a for a, sensors in catalog.items()
                if any(t.startswith(('sensor.camera.', 'sensor.lidar.')) for t in sensors.values())
            ]
            if not actors:
                raise ValueError(f'No camera or LiDAR rigs in {run}')
            for actor in actors:
                supported = [n for n, t in catalog.get(actor, {}).items()
                             if t.startswith(('sensor.camera.', 'sensor.lidar.'))]
                names = args.sensor or supported
                if not names or set(names) - set(supported):
                    raise ValueError(f'{run}/{actor}: choose camera or LiDAR streams from {supported}')
                reader = LabelFrames(run, actor, names, world=args.with_world)
                valid = 0
                for frame in reader.clock:
                    try:
                        reader.read(frame)
                        valid += 1
                    except (ValueError, OSError) as exc:
                        print(f'{label}: {exc}', file=sys.stderr)
                        failed = True
                print(f'{label}/{actor}: {valid}/{len(reader.clock)} frames, {len(names)} sensors')
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f'Label check failed: {exc}\n')
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
