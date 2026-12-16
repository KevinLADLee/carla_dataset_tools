#!/usr/bin/env python3
"""Decode indexed observations in CARLA 1.0 recordings or completed batches."""

import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.config_manager import ConfigManager, ConfigValidationError
from core.recording_index import discover_recordings
from tests.validate_sensor_recording import validate_recording


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('.'),
                        help='Project root, raw_data directory, batch or single recording')
    parser.add_argument('--verbose', '-v', action='store_true', help='Show per-recording blueprint counts')
    args = parser.parse_args(argv)

    root = args.data_dir
    if (root / 'raw_data').is_dir():
        root = root / 'raw_data'
    try:
        runs = discover_recordings(root)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f'FAIL: {root}: {exc}\n')
    if not runs:
        parser.exit(1, f'No complete recordings found in {root}\n')

    totals = Counter()
    failed = 0
    for run in runs:
        try:
            config = ConfigManager().load_recording(run)
            counts = validate_recording(run, config)
            if not counts:
                raise ValueError('No sensor observations')
        except (ConfigValidationError, ValueError, KeyError, OSError) as exc:
            print(f'FAIL: {run}: {exc}', file=sys.stderr, flush=True)
            failed += 1
            continue
        totals.update(counts)
        print(f'PASS: {run} ({counts.total()} observations)', flush=True)
        if args.verbose:
            for blueprint, count in sorted(counts.items()):
                print(f'  {blueprint}: {count}')
    print(f'{len(runs) - failed}/{len(runs)} recordings passed, '
          f'{totals.total()} validated observations across {len(totals)} sensor types')
    return int(failed > 0)


if __name__ == '__main__':
    sys.exit(main())
