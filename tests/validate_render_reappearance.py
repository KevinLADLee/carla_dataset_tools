"""Compatibility CLI for the Town10HD comparison scene and geometry audit."""
import argparse
import json
from pathlib import Path
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.quality.town10hd import comparison_scene
from tools.quality.reappearance import (
    VEHICLE_TAGS, VISIBILITY, add_camera_votes, audit, audit_stream_clocks, bind_frame,
    measure, raster_box, reappearance, transitions,
)


def write_scene(output):
    with output.open('x') as stream:
        yaml.safe_dump(comparison_scene(), stream, sort_keys=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    modes.add_parser('scene').add_argument('output', type=Path)
    auditor = modes.add_parser('audit')
    auditor.add_argument('recording', type=Path)
    auditor.add_argument('--expected-frames', type=int, default=480)
    args = parser.parse_args()
    if args.mode == 'scene':
        write_scene(args.output)
    else:
        result = audit(args.recording, args.expected_frames)
        print(json.dumps({k: v for k, v in result.items() if k != 'streams'}, indent=2))
        sys.exit(0 if result['both_types'] and (not result['misses'] or result['mode'] == 'stock') else 1)
