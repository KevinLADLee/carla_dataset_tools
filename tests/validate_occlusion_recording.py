"""Compatibility entry point for the Town10HD trajectory and natural occlusion audit."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.quality.trajectory import (
    Box, SIGNS, aligned_rows, analyze, audit, bind, check, events_for, instances, pose, project,
    rgb_boundary_alignment, view,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    args = parser.parse_args()
    result = audit(args.recording)
    print(json.dumps({k: v for k, v in result.items() if k != "frames"}, indent=2))
    return 0 if all(result["checks"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
