"""Check a recording's last published index segment and optionally mark an orphaned run."""

import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.index_checkpoint import recover_interrupted, verify_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument(
        "--mark-interrupted",
        action="store_true",
        help="Mark a stopped running take partial (failed if empty). No data files are changed.",
    )
    args = parser.parse_args()
    try:
        if args.mark_interrupted:
            manifest = recover_interrupted(args.recording)
        else:
            manifest = json.loads((args.recording / "dataset_info.json").read_bytes())
            if "index_checkpoint" not in manifest:
                raise ValueError("This recording predates segmented indexing")
            verify_checkpoint(args.recording, manifest)
        state = manifest["index_checkpoint"]
        print(
            json.dumps(
                dict(
                    recording=str(args.recording),
                    status=manifest["status"],
                    committed_segments=state["segments"],
                    complete_frame_groups=manifest["complete_frame_groups"],
                    last_complete_frame=manifest["last_complete_frame"],
                    verified_indices=list(state["files"]),
                ),
                indent=2,
            )
        )
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(1, f"Cannot verify or recover {args.recording}: {exc}\n")


if __name__ == "__main__":
    main()
