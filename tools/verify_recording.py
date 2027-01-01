"""Verify a CARLA 1.0 recording or published batch offline and emit a JSON report on stdout."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.verification import segment_summary, verify_batch, verify_recording

__all__ = ["main", "segment_summary", "verify_batch", "verify_recording"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--config",
        type=Path,
        help="Also require an exact SHA-256 match with this request YAML",
    )
    mode.add_argument(
        "--batch",
        action="store_true",
        help="Check published segments against batch_acceptance.json",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel decoders for --batch (default 1)",
    )
    args = parser.parse_args(argv)
    if args.workers < 1 or (not args.batch and args.workers != 1):
        parser.error("--workers must be positive and requires --batch")
    report = (
        verify_batch(args.recording, args.workers)
        if args.batch
        else verify_recording(args.recording, args.config)
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
