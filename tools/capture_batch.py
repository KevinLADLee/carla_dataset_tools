"""Run or resume ordered capture YAMLs on one or more dedicated CARLA worlds."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from batch import BatchOptions, batch_status, run_batch


def main(argv=None, *, command_factory=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "configs",
        type=Path,
        nargs="*",
        help="Ordered self-contained YAMLs. Omit on resume.",
    )
    parser.add_argument(
        "--host", help="Dedicated server, default 127.0.0.1 or previous host"
    )
    ports = parser.add_mutually_exclusive_group()
    ports.add_argument(
        "--port", type=int, help="RPC port, default 2000 or previous port"
    )
    ports.add_argument(
        "--ports",
        nargs="+",
        type=int,
        metavar="RPC",
        help="Two or more parallel worlds on one host. Reserve RPC through RPC+3 per instance.",
    )
    parser.add_argument(
        "--start-interval",
        type=float,
        metavar="SECONDS",
        help="Minimum time between launches to stagger GPU load (default 0)",
    )
    parser.add_argument(
        "--launch-server",
        choices=("capture", "stock"),
        nargs="?",
        const="capture",
        help="Start and stop a managed server per attempt",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        help="Total tries per job, default 2. Frozen on creation.",
    )
    parser.add_argument(
        "--retry-delay",
        type=float,
        metavar="SECONDS",
        help="Delay before a retry (default 2)",
    )
    parser.add_argument("--wait-lock", type=float, default=0, metavar="SECONDS")
    parser.add_argument(
        "--min-free-gib",
        type=float,
        help="Free space to retain before starting a job (default 1)",
    )
    parser.add_argument(
        "--gib-per-sim-hour",
        type=float,
        help="Add a duration-based disk estimate to the free space threshold (default 0)",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Read persisted status without starting a recorder",
    )
    args = parser.parse_args(argv)
    if args.ports is not None:
        args.ports = tuple(args.ports)
    root, configs, status = args.output, args.configs, args.status
    del args.output, args.configs, args.status
    try:
        options = BatchOptions(**vars(args))
    except ValueError as exc:
        parser.error(str(exc))
    try:
        if status:
            print(json.dumps(batch_status(root), indent=2, ensure_ascii=False))
            return 0
        return run_batch(
            root,
            configs,
            options=options,
            handle_signals=True,
            command_factory=command_factory,
        )
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"Batch error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
