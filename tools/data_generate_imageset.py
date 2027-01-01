"""Write a KITTI ImageSets list for a half-open range of frame numbers."""

import argparse


def generate_imageset_txt(filepath, start_frame, stop_frame, step=1):
    if not 0 <= start_frame < stop_frame or step < 1:
        raise ValueError("Expected 0 <= start < stop and step >= 1")
    with open(filepath, "x", encoding="ascii") as file:
        for i in range(start_frame, stop_frame, step):
            file.write(f"{i:06d}\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", help="New text file")
    parser.add_argument("start", type=int, help="First frame")
    parser.add_argument("stop", type=int, help="Exclusive upper bound")
    parser.add_argument("--step", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        generate_imageset_txt(args.output, args.start, args.stop, args.step)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
