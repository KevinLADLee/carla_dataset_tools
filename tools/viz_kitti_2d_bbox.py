#!/usr/bin/python3
import glob
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

sys.path.append(Path(__file__).parent.parent.as_posix())
from tools._kitti_view import KITTI_COLORS_BGR, parse_label
from tools._view_cli import example_parser, number

DEFAULT_COLOR_BGR = (0, 255, 255)  # Yellow
RED = (0, 0, 255)
WHITE = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX
# Anomaly detection thresholds
MIN_BBOX_WIDTH = MIN_BBOX_HEIGHT = MIN_BBOX_AREA = 1
WINDOW_TITLE = "KITTI 2D BBox Visualization"


def load_kitti_label(label_path: str) -> List[Dict]:
    """Require every nonempty KITTI label row, including any optional score, to be valid."""
    labels = []
    with open(label_path, encoding="utf-8") as stream:
        for line_num, line in enumerate(stream, 1):
            if not (parts := line.split()):
                continue
            try:
                labels.append(dict(parse_label(parts, strict=True), line_num=line_num))
            except ValueError as exc:
                raise ValueError(f"{label_path}:{line_num}: {exc}") from exc
    return labels


def _save_image(path, image):
    if not cv2.imwrite(path, image):
        raise OSError(f"Failed to save image {path}")


def validate_bbox(bbox_2d: List[float], image_width: int, image_height: int) -> Dict:
    """Check the xyxy bounds and dimensions, keeping all anomalies in display order."""
    x_min, y_min, x_max, y_max = bbox_2d
    width, height = x_max - x_min, y_max - y_min
    area = width * height
    anomalies = []
    for name, value, minimum in [
        ("Width", width, MIN_BBOX_WIDTH),
        ("Height", height, MIN_BBOX_HEIGHT),
        ("Area", area, MIN_BBOX_AREA),
    ]:
        if value < minimum:
            anomalies.append(f"{name} too small: {value:.1f}")
    anomalies += [
        f"Negative/zero {k}: {n:.1f}"
        for k, n in [("width", width), ("height", height)]
        if n <= 0
    ]
    axes = [("x", x_min, x_max, image_width), ("y", y_min, y_max, image_height)]
    anomalies += [f"{k}_min out of bounds: {lo:.1f}" for k, lo, _, _ in axes if lo < 0]
    anomalies += [
        f"{k}_max out of bounds: {hi:.1f} > {limit}"
        for k, _, hi, limit in axes
        if hi > limit
    ]
    anomalies += [
        f"Inverted {k}: {lo:.1f} > {hi:.1f}" for k, lo, hi, _ in axes if lo > hi
    ]
    return dict(
        width=width,
        height=height,
        area=area,
        is_valid=not anomalies,
        anomalies=anomalies,
    )


def _caption(image, text, x, y, color, *, panel=False):
    (width, height), baseline = cv2.getTextSize(text, FONT, 0.5, 1)
    padding = 5 if panel else 0
    if not panel:
        y = max(y - 5, height + 5)
    top = (x - padding, y - height - baseline)
    bottom = (x + width + padding, y + baseline)
    cv2.rectangle(image, top, bottom, color, -1)
    cv2.putText(image, text, (x, y if panel else y - baseline), FONT, 0.5, WHITE, 1)


def draw_bbox_on_image(
    image: np.ndarray,
    labels: List[Dict],
    show_details: bool = True,
    filter_types: Optional[List[str]] = None,
    highlight_anomalies: bool = True,
) -> Tuple[np.ndarray, Dict]:
    """Draw selected labels on a BGR copy and report counts by validity and object type."""
    annotated = image.copy()
    height, width = image.shape[:2]
    stats = dict(total_objects=0, valid_objects=0, anomalous_objects=0, by_type={})
    counts = stats["by_type"]
    for label in labels:
        kind = label["type"]
        if filter_types and kind not in filter_types:
            continue
        stats["total_objects"] += 1
        counts[kind] = counts.get(kind, 0) + 1
        left, top, right, bottom = map(int, label["bbox_2d"])
        check = validate_bbox(label["bbox_2d"], width, height)
        valid = check["is_valid"]
        stats["valid_objects" if valid else "anomalous_objects"] += 1
        highlight = not valid and highlight_anomalies
        color = RED if highlight else KITTI_COLORS_BGR.get(kind, DEFAULT_COLOR_BGR)
        thickness = 3 if highlight else 2
        cv2.rectangle(annotated, (left, top), (right, bottom), color, thickness)
        text = kind
        if show_details:
            if label["truncated"] > 0:
                text += f" T:{label['truncated']:.2f}"
            if label["occluded"] > 0:
                text += f" O:{label['occluded']}"
            if not valid:
                text += " ⚠"
        _caption(annotated, text, left, top, color)
        if show_details and not valid:
            for i, anomaly in enumerate(check["anomalies"][:3], 1):
                pos = (left, bottom + 15 * i)
                cv2.putText(annotated, f"  {anomaly}", pos, FONT, 0.4, RED, 1)
    return annotated, stats


def _annotate(path, labels, details, kinds):
    if (image := cv2.imread(path)) is None:
        raise OSError(f"Failed to load image {path}")
    return draw_bbox_on_image(image, load_kitti_label(labels), details, kinds)


def visualize_single_image(
    image_path: str,
    label_path: str,
    show_details: bool = True,
    filter_types: Optional[List[str]] = None,
    save_path: Optional[str] = None,
) -> None:
    annotated, stats = _annotate(image_path, label_path, show_details, filter_types)
    info_text = [
        f"Image: {os.path.basename(image_path)}",
        "Objects: {total_objects} (Valid: {valid_objects}, Anomalous: {anomalous_objects})".format(
            **stats
        ),
    ]
    if stats["by_type"]:
        counts = sorted(stats["by_type"].items())
        info_text.append("Types: " + ", ".join(f"{k}:{v}" for k, v in counts))
    for i, text in enumerate(info_text, 1):
        _caption(annotated, text, 10, i * 20, (0, 0, 0), panel=True)
    if save_path:
        _save_image(save_path, annotated)
        print(f"Saved annotated image to: {save_path}")
    else:
        cv2.imshow(WINDOW_TITLE, annotated)
        print("Press any key to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def visualize_directory(
    image_dir: str,
    label_dir: str,
    show_details: bool = True,
    filter_types: Optional[List[str]] = None,
    save_dir: Optional[str] = None,
    fps: int = 10,
) -> None:
    image_files = sorted(glob.glob(os.path.join(image_dir, "*.png")))
    if not image_files:
        raise ValueError(f"No PNG images found in {image_dir}")
    print(f"Found {len(image_files)} images")
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    delay = int(1000 / fps)  # Delay in milliseconds
    for idx, image_path in enumerate(image_files, 1):
        frame_id = Path(image_path).stem
        labels = os.path.join(label_dir, f"{frame_id}.txt")
        annotated, _ = _annotate(image_path, labels, show_details, filter_types)
        frame_info = f"Frame {idx}/{len(image_files)} - {frame_id}"
        origin = (10, annotated.shape[0] - 10)
        cv2.putText(annotated, frame_info, origin, FONT, 0.6, WHITE, 2)
        if save_dir:
            save_path = os.path.join(save_dir, f"{frame_id}_annotated.png")
            _save_image(save_path, annotated)
            print(f"Saved {idx}/{len(image_files)}: {save_path}")
        else:
            cv2.imshow(WINDOW_TITLE, annotated)
            if (key := cv2.waitKey(delay) & 0xFF) in (ord("q"), 27):  # q or ESC
                print("Visualization interrupted by user")
                break
            elif key == ord(" "):
                print("Paused. Press any key to continue...")
                cv2.waitKey(0)
    if not save_dir:
        cv2.destroyAllWindows()


def main():
    parser = example_parser(
        "Visualize KITTI 2D bounding boxes on images",
        "python tools/viz_kitti_2d_bbox.py",
        (
            "Visualize single image",
            "--image dataset/kitti_object/training/image_2/000001.png \\\n"
            "                               --label dataset/kitti_object/training/label_2/000001.txt",
        ),
        (
            "Read image_2 and label_2 from the training directory",
            "--kitti-dir dataset/kitti_object/training --fps 10",
            "--kitti-dir dataset/kitti_object/training --filter Car,Pedestrian --save output_dir",
        ),
    )
    arg = parser.add_argument
    arg("--image", help="Single image file path")
    arg("--label", help="Single label file path")
    arg(
        "--kitti-dir",
        help="Directory containing image_2 and label_2 subdirectories",
    )
    arg(
        "--no-details",
        action="store_true",
        help="Hide detailed information (truncated, occluded, etc.)",
    )
    arg(
        "--filter",
        help="Comma-separated list of object types to display (e.g., Car,Pedestrian)",
    )
    arg(
        "--save",
        help="Output image file in single mode, directory in batch mode",
    )
    number(parser, "--fps", 10, "Frames per second for directory animation")
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("--fps must be positive")
    try:
        _run(args)
    except (OSError, ValueError, cv2.error) as exc:
        parser.error(str(exc))


def _run(args):
    options = dict(
        show_details=not args.no_details,
        filter_types=args.filter.split(",") if args.filter else None,
    )
    if args.image and args.label:
        visualize_single_image(args.image, args.label, save_path=args.save, **options)
    elif args.kitti_dir:
        visualize_directory(
            os.path.join(args.kitti_dir, "image_2"),
            os.path.join(args.kitti_dir, "label_2"),
            save_dir=args.save,
            fps=args.fps,
            **options,
        )
    else:
        print(
            "Error: Please provide either:\n  1. --image and --label for single image mode"
        )
        print(
            "  2. --kitti-dir for directory mode\n\nRun with --help for more information"
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
