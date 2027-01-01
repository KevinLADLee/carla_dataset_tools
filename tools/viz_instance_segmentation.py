#!/usr/bin/env python3
"""Inspect CARLA 1.0 raw instance masks and their image-space bounds."""

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.instances import instance_ids
from core.semantic_palette import CARLA_LABELS, UNKNOWN_RGB


def get_label_info(label_id):
    if label_id in CARLA_LABELS:
        return CARLA_LABELS[label_id]
    return dict(
        name=f"Unknown_{label_id}",
        color=UNKNOWN_RGB,
        description="Unknown semantic tag",
    )


def _bounds(mask):
    # OpenCV returns a half-open rectangle. Reports and drawing use inclusive bounds.
    x, y, width, height = cv.boundingRect(mask.view(np.uint8))
    right, bottom = x + width - 1, y + height - 1
    return dict(
        x_min=x,
        y_min=y,
        x_max=right,
        y_max=bottom,
        center=((x + right) // 2, (y + bottom) // 2),
        width=width,
        height=height,
    )


def extract_instances(image, filter_background=True, min_pixels=1):
    """Group nonzero pixels by (semantic tag, instance ID), retaining masks and inclusive bounds."""
    if min_pixels < 1:
        raise ValueError("min_pixels must be at least 1")
    codes, tags = instance_ids(image), image[:, :, 2]
    # Ignore static scenery in the foreground-only view, including rocks.
    background_tags = (0, 1, 2, 3, 4, 5, 9, 10, 11, 22, 23, 24, 25, 26, 27, 28, 29)
    valid = codes != 0
    if filter_background:
        valid &= ~np.isin(tags, background_tags)
    # A code is scoped to the semantic tag in this image.
    keys = (tags.astype(np.uint32) << 16) | codes
    unique, counts = np.unique(keys[valid], return_counts=True)
    instances = []
    for key, count in zip(unique, counts):
        if count < min_pixels:
            continue
        tag, code = divmod(int(key), 65536)
        mask = keys == key
        instance = dict(
            instance_id=code,
            tag_id=tag,
            tag_info=get_label_info(tag),
            mask=mask,
            bbox=_bounds(mask),
            pixel_count=int(count),
        )
        instances.append(instance)
    return instances


def _by_tag(instances):
    groups = defaultdict(list)
    for instance in instances:
        groups[instance["tag_id"]].append(instance)
    return groups


def _draw_tag(image, text, left, y):
    font = cv.FONT_HERSHEY_SIMPLEX
    (w, h), _ = cv.getTextSize(text, font, 0.5, 1)
    y = max(y, h + 5)
    x = min(max(left, 5), image.shape[1] - w - 10)
    cv.rectangle(image, (x, y - h - 3), (x + w + 6, y + 3), (0, 0, 0), -1)
    cv.putText(image, text, (x + 3, y), font, 0.5, (255, 255, 255), 1)
    return y - h - 8


def draw_instance_annotations(image, instances, output_path=None, show_legend=True):
    """Return an annotated RGB copy of a raw BGRA instance mask."""
    annotated = cv.cvtColor(image, cv.COLOR_BGRA2RGB)
    tag_stats = _by_tag(instances)
    filter_mode = (
        "background filtered" if instances else "no foreground objects detected"
    )
    print(
        f"\nFound {len(instances)} foreground instances, {len(tag_stats)} semantic tag types ({filter_mode}):",
        "=" * 80,
        sep="\n",
    )
    for i, instance in enumerate(instances):
        bbox, tag_info = instance["bbox"], instance["tag_info"]
        start = bbox["x_min"], bbox["y_min"]
        end = bbox["x_max"], bbox["y_max"]
        cv.rectangle(annotated, start, end, tag_info["color"], 2)
        title = f"{tag_info['name']}({instance['tag_id']})"
        y = _draw_tag(
            annotated, f"ID:{instance['instance_id']}", start[0], start[1] - 10
        )
        _draw_tag(annotated, title, start[0], y)
        if i % 5 == 0 or i == len(instances) - 1:
            print(f"Instance {i + 1}:\n  Instance ID: {instance['instance_id']}")
            print(
                f"  Semantic tag: {tag_info['name']} (ID: {instance['tag_id']}) - {tag_info['description']}"
            )
            print(
                "  Bounding box: ({x_min}, {y_min}) -> ({x_max}, {y_max})\n"
                "  Size: {width} x {height} pixels\n  Center: {center}".format(**bbox)
            )
            print(f"  Pixel count: {instance['pixel_count']}", "-" * 40, sep="\n")
    print("\nForeground semantic tag statistics:", "-" * 40, sep="\n")
    for tag_id, group in tag_stats.items():
        print(f"{get_label_info(tag_id)['name']} (ID:{tag_id}): {len(group)} instances")
    print("\nFilter description:\nDefault filtered background objects include:")
    print("- Roads, sidewalks, buildings, sky, vegetation and other static backgrounds")
    print(
        "- Kept: Vehicles, pedestrians, traffic lights, traffic signs and other dynamic or interactive objects"
    )
    if output_path:
        if not cv.imwrite(output_path, cv.cvtColor(annotated, cv.COLOR_RGB2BGR)):
            raise OSError(f"Could not write {output_path}")
        print(f"\nAnnotated image saved to: {output_path}")
    return annotated


def _report(instances, path, size):
    yield "CARLA Instance Segmentation Analysis Report"
    yield "=" * 60
    yield f"Image file: {path}"
    yield f"Image size: {size}"
    yield f"Number of instances detected: {len(instances)}\n"
    yield "Instances grouped by semantic tag:"
    yield "-" * 40
    for tag, group in _by_tag(instances).items():
        yield f"{get_label_info(tag)['name']} (ID: {tag}): {len(group)}  instances"
        for obj in group:
            details = "Position:({x_min},{y_min})-({x_max},{y_max}), Size: {width}x{height}".format(
                **obj["bbox"]
            )
            yield f"  Instance ID: {obj['instance_id']}, {details}"
        yield ""


def analyze_instance_image(
    image_path, output_dir=None, show_plot=True, filter_background=True, min_pixels=1
):
    """Inspect a BGRA8 mask and optionally write an annotated PNG and text report."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file does not exist: {image_path}")
    print(f"Analyzing image: {image_path}")
    if (image := cv.imread(image_path, cv.IMREAD_UNCHANGED)) is None:
        raise ValueError(f"Unable to read image file: {image_path}")
    if image.ndim != 3 or image.shape[2] != 4 or image.dtype != np.uint8:
        raise ValueError(f"Expected BGRA8 instance mask: {image_path}")
    height, width = image.shape[:2]
    print(f"Image size: {width}x{height}")
    if filter_background:
        print(
            "Background filtering enabled - ignoring roads, buildings, sky and other background objects"
        )
    instances = extract_instances(image, filter_background, min_pixels)
    if not instances:
        print("No instances detected")
    output_path = None
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"{path.stem}_annotated.png")
        report_path = os.path.join(output_dir, f"{path.stem}_report.txt")
        with open(report_path, "w", encoding="utf-8") as report:
            for line in _report(instances, image_path, f"{width}x{height}"):
                print(line, file=report)
        print(f"Analysis report saved to: {report_path}")
    annotated_image = draw_instance_annotations(image, instances, output_path)
    if show_plot:
        try:
            import matplotlib.pyplot as plt

            plt.figure(figsize=(16, 8))
            raw = cv.cvtColor(image, cv.COLOR_BGRA2RGB)
            views = [
                ("Raw Instance Segmentation Image (Raw Encoding)", raw),
                ("Annotated Instance Segmentation Image", annotated_image),
            ]
            for i, (title, pixels) in enumerate(views, 1):
                plt.subplot(1, 2, i)
                plt.title(title, fontsize=12)
                plt.imshow(pixels)
                plt.axis("off")
            plt.tight_layout()
            plt.show()
        except ImportError as exc:
            raise ValueError(
                "Plotting requires matplotlib. Use --no-plot for file output."
            ) from exc


def main():
    parser = argparse.ArgumentParser(
        description="CARLA Instance Segmentation Image Analysis Tool"
    )
    arg = parser.add_argument
    arg("input", help="Input instance segmentation image path")
    arg("-o", "--output", help="Output directory path")
    arg(
        "--no-plot",
        action="store_true",
        help="Disable the interactive Matplotlib window",
    )
    arg(
        "--include-background",
        action="store_true",
        help="include background objects (roads, buildings, etc.), filter background by default",
    )
    arg("-v", "--verbose", action="store_true", help="verbose output")
    arg(
        "--min-pixels",
        type=int,
        default=1,
        help="Minimum pixels to display per instance",
    )
    args = parser.parse_args()
    if args.min_pixels < 1:
        parser.error("--min-pixels must be at least 1")
    print(
        parser.description,
        "Reads raw CARLA 1.0 instance segmentation PNGs",
        "=" * 60,
        f"Input file: {args.input}",
        sep="\n",
    )
    if args.output:
        print(f"Output directory: {args.output}")
    print(
        f"Background filtering: {'disabled' if args.include_background else 'enabled (default)'}\n"
    )
    try:
        analyze_instance_image(
            args.input,
            args.output,
            not args.no_plot,
            not args.include_background,
            args.min_pixels,
        )
    except (OSError, ValueError, cv.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
