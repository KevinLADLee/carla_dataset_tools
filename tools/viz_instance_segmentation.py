#!/usr/bin/env python3
"""Inspect CARLA 1.0 raw instance masks and their image-space bounds."""
import argparse
import os
import sys
import cv2 as cv
import numpy as np
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.instances import instance_ids
from core.semantic_palette import CARLA_LABELS, UNKNOWN_RGB


def get_label_info(label_id):
    return CARLA_LABELS.get(label_id, {
        'name': f'Unknown_{label_id}', 'color': UNKNOWN_RGB, 'description': 'Unknown semantic tag',
    })


def extract_instances(image, filter_background=True, min_pixels=1):
    """
    Extract all instance information from instance segmentation image

    Args:
        image: Instance segmentation image in BGRA format (H, W, 4)
        filter_background: Whether to filter background objects (roads, sidewalks, etc.)

    Returns:
        instances: List of dictionaries, each containing instance_id, tag_id, mask, bbox information
    """
    if min_pixels < 1:
        raise ValueError('min_pixels must be at least 1')
    codes = instance_ids(image)
    tags = image[:, :, 2]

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
        tag_id, instance_id = divmod(int(key), 65536)
        mask = keys == key

        # Calculate bounding box
        y_indices, x_indices = np.where(mask)
        x_min, x_max = np.min(x_indices), np.max(x_indices)
        y_min, y_max = np.min(y_indices), np.max(y_indices)

        # Calculate center point
        center_x = (x_min + x_max) // 2
        center_y = (y_min + y_max) // 2

        instances.append({
            'instance_id': int(instance_id),
            'tag_id': int(tag_id),
            'tag_info': get_label_info(tag_id),
            'mask': mask,
            'bbox': {
                'x_min': int(x_min),
                'y_min': int(y_min),
                'x_max': int(x_max),
                'y_max': int(y_max),
                'center': (center_x, center_y),
                'width': int(x_max - x_min + 1),
                'height': int(y_max - y_min + 1)
            },
            'pixel_count': int(count)
        })

    return instances

def draw_instance_annotations(image, instances, output_path=None, show_legend=True):
    """
    Draw instance annotations on image

    Args:
        image: Original BGRA image
        instances: List of instance information
        output_path: Output file path (optional)
        show_legend: Whether to show legend

    Returns:
        annotated_image: Annotated image
    """
    # Convert to RGB format for display
    rgb_image = cv.cvtColor(image, cv.COLOR_BGRA2RGB)

    # Create image copy for drawing
    annotated_image = rgb_image.copy()

    # Set font
    font = cv.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    font_thickness = 1

    # Group statistics by semantic tag
    tag_stats = {}
    for instance in instances:
        tag_id = instance['tag_id']
        if tag_id not in tag_stats:
            tag_stats[tag_id] = 0
        tag_stats[tag_id] += 1

    filter_mode = "background filtered" if len(instances) > 0 else "no foreground objects detected"
    print(f"\nFound {len(instances)} foreground instances, {len(tag_stats)} semantic tag types ({filter_mode}):")
    print("=" * 80)

    for i, instance in enumerate(instances):
        bbox = instance['bbox']
        tag_info = instance['tag_info']

        # Use standard color for the tag
        color_rgb = tag_info['color']

        # Draw bounding box
        cv.rectangle(annotated_image,
                    (bbox['x_min'], bbox['y_min']),
                    (bbox['x_max'], bbox['y_max']),
                    color_rgb, 2)

        # Prepare annotation text
        text_lines = [
            f"ID:{instance['instance_id']}",
            f"{tag_info['name']}({instance['tag_id']})"
            # f"{bbox['width']}x{bbox['height']}"
        ]

        # Draw background box and text
        text_y = bbox['y_min'] - 10
        for j, text in enumerate(text_lines):
            # Calculate text size
            (text_width, text_height), _ = cv.getTextSize(text, font, font_scale, font_thickness)

            # Ensure text box is within image bounds
            text_y = max(text_y, text_height + 5)
            text_x = max(bbox['x_min'], 5)
            text_x = min(text_x, annotated_image.shape[1] - text_width - 10)

            # Draw background
            cv.rectangle(annotated_image,
                        (text_x, text_y - text_height - 3),
                        (text_x + text_width + 6, text_y + 3),
                        (0, 0, 0), -1)  # Black background

            # Draw text
            cv.putText(annotated_image, text,
                      (text_x + 3, text_y),
                      font, font_scale, (255, 255, 255), font_thickness)

            text_y -= (text_height + 8)

        # Print instance information (show details for every 5th instance)
        if i % 5 == 0 or i == len(instances) - 1:
            print(f"Instance {i+1}:")
            print(f"  Instance ID: {instance['instance_id']}")
            print(f"  Semantic tag: {tag_info['name']} (ID: {instance['tag_id']}) - {tag_info['description']}")
            print(f"  Bounding box: ({bbox['x_min']}, {bbox['y_min']}) -> ({bbox['x_max']}, {bbox['y_max']})")
            print(f"  Size: {bbox['width']} x {bbox['height']} pixels")
            print(f"  Center: {bbox['center']}")
            print(f"  Pixel count: {instance['pixel_count']}")
            print("-" * 40)

    # Print tag statistics
    print("\nForeground semantic tag statistics:")
    print("-" * 40)
    for tag_id, count in tag_stats.items():
        tag_info = get_label_info(tag_id)
        print(f"{tag_info['name']} (ID:{tag_id}): {count} instances")

    print("\nFilter description:")
    print("Default filtered background objects include:")
    print("- Roads, sidewalks, buildings, sky, vegetation and other static backgrounds")
    print("- Kept: Vehicles, pedestrians, traffic lights, traffic signs and other dynamic or interactive objects")

    # Save results
    if output_path:
        if not cv.imwrite(output_path, cv.cvtColor(annotated_image, cv.COLOR_RGB2BGR)):
            raise OSError(f"Could not write {output_path}")
        print(f"\nAnnotated image saved to: {output_path}")

    return annotated_image

def analyze_instance_image(image_path, output_dir=None, show_plot=True, filter_background=True, min_pixels=1):
    """
    Analyze a single instance segmentation image

    Args:
        image_path: Input image path
        output_dir: Output directory (optional)
        show_plot: Whether to show matplotlib plot
        filter_background: Whether to filter background objects (roads, sidewalks, etc.)
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file does not exist: {image_path}")

    print(f"Analyzing image: {image_path}")

    # Read image (BGRA format)
    image = cv.imread(image_path, cv.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Unable to read image file: {image_path}")

    if image.ndim != 3 or image.shape[2] != 4 or image.dtype != np.uint8:
        raise ValueError(f"Expected BGRA8 instance mask: {image_path}")

    height, width = image.shape[:2]
    print(f"Image size: {width}x{height}")

    if filter_background:
        print("Background filtering enabled - ignoring roads, buildings, sky and other background objects")

    # Extract instance information
    instances = extract_instances(image, filter_background, min_pixels)

    if not instances:
        print("No instances detected")

    # Generate output file paths
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        image_name = Path(image_path).stem
        output_path = os.path.join(output_dir, f"{image_name}_annotated.png")

        # Create instance statistics report
        report_path = os.path.join(output_dir, f"{image_name}_report.txt")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(f"CARLA Instance Segmentation Analysis Report\n")
            f.write(f"{'='*60}\n")
            f.write(f"Image file: {image_path}\n")
            f.write(f"Image size: {width}x{height}\n")
            f.write(f"Number of instances detected: {len(instances)}\n\n")

            # Group by tag
            tag_stats = {}
            for instance in instances:
                tag_id = instance['tag_id']
                if tag_id not in tag_stats:
                    tag_stats[tag_id] = []
                tag_stats[tag_id].append(instance)

            f.write("Instances grouped by semantic tag:\n")
            f.write("-" * 40 + "\n")
            for tag_id, tag_instances in tag_stats.items():
                tag_info = get_label_info(tag_id)
                f.write(f"{tag_info['name']} (ID: {tag_id}): {len(tag_instances)}  instances\n")
                for instance in tag_instances:
                    bbox = instance['bbox']
                    f.write(f"  Instance ID: {instance['instance_id']}, ")
                    f.write(f"Position:({bbox['x_min']},{bbox['y_min']})-({bbox['x_max']},{bbox['y_max']}), ")
                    f.write(f"Size: {bbox['width']}x{bbox['height']}\n")
                f.write("\n")

        print(f"Analysis report saved to: {report_path}")
    else:
        output_path = None

    # Draw annotations
    annotated_image = draw_instance_annotations(image, instances, output_path)

    # Display results (if supportedmatplotlib)
    if show_plot:
        try:
            import matplotlib.pyplot as plt
            plt.figure(figsize=(16, 8))
            plt.subplot(1, 2, 1)
            plt.title('Raw Instance Segmentation Image (Raw Encoding)', fontsize=12)
            plt.imshow(cv.cvtColor(image, cv.COLOR_BGRA2RGB))
            plt.axis('off')

            plt.subplot(1, 2, 2)
            plt.title('Annotated Instance Segmentation Image', fontsize=12)
            plt.imshow(annotated_image)
            plt.axis('off')

            plt.tight_layout()
            plt.show()
        except ImportError as exc:
            raise ValueError("Plotting requires matplotlib. Use --no-plot for file output.") from exc

def main():
    parser = argparse.ArgumentParser(description='CARLA Instance Segmentation Image Analysis Tool')
    parser.add_argument('input', help='Input instance segmentation image path')
    parser.add_argument('-o', '--output', help='Output directory path')
    parser.add_argument('--no-plot', action='store_true', help='Disable the interactive Matplotlib window')
    parser.add_argument('--include-background', action='store_true', help='include background objects (roads, buildings, etc.), filter background by default')
    parser.add_argument('-v', '--verbose', action='store_true', help='verbose output')

    parser.add_argument('--min-pixels', type=int, default=1, help='Minimum pixels to display per instance')
    args = parser.parse_args()
    if args.min_pixels < 1:
        parser.error('--min-pixels must be at least 1')

    print("CARLA Instance Segmentation Image Analysis Tool")
    print("Reads raw CARLA 1.0 instance segmentation PNGs")
    print("=" * 60)
    print(f"Input file: {args.input}")
    if args.output:
        print(f"Output directory: {args.output}")
    print(f"Background filtering: {'disabled' if args.include_background else 'enabled (default)'}")
    print()

    filter_background = not args.include_background
    try:
        analyze_instance_image(args.input, args.output, not args.no_plot, filter_background, args.min_pixels)
    except (OSError, ValueError, cv.error) as exc:
        parser.error(str(exc))

if __name__ == '__main__':
    main()
