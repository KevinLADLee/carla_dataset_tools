#!/usr/bin/env python3
"""Preview NPY files of DVS events in CARLA structured or four-column arrays."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class DVSVisualizer:
    def __init__(self, data_source: str, display_size: tuple = (1920, 1080)):
        self.data_source, self.display_size = Path(data_source), display_size
        self.positive_color, self.negative_color = [0, 0, 255], [255, 0, 0]
        self.metadata = self._load_metadata()

    def _load_metadata(self):
        path = self.data_source
        folder = path.parent if path.is_file() else path
        metadata_file = folder / "sensor_metadata.json"
        if metadata_file.exists():
            try:
                metadata = json.loads(metadata_file.read_text())
                logger.info(
                    f"Loaded metadata: image_size={metadata.get('image_size', 'unknown')}"
                )
                return metadata
            except Exception as e:
                logger.warning(f"Failed to load metadata: {e}")
        return {}

    def get_image_size(self):
        if not self.metadata or "image_size" not in self.metadata:
            return self.display_size[::-1]
        width, height = self.metadata["image_size"]
        return height, width

    @staticmethod
    def _polarity(events):
        return events["pol"] if events.dtype.fields else events[:, 3]

    def load_npy_file(self, npy_path: Path) -> np.ndarray:
        events = np.load(npy_path, allow_pickle=False)
        if events.dtype.fields:
            keys = {"x", "y", "t", "pol"}
            if events.ndim != 1 or not keys.issubset(events.dtype.fields):
                raise ValueError(f"Invalid DVS event fields in {npy_path}")
        elif events.ndim != 2 or events.shape[1] != 4:
            raise ValueError(f"Expected DVS events with four columns in {npy_path}")
        polarity = self._polarity(events)
        if np.any((polarity != 0) & (polarity != 1)):
            raise ValueError(f"Invalid DVS polarity in {npy_path}")
        logger.debug(f"Loaded {len(events)} events from {npy_path.name}")
        return events

    def render_events(self, events: np.ndarray, image_size: tuple = None) -> np.ndarray:
        """Show each pixel's last event in blue (positive) or red (negative)."""
        height, width = self.get_image_size() if image_size is None else image_size
        image = np.zeros((height, width, 3), dtype=np.uint8)
        if not len(events):
            return image
        try:
            if events.dtype.fields:
                x, y = events["x"], events["y"]
            else:
                x, y = events[:, 0], events[:, 1]
            valid = (x < width) & (y < height)
            polarity = self._polarity(events)
            for col, row, positive in zip(x[valid], y[valid], polarity[valid]):
                color = self.positive_color if positive else self.negative_color
                image[int(row), int(col)] = color
        except (IndexError, KeyError) as e:
            logger.error(f"Failed to render events: {e}")
        return image

    @staticmethod
    def _counts(events):
        polarity = DVSVisualizer._polarity(events)
        return np.count_nonzero(polarity == 1), np.count_nonzero(polarity == 0)

    def _files(self):
        files = sorted(self.data_source.glob("*.npy"))
        if not files:
            raise ValueError(f"No NPY files found in {self.data_source}")
        return files

    def visualize_single_file(self, npy_path: Path):
        import matplotlib.pyplot as plt

        logger.info(f"Visualizing single file: {npy_path}")
        events, counts = self._frame(npy_path)
        image_size = self.get_image_size()
        plt.figure(figsize=(12, 8))
        plt.imshow(self.render_events(events, image_size))
        plt.title(f"DVS Events - {npy_path.name}\\n{counts}, Total: {len(events)}")
        plt.axis("off")
        info_text = f"Image Size: {image_size[1]}x{image_size[0]}\\n"
        if self.metadata:
            info_text += f"Sensor: {self.metadata.get('sensor_type', 'unknown')}\\n"
            info_text += f"Data Format: {self.metadata.get('data_format', 'unknown')}"
        plt.figtext(
            0.02,
            0.02,
            info_text,
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.3),
        )
        plt.tight_layout()
        plt.show()

    def _frame(self, path):
        events = self.load_npy_file(path)
        return events, "Positive: {}, Negative: {}".format(*self._counts(events))

    def visualize_directory(self, fps: int = 30):
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation

        files = self._files()
        logger.info(f"Found {len(files)} NPY files for animation")
        size = self.get_image_size()
        first = self.render_events(self.load_npy_file(files[0]), size)
        fig, ax = plt.subplots(figsize=(12, 8))
        image = ax.imshow(first)
        ax.axis("off")

        def update_frame(i):
            if i < len(files):
                events, counts = self._frame(files[i])
                image.set_array(self.render_events(events, size))
                ax.set_title(
                    f"DVS Events - Frame {i + 1}/{len(files)} - {files[i].name}\\n{counts}"
                )
            return [image]

        ani = FuncAnimation(
            fig,
            update_frame,
            frames=len(files),
            interval=1000 // fps,
            blit=True,
            repeat=True,
        )
        plt.tight_layout()
        plt.show()
        return ani

    def print_statistics(self):
        files = [self.data_source] if self.data_source.is_file() else self._files()
        total = positive = negative = 0
        print(f"Analyzing {len(files)} NPY files...")
        for path in files:
            try:
                events = self.load_npy_file(path)
                p, n = self._counts(events)
                total += len(events)
                positive += p
                negative += n
            except (OSError, EOFError, ValueError, TypeError, IndexError) as e:
                raise ValueError(f"Failed to analyze {path}: {e}") from e
        print(
            f"\\n=== DVS Data Statistics ===\nTotal files: {len(files)}\nTotal events: {total:,}"
        )
        print(f"Positive events: {positive:,}\nNegative events: {negative:,}")
        print(f"Average events per frame: {total / len(files):.1f}")
        if self.metadata:
            print("\\n=== Sensor Info ===")
            for name in ("Sensor type", "Image size", "Data format"):
                key = name.lower().replace(" ", "_")
                print(f"{name}: {self.metadata.get(key, 'unknown')}")


def main():
    parser = argparse.ArgumentParser(description="Visualize DVS camera events.")
    arg = parser.add_argument
    arg("source", help="NPY file or directory containing NPY files")
    arg("--fps", type=int, default=30, help="Playback FPS (default: %(default)s)")
    arg(
        "--size",
        nargs=2,
        type=int,
        default=[1920, 1080],
        metavar=("WIDTH", "HEIGHT"),
        help="Image width and height in pixels (default: 1920 1080)",
    )
    arg("--stats", action="store_true", help="Print event statistics without plotting")
    arg(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Log level (default: %(default)s)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level))
    visualizer = DVSVisualizer(args.source, tuple(args.size))
    source_path = visualizer.data_source
    if not (
        source_path.is_dir() or (source_path.is_file() and source_path.suffix == ".npy")
    ):
        parser.error(f"Expected an existing NPY file or directory: {args.source}")
    try:
        if args.stats:
            visualizer.print_statistics()
        elif source_path.is_file():
            visualizer.visualize_single_file(source_path)
        elif args.fps > 0:
            visualizer.visualize_directory(args.fps)
        else:
            parser.error("--fps must be greater than zero")
    except ImportError:
        parser.error(
            "Plotting requires Matplotlib. Run 'pip install matplotlib' or use --stats."
        )
    except (OSError, EOFError, ValueError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
