#!/usr/bin/env python3
"""Capture a tiled overhead map. Lower FOV reduces perspective distortion but needs more tiles."""

import gc
import json
import logging
import math
import os
import queue
import shutil
import sys
import tempfile
import time
from contextlib import suppress
from itertools import count, product, takewhile
from pathlib import Path

import carla
import cv2 as cv
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from param import FRAME_TIMEOUT_SECONDS
from tools._view_cli import example_parser, number

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)
CARLA_IMAGE_CHANNELS = 4  # BGRA
STREAMS = {"rgb": "RGB", "depth": "Depth", "semantic": "Semantic"}
Bounds = tuple[float, float, float, float]
Grid = list[tuple[float, float]]


def _banner(*messages):
    rule = "=" * 70
    for line in (rule, *messages, rule):
        logger.info(line)


def write_png(path, image):
    if not cv.imwrite(str(path), image):
        raise OSError(f"Failed to write image: {path}")


class _DepthDecoder:
    def _decode_depth_from_bgra(self, depth_bgra: np.ndarray) -> np.ndarray:
        """Decode the 24-bit CARLA Raw RGB value in meters."""
        b, g, r = (depth_bgra[:, :, i].astype(np.uint32) for i in range(3))
        return (r + g * 256 + b * 65536).astype(np.float32) / (256**3 - 1) * 1000.0


def _grayscale(depth_meters, *, report=False):
    valid = depth_meters[depth_meters > 0]
    if not len(valid):
        if report:
            logger.warning("No valid depth values found in stitched image")
        return np.zeros(depth_meters.shape, dtype=np.uint8)
    low, high = np.percentile(valid, [1, 99])
    if high <= low:
        high = low + 1.0
        if report:
            logger.warning(f"Narrow depth range: [{low:.2f}, {high:.2f}] meters")
    gray = (np.clip((depth_meters - low) / (high - low), 0, 1) * 255).astype(np.uint8)
    gray[depth_meters <= 0] = 0
    if report:
        logger.info(
            f"Global depth normalization complete: range [{low:.2f}, {high:.2f}] meters"
        )
    return gray


class SynchronizedCameraGroup(_DepthDecoder):
    """Move a single RGB, depth and semantic camera rig between grid positions."""

    def __init__(
        self,
        world: carla.World,
        position: carla.Location,
        rotation: carla.Rotation,
        resolution: int,
        fov: float,
    ):
        self.world, self.position, self.rotation = world, position, rotation
        self.resolution, self.fov = resolution, fov
        self.last_tile = None
        for key in STREAMS:
            setattr(self, f"{key}_camera", None)
            setattr(self, f"{key}_queue", queue.Queue())
        logger.debug(
            f"SynchronizedCameraGroup initialized at ({position.x:.1f}, {position.y:.1f}, {position.z:.1f})"
        )

    def set_transform(self, position: carla.Location):
        self.position = position
        transform = carla.Transform(position, self.rotation)
        for key in STREAMS:
            if camera := getattr(self, f"{key}_camera"):
                camera.set_transform(transform)
        logger.debug(
            f"Cameras moved to ({position.x:.1f}, {position.y:.1f}, {position.z:.1f})"
        )

    def clear_queues(self):
        total_cleared = 0
        for key, queue_name in STREAMS.items():
            q = getattr(self, f"{key}_queue")
            cleared = 0
            with suppress(queue.Empty):
                while True:
                    q.get_nowait()
                    cleared += 1
            total_cleared += cleared
            if cleared > 0:
                logger.debug(f"Cleared {cleared} items from {queue_name} queue")
        return total_cleared

    def spawn_cameras(self):
        library = self.world.get_blueprint_library()
        transform = carla.Transform(self.position, self.rotation)
        for key in STREAMS:
            sensor = "semantic_segmentation" if key == "semantic" else key
            blueprint = library.find(f"sensor.camera.{sensor}")
            for attr in ("image_size_x", "image_size_y"):
                blueprint.set_attribute(attr, str(self.resolution))
            blueprint.set_attribute("fov", str(self.fov))
            camera = self.world.spawn_actor(blueprint, transform)
            # Register each actor immediately so a partial spawn can be cleaned up.
            setattr(self, f"{key}_camera", camera)
            camera.listen(getattr(self, f"{key}_queue").put)
        logger.debug("All cameras spawned successfully")

    def _read_image(self, name, stream, snapshot, deadline):
        frame = snapshot.frame
        while True:
            try:
                image = stream.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty as exc:
                raise TimeoutError(
                    f"{name}: timed out waiting for frame {frame}"
                ) from exc
            if image.frame < frame:
                continue
            if image.frame != frame:
                raise RuntimeError(
                    f"{name}: expected frame {frame}, received {image.frame}"
                )
            timestamp = snapshot.timestamp.elapsed_seconds
            if not math.isclose(image.timestamp, timestamp, abs_tol=1e-6, rel_tol=0):
                raise RuntimeError(f"{name}: timestamp mismatch at frame {frame}")
            if image.transform.location.distance(self.position) > 0.01:
                raise RuntimeError(f"{name}: camera position mismatch at frame {frame}")
            if (image.width, image.height) != (self.resolution, self.resolution):
                raise RuntimeError(
                    f"{name}: unexpected image dimensions at frame {frame}"
                )
            return image

    def capture_images(self, temp_dir: str) -> tuple[str, str, str]:
        """Read all three images from the exact world tick at the requested grid position."""
        frame = self.world.tick(FRAME_TIMEOUT_SECONDS)
        snapshot = self.world.get_snapshot()
        if snapshot.frame != frame:
            raise RuntimeError(
                f"World advanced during capture: expected {frame}, got {snapshot.frame}"
            )
        deadline = time.monotonic() + FRAME_TIMEOUT_SECONDS
        # Use one deadline for the whole rig. Write nothing until all streams match.
        images = {}
        for key, name in STREAMS.items():
            stream = getattr(self, f"{key}_queue")
            images[key] = self._read_image(name, stream, snapshot, deadline)
        images["depth"].convert(carla.ColorConverter.Raw)
        images["semantic"].convert(carla.ColorConverter.CityScapesPalette)
        paths = []
        for name, image in images.items():
            path = os.path.join(temp_dir, f"{name}_{frame}.png")
            pixels = np.frombuffer(image.raw_data, dtype=np.uint8)
            write_png(
                path, pixels.reshape(image.height, image.width, CARLA_IMAGE_CHANNELS)
            )
            paths.append(path)
        self.last_tile = dict(
            frame=frame,
            timestamp=snapshot.timestamp.elapsed_seconds,
            x=self.position.x,
            y=self.position.y,
            z=self.position.z,
        )
        return tuple(paths)

    def _normalize_depth_to_grayscale(self, depth_meters: np.ndarray) -> np.ndarray:
        return _grayscale(depth_meters)

    def destroy(self):
        for key, name in STREAMS.items():
            if (camera := getattr(self, f"{key}_camera")) is None:
                continue
            for action in ("stop", "destroy"):
                try:
                    getattr(camera, action)()
                    if action == "destroy":
                        logger.debug(f"{name} camera destroyed")
                except Exception as e:
                    logger.warning(f"Failed to {action} {name} camera: {e}")
        self.clear_queues()


class MapBEVCapture(_DepthDecoder):
    """Capture a grid in synchronous mode and stitch the overlapping tiles."""

    def __init__(self, host: str, port: int, map_name: str | None = None):
        self.host, self.port = host, port
        logger.info(f"Connecting to CARLA server at {host}:{port}")
        self.client = carla.Client(host, port)
        self.client.set_timeout(FRAME_TIMEOUT_SECONDS)
        self.world = self.client.get_world()
        self.original_settings = self.world.get_settings()
        if map_name:
            logger.info(f"Loading map: {map_name}")
            self.world = self.client.load_world(map_name)
        self.carla_map = self.world.get_map()
        self.map_name = self.carla_map.name.split("/")[-1]
        logger.info(f"Using map: {self.map_name}")
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.no_rendering_mode = False
        settings.fixed_delta_seconds = 0.05
        try:
            self.world.apply_settings(settings)
        except BaseException:
            self.cleanup()
            raise
        logger.info("Synchronous mode enabled")

    def calculate_map_bounds(self, margin: float = 50.0) -> Bounds:
        """Return (min_x, max_x, min_y, max_y) including the given margin in meters."""
        logger.info("Calculating map boundaries...")
        if topology := self.carla_map.get_topology():
            positions = [
                p.transform.location
                for a, b in topology
                for p in ((a, b) if b else (a,))
            ]
        else:
            logger.warning("No topology found, using spawn points for bounds")
            positions = [p.location for p in self.carla_map.get_spawn_points()]
            if not positions:
                raise ValueError("Map has no topology or spawn points")
        xs, ys = zip(*((p.x, p.y) for p in positions))
        min_x, max_x = min(xs) - margin, max(xs) + margin
        min_y, max_y = min(ys) - margin, max(ys) + margin
        logger.info(
            f"Map bounds: X[{min_x:.1f}, {max_x:.1f}], Y[{min_y:.1f}, {max_y:.1f}]"
        )
        logger.info(f"Map size: {max_x - min_x:.1f}m x {max_y - min_y:.1f}m")
        return min_x, max_x, min_y, max_y

    def normalize_depth(self, depth_stitched: np.ndarray) -> np.ndarray:
        logger.info("Applying global depth normalization to stitched image...")
        return _grayscale(self._decode_depth_from_bgra(depth_stitched), report=True)

    def generate_camera_grid(
        self,
        bounds: Bounds,
        height: float,
        fov: float,
        resolution: int,
        overlap: float = 0.15,
    ) -> tuple[Grid, float, float]:
        """Return camera centers in grid order, tile width and spacing in meters."""
        min_x, max_x, min_y, max_y = bounds
        coverage_width = 2.0 * height * math.tan(math.radians(fov) / 2.0)
        step, half = coverage_width * (1.0 - overlap), coverage_width / 2
        logger.info(
            f"Camera coverage: {coverage_width:.1f}m x {coverage_width:.1f}m per camera"
        )
        logger.info(f"Grid step size: {step:.1f}m (overlap: {overlap * 100:.0f}%)")

        def centers(low, high):
            return takewhile(lambda z: z <= high + half, count(low + half, step))

        grid_positions = list(product(centers(min_x, max_x), centers(min_y, max_y)))
        logger.info(f"Generated grid with {len(grid_positions)} camera positions")
        logger.info(
            f"Grid layout: {int((max_x - min_x) / step) + 1} x {int((max_y - min_y) / step) + 1}"
        )
        return grid_positions, coverage_width, step

    def capture_at_grid_positions(
        self,
        grid_positions: Grid,
        height: float,
        fov: float,
        resolution: int,
    ) -> dict:
        logger.info(f"Starting capture of {len(grid_positions)} positions...")
        if not grid_positions:
            raise ValueError("Camera grid is empty")
        temp_dir = tempfile.mkdtemp(prefix="carla_overhead_")
        logger.info(f"Temporary directory created: {temp_dir}")
        data = {f"{key}_paths": [] for key in STREAMS}
        data.update(positions=[], tiles=[], temp_dir=temp_dir)
        rotation = carla.Rotation(pitch=-90.0)
        first = carla.Location(*grid_positions[0], height)
        camera_group = SynchronizedCameraGroup(
            self.world, first, rotation, resolution, fov
        )
        try:
            camera_group.spawn_cameras()
            logger.info("Cameras spawned once for all positions")
            for idx, (x, y) in enumerate(grid_positions, 1):
                logger.info(
                    f"Capturing position {idx}/{len(grid_positions)}: ({x:.1f}, {y:.1f})"
                )
                camera_group.set_transform(carla.Location(x=x, y=y, z=height))
                # Skip the move tick, which can still contain one camera’s previous pose.
                self.world.tick(FRAME_TIMEOUT_SECONDS)
                paths = camera_group.capture_images(temp_dir)
                for key, path in zip(STREAMS, paths, strict=True):
                    data[f"{key}_paths"].append(path)
                data["positions"].append((x, y))
                data["tiles"].append(camera_group.last_tile)
        except BaseException:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise
        finally:
            camera_group.destroy()
            logger.info("Cameras destroyed after all captures")
        logger.info("Grid capture completed")
        return data

    def create_blend_mask(
        self, img_shape: tuple[int, int], overlap_pixels: int, sharpness: float = 0.02
    ) -> np.ndarray:
        """Compute one feather weight per pixel from distance to the nearest border."""
        height, width = img_shape
        if overlap_pixels <= 0:
            return np.ones(img_shape, dtype=np.float32)
        y, x = np.ogrid[:height, :width]
        edges = np.minimum(np.minimum(y, height - 1 - y), np.minimum(x, width - 1 - x))
        distances = np.arange(overlap_pixels + 1) / overlap_pixels
        weights = (np.tanh((distances - 0.5) / sharpness) + 1) / 2
        weights[-1] = 1.0
        return weights.astype(np.float32)[np.minimum(edges, overlap_pixels)]

    def stitch_images(
        self,
        image_paths: list[str],
        grid_positions: Grid,
        bounds: Bounds,
        coverage_width: float,
        step: float,
        resolution: int,
        overlap: float = 0.15,
        *,
        categorical: bool = False,
    ) -> np.ndarray:
        """Blend RGB tiles. For categorical pixels, keep the highest weight (first wins ties)."""
        min_x, max_x, min_y, max_y = bounds
        pixels_per_meter = resolution / coverage_width
        # Overhead pitch -90° maps increasing Y to the right and increasing X upward.
        width = int((max_y - min_y) * pixels_per_meter)
        height = int((max_x - min_x) * pixels_per_meter)
        logger.info(f"Creating stitched image: {width} x {height} pixels")
        # Allocate the canvas on the first readable tile to avoid a second full image decode.
        canvas = tile_weight = None
        overlap_pixels = int(coverage_width * overlap * pixels_per_meter)
        method = "source pixel selection" if categorical else "feather blending"
        logger.info("Using %s with %d pixel overlap", method, overlap_pixels)
        # A tile border can have zero weight and still contain a valid class.
        weight_map = np.full(
            (height, width), -1.0 if categorical else 0.0, dtype=np.float32
        )
        for img_path, (cam_x, cam_y) in zip(image_paths, grid_positions, strict=True):
            if img_path is None:
                logger.warning(f"Skipping None image at ({cam_x:.1f}, {cam_y:.1f})")
                continue
            img = cv.imread(img_path, cv.IMREAD_UNCHANGED)
            if img is None:
                raise OSError(f"Failed to load image from {img_path}")
            if canvas is None:
                canvas = np.zeros(
                    (height, width, *img.shape[2:]),
                    np.uint8 if categorical else np.float32,
                )
            x = int((cam_y - coverage_width / 2 - min_y) * pixels_per_meter)
            y = int((max_x - (cam_x + coverage_width / 2)) * pixels_per_meter)
            # Intersect in canvas coordinates, then translate the same rectangle to tile coordinates.
            x1, x2 = max(0, x), min(width, x + img.shape[1])
            y1, y2 = max(0, y), min(height, y + img.shape[0])
            if x1 >= x2 or y1 >= y2:
                logger.debug(f"Skipping invalid region at ({cam_x:.1f}, {cam_y:.1f})")
                continue
            # All tiles from the same rig share a single feather mask.
            if tile_weight is None or tile_weight.shape != img.shape[:2]:
                tile_weight = self.create_blend_mask(img.shape[:2], overlap_pixels)
                if not categorical:
                    # Keep RGB borders visible even when tanh rounds their weights to zero.
                    np.maximum(tile_weight, 1e-6, out=tile_weight)
            try:
                source = np.s_[y1 - y : y2 - y, x1 - x : x2 - x]
                region = np.s_[y1:y2, x1:x2]
                pixels, alpha = img[source], tile_weight[source]
                target, weights = canvas[region], weight_map[region]
                if categorical:
                    take = alpha > weights
                    target[take] = pixels[take]
                    weights[take] = alpha[take]
                else:
                    weights += alpha
                    if canvas.ndim > 2:
                        alpha = alpha[..., None]
                    target += np.multiply(pixels, alpha, dtype=np.float32)
                logger.debug(
                    f"Blended image at ({cam_x:.1f}, {cam_y:.1f}): dst[{y1}:{y2}, {x1}:{x2}]"
                )
            except Exception as e:
                raise RuntimeError(
                    f"Failed to blend image at ({cam_x:.1f}, {cam_y:.1f})"
                ) from e
            del pixels, img, alpha
        if canvas is None:
            return np.zeros((height, width, CARLA_IMAGE_CHANNELS), np.uint8)
        if categorical:
            return canvas
        logger.info("Normalizing weighted accumulation...")
        weight_map[weight_map == 0] = 1  # Avoid division by zero
        canvas /= weight_map[..., np.newaxis] if canvas.ndim > 2 else weight_map
        stitched = np.rint(canvas, out=canvas).astype(np.uint8)
        logger.info("Image stitching with feather blending completed")
        return stitched

    def save_outputs(
        self,
        rgb_stitched: np.ndarray,
        depth_stitched: np.ndarray,
        depth_normalized_stitched: np.ndarray,
        semantic_stitched: np.ndarray,
        output_path: str,
        metadata: dict,
    ):
        os.makedirs(output_path, exist_ok=True)
        for name, title, image in (
            ("rgb", "RGB", rgb_stitched),
            ("depth", "Depth", depth_stitched),
            ("depth_normalized", "Normalized Depth", depth_normalized_stitched),
            ("semantic", "Semantic", semantic_stitched),
        ):
            path = os.path.join(output_path, f"{self.map_name}_{name}.png")
            logger.info(f"Saving {title} image to {path}")
            write_png(path, image)
        metadata_path = Path(output_path) / "metadata.json"
        logger.info(f"Saving metadata to {metadata_path}")
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        logger.info("All outputs saved successfully")

    def cleanup(self):
        logger.info("Restoring CARLA settings...")
        try:
            self.world.apply_settings(self.original_settings)
            logger.info("Original world settings restored")
        except Exception as e:
            logger.warning(f"Failed to restore settings: {e}")


def main():
    parser = example_parser(
        "Capture bird's eye view (BEV) of CARLA maps with RGB, Depth, and Semantic images",
        "python tools/capture_map_bev.py",
        (
            "Capture Town02_Opt map with default settings (FOV 60°)",
            "--map Town02_Opt --output ./output",
        ),
        (
            "Test different FOV values to control distortion",
            "--map Town01_Opt --fov 50 --output ./test_fov50  # Less distortion, more tiles",
            "--map Town01_Opt --fov 70 --output ./test_fov70  # More distortion, fewer tiles",
        ),
        (
            "High resolution capture with custom parameters",
            "--map Town01_Opt --output ./output --height 200 --resolution 4000 --overlap 0.2",
        ),
    )
    arg = parser.add_argument
    arg(
        "--host",
        default="localhost",
        help="CARLA server IP address (default: localhost)",
    )
    number(parser, "--port", 2000, "CARLA server port")
    arg(
        "--map",
        dest="map_name",
        help="Map name to load (default: use current map)",
    )
    arg("--output", required=True, help="Output directory path (required)")
    number(parser, "--height", 120.0, "Camera height in meters")
    number(
        parser,
        "--fov",
        60.0,
        "Camera field of view in degrees",
        note=", lower FOV reduces distortion",
    )
    number(parser, "--overlap", 0.15, "Overlap ratio between cameras 0.0-1.0")
    number(parser, "--resolution", 2000, "Camera resolution in pixels")
    number(parser, "--margin", 50.0, "Margin around map bounds in meters")
    arg("--verbose", action="store_true", help="Enable verbose debug logging")
    args = parser.parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    if args.height <= 0:
        parser.error("Height must be positive")
    if not (0.0 <= args.overlap < 1.0):
        parser.error("Overlap must be between 0.0 and 1.0")
    if args.resolution < 100:
        parser.error("Resolution must be at least 100 pixels")
    if not (10.0 <= args.fov <= 120.0):
        parser.error("FOV must be between 10 and 120 degrees")
    capture = temp_dir = None
    try:
        _banner("CARLA Map Bird's Eye View (BEV) Capture Tool")
        capture = MapBEVCapture(args.host, args.port, args.map_name)
        bounds = capture.calculate_map_bounds(margin=args.margin)
        settings = dict(height=args.height, fov=args.fov, resolution=args.resolution)
        grid, coverage, step = capture.generate_camera_grid(
            bounds, **settings, overlap=args.overlap
        )
        data = capture.capture_at_grid_positions(grid, **settings)
        temp_dir = data.get("temp_dir")
        gc.collect()
        logger.info("Garbage collection completed")
        logger.info("Saving individual camera images for verification...")
        os.makedirs(args.output, exist_ok=True)
        paths = {key: data[f"{key}_paths"] for key in STREAMS}
        for idx, ((x, y), *sources) in enumerate(zip(grid, *paths.values())):
            prefix = f"{args.output}/tile_{idx}_x{int(x)}_y{int(y)}"
            for key, source in zip(STREAMS, sources):
                if source:
                    shutil.copy(source, f"{prefix}_{key}.png")
            logger.info(f"Saved tile {idx}: position ({x:.1f}, {y:.1f})")
        logger.info(f"Individual tiles saved to {args.output}")

        def stitch(key):
            logger.info(f"Stitching {STREAMS[key]} images...")
            # Depth packs a 24-bit value. Select the same source tile as semantic pixels.
            return capture.stitch_images(
                paths[key],
                grid,
                bounds,
                coverage,
                step,
                args.resolution,
                args.overlap,
                categorical=key != "rgb",
            )

        rgb, depth, semantic = stitch("rgb"), stitch("depth"), stitch("semantic")
        logger.info("Applying global depth normalization...")
        normalized = capture.normalize_depth(depth)
        images = dict(
            rgb=rgb, depth=depth, depth_normalized=normalized, semantic=semantic
        )
        normalization = dict(
            enabled=True,
            method="global_adaptive_percentile",
            range="1%-99%",
            strategy="post_stitching",
            description="Global depth normalization applied after stitching "
            "for unified depth representation across entire map",
        )
        metadata = dict(
            map_name=capture.map_name,
            bounds=dict(zip(("min_x", "max_x", "min_y", "max_y"), bounds)),
            camera_settings=dict(settings, overlap=args.overlap),
            grid_info=dict(
                num_positions=len(grid),
                coverage_width=coverage,
                step_size=step,
                tiles=data["tiles"],
            ),
            output_dimensions={
                k: dict(width=v.shape[1], height=v.shape[0]) for k, v in images.items()
            },
            depth_normalization=normalization,
        )
        capture.save_outputs(rgb, depth, normalized, semantic, args.output, metadata)
        _banner("Capture completed successfully!", f"Output saved to: {args.output}")
        return 0
    except KeyboardInterrupt:
        logger.warning("Interrupted by user")
        return 1
    except Exception as e:
        logger.exception(f"Fatal error: {e}")
        return 1
    finally:
        if capture:
            capture.cleanup()
        if temp_dir and os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir)
                logger.info(f"Temporary directory cleaned up: {temp_dir}")
            except Exception as e:
                logger.warning(f"Failed to cleanup temporary directory: {e}")


if __name__ == "__main__":
    sys.exit(main())
