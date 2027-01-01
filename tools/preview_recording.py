"""Render an offline H.264 highlight reel from a CARLA Dataset Tools recording."""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
from bisect import bisect_right
from contextlib import contextmanager, nullcontext
from functools import cached_property, lru_cache
from itertools import pairwise
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))
from config.sensor_catalog import RT_DISTANCE_FORMAT, RT_INSTANCE_FORMAT
from core.instances import instance_ids
from core.recording_index import (
    at_frame,
    committed_limit,
    discover_recordings,
    indexed,
    inside,
    table,
)
from core.rt_distance import read_indexed_distance
from core.verification.cameras import depth_metres, read_instance
from core.verification.checks import check
from tools import _preview_layout as layout
from tools._crossing_preview import CrossingReplay
from tools._occlusion_preview import OcclusionReplay
from tools._surround_ipm import SurroundIPM, fisheyes, preferred_actor
from tools._surround_ipm import optical_pose as optical_pose
from tools.quality.tables import xyz_points

PRIORITY = tuple(layout.NAMES)
SPATIAL = {"hss_lidar", "ray_cast", "ray_cast_semantic", "radar"}


class Stream:
    def __init__(self, rig, name, kind, limit=None):
        self.folder = inside(rig, name)
        self.name, self.kind, self.limit = name, kind, limit

    @classmethod
    def hss(cls, run):
        return cls(run.root / run.actor, "hss_lidar", "hss_lidar")

    @cached_property
    def metadata(self):
        return json.loads((self.folder / "sensor_metadata.json").read_text())

    def read(self, index):
        def observation(field):
            path = inside(self.folder, index[self.name + field])
            if path.stem.isdecimal() and int(path.stem) != int(index["frame"]):
                raise ValueError(f"{path.name} belongs to a different frame")
            return path

        path, kind = observation("_file"), self.kind
        if kind == "radar":
            return np.array(
                [[float(r[k]) for k in "xyz"] for r in table(path)], np.float32
            ).reshape(-1, 3)
        if kind in SPATIAL:
            return xyz_points(path)
        if kind in ("imu", "gnss", "v2x", "v2x_custom"):
            # IMU and GNSS append to a shared table. V2X writes one packet per frame.
            if kind in ("imu", "gnss"):
                if getattr(self, "_table_path", None) != path:
                    self._records = indexed(path, self.limit)
                    self._table_path = path
                rows = self._records
            else:
                packet = json.loads(path.read_text())
                rows = {int(packet["frame"]): packet}
            frame, timestamp = int(index["frame"]), float(index["timestamp"])
            return at_frame(rows, frame, timestamp, self.name)
        if kind == "dvs":
            w, h = self.metadata["image_size"]
            events = np.load(path, allow_pickle=False)
            out = np.zeros((h, w, 3), np.uint8)
            out[events["y"], events["x"]] = np.where(
                events["pol"][:, None], (134, 232, 206), (255, 123, 78)
            )
            return out
        if kind == "optical_flow" and index.get(self.name + "_raw_file"):
            return layout.flow_rgb(
                np.load(observation("_raw_file"), allow_pickle=False)
            )
        if kind in ("rt_lens_distance", "rt_lens_instance"):
            h, w = (self.metadata["camera_info"][k] for k in ("height", "width"))
            if kind == "rt_lens_distance":
                digest = index.get(self.name + "_raw_sha256")
                metres = read_indexed_distance(path, h, w, digest)
                sky = metres == RT_DISTANCE_FORMAT["miss_value"]
                image = layout.distance_rgb(metres)
            else:
                tags, ids = read_instance(path, h, w)
                sky = (tags == RT_INSTANCE_FORMAT["miss_class"]) & (
                    ids == RT_INSTANCE_FORMAT["miss_instance"]
                )
                image = layout.instance_rgb(tags, ids)
            image[sky] = layout.BG
            return image
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Could not decode {path}")
        if kind == "depth":
            return layout.distance_rgb(depth_metres(image))
        if kind == "instance_segmentation":
            return layout.instance_rgb(image[:, :, 2], instance_ids(image))
        if kind == "optical_flow":
            hi = image[:, :, ::2].astype(np.uint16)
            return layout.flow_rgb(
                ((hi << 8) | image[:, :, 1::2]).astype(np.float32) * (4 / 65535) - 2
            )
        code = cv2.COLOR_BGRA2RGB if image.shape[2] == 4 else cv2.COLOR_BGR2RGB
        return cv2.cvtColor(image, code)


class Recording:
    def __init__(self, root, actor=None, primary=None, secondary=None):
        self.root = root.resolve()
        self.meta = json.loads((self.root / "dataset_info.json").read_text())
        status = self.meta.get("status", "complete")
        check(
            status in ("complete", "partial"),
            f"Cannot preview a run with status {status!r}",
        )
        limit = committed_limit(self.root, self.meta)
        self.frames = table(self.root / "master_index.csv", limit)
        check(self.frames, "No committed frames in master_index.csv")
        self.times = [float(row["timestamp"]) for row in self.frames]
        ids = [int(row["frame"]) for row in self.frames]
        check(
            all(map(math.isfinite, self.times))
            and all(a < b for seq in (self.times, ids) for a, b in pairwise(seq)),
            "Master frames and timestamps must increase",
        )
        actors = self.meta["actors"]
        preferred = preferred_actor(self.root, self.meta)
        self.actor = actor or preferred
        check(self.actor in actors, f"Choose an actor from {list(actors)}")
        rig = inside(self.root, self.actor)
        self.streams = self._select_streams(rig, primary, secondary, limit)
        self.ipm = None
        lenses = [Stream(rig, n, "rt_lens") for n in fisheyes(self.meta, self.actor)]
        if not (primary or secondary) and len(lenses) in (4, 6):
            self.ipm = SurroundIPM.detect(rig, lenses)
        if self.ipm:
            self.streams = lenses
            for lens in lenses:
                poses = indexed(lens.folder / "poses.csv", limit)
                for frame, ts in zip(ids, self.times):
                    at_frame(poses, frame, ts, lens.name)
        self.indices = indexed(rig / "sensor_index.csv", limit) if self.streams else {}
        status_path = rig / "vehicle_status.csv"
        self.status = indexed(status_path, limit) if status_path.exists() else {}
        check(
            self.streams or self.status,
            f"No visualizable sensors or vehicle states for {self.actor}",
        )
        # Missing vehicle rows leave gaps in the displayed trace.
        self.track = np.full((len(ids), 2), np.nan)
        self.speeds = np.full(len(ids), np.nan)
        for i, frame in enumerate(ids):
            if row := self.status.get(frame):
                self.track[i] = float(row["x"]), float(row["y"])
                self.speeds[i] = float(row["speed"])
        rate = float(self.meta["frame_rate"])
        check(0 < rate < math.inf, "Invalid simulation frame rate")
        period = self.meta.get("frame_step", 1) / rate
        self.duration = self.times[-1] - self.times[0] + period
        check(math.isfinite(self.duration) and period > 0, "Invalid recording cadence")

    def _select_streams(self, rig, primary, secondary, limit):
        """Respect explicit selections before filling unassigned panels by priority."""
        sensors = {
            key.rsplit("/", 1)[-1]: spec["type"].rsplit(".", 1)[-1]
            for key, spec in self.meta["sensors"].items()
            if spec["parent"] == self.actor
        }
        names = [k for k, kind in sensors.items() if kind in PRIORITY]
        names.sort(key=lambda k: PRIORITY.index(sensors[k]))
        for name in (primary, secondary):
            if name is not None and name not in names:
                raise ValueError(
                    f"Unknown sensor {name!r} on {self.actor}. Available: {names}"
                )
        first = primary or next((n for n in names if n != secondary), None)
        if first and first == secondary:
            raise ValueError("Choose distinct primary and secondary sensors")
        rest = [n for n in names if n != first]
        # Prefer a complementary point cloud beside the primary camera.
        if first and not secondary and sensors[first] not in SPATIAL:
            rest.sort(key=lambda n: sensors[n] not in SPATIAL)
        second = secondary or next(iter(rest), None)
        pair = (first, second)
        return [Stream(rig, n, sensors[n], limit) for n in pair if n]

    @cached_property
    def speed_scale(self):
        return float(np.max(self.speeds[np.isfinite(self.speeds)], initial=5.0))

    @cached_property
    def track_bounds(self):
        points = self.track[np.isfinite(self.track).all(axis=1)]
        return (points.min(axis=0), points.max(axis=0)) if len(points) else None

    def read(self, i):
        frame, ts, values = int(self.frames[i]["frame"]), self.times[i], []
        for stream in self.streams:
            try:
                row = at_frame(self.indices, frame, ts, stream.name)
                values.append(stream.read(row))
            except (OSError, ValueError, KeyError, IndexError, cv2.error) as exc:
                label = f"{self.actor}/{stream.name}, frame {frame}"
                raise ValueError(f"{label}: {exc}") from exc
        state = at_frame(self.status, frame, ts, self.actor) if self.status else {}
        return values, state


def latest(directory=None):
    directory = directory or ROOT / "raw_data"
    runs = discover_recordings(directory)
    check(runs, f"No completed recording found in {directory}")
    return max(
        runs, key=lambda run: ((run / "master_index.csv").stat().st_mtime_ns, run)
    )


def export_ipm(run, output):
    """Publish one RGBA PNG per master frame and its pixel-to-body convention."""
    ipm = run.ipm
    check(
        ipm is not None,
        "IPM export needs four or six perimeter fisheyes, explicit Kannala–Brandt "
        "intrinsics, and footprint_xy_m in vehicle_metadata.json; omit manual sensor selection",
    )
    output = output.resolve()
    check(not output.exists(), f"Choose a new IPM output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ipm-", dir=output.parent) as temp:
        stage = Path(temp) / "ipm"
        stage.mkdir()

        def save(name, data):
            if not cv2.imwrite(str(stage / name), data):
                raise OSError(f"Failed to write {name}")

        save("coverage.png", ipm.coverage)  # Pixel values are camera counts, 0..6.
        with (stage / "index.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("frame", "timestamp", "file"))
            for i, row in enumerate(run.frames):
                bgra = cv2.cvtColor(ipm.stitch(run.read(i)[0]), cv2.COLOR_RGB2BGRA)
                bgra[:, :, 3] = np.where(ipm.coverage, 255, 0)
                name = f"{int(row['frame']):010d}.png"
                save(name, bgra)
                writer.writerow((row["frame"], row["timestamp"], name))
        meta = {
            "actor": run.actor,
            "map": run.meta["map"],
            "frame_count": len(run.frames),
            "sensors": [s.name for s in run.streams],
            "size": [ipm.size, ipm.size],
            "metres_per_pixel": ipm.metres_per_pixel,
            "plane_z_body_m": 0,
            "axes": "top = body +x (forward), left = body +y (left); origin at image centre",
            "alpha": "0 = footprint or unobserved, 255 = observed",
            "coverage": ipm.stats,
            "optical_headings_deg": ipm.headings,
        }
        (stage / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        stage.rename(output)


@contextmanager
def video_encoder(target, fps, crf, *, log=None):
    """Stream RGB frames to FFmpeg and check its exit status before publishing the MP4."""
    command = [imageio_ffmpeg.get_ffmpeg_exe()]
    if log is not None:
        command.append("-hide_banner")
    size = f"{layout.W}x{layout.H}"
    command.extend(["-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"])
    command.extend(["-s", size, "-r", str(fps), "-i", "pipe:0"])
    command.extend(["-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf)])
    command.extend(["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)])
    with (
        log.open("wb") if log is not None else nullcontext() as err,
        subprocess.Popen(command, stdin=subprocess.PIPE, stderr=err) as proc,
    ):
        try:
            yield proc.stdin.write
            proc.stdin.close()
        except BaseException as exc:
            if isinstance(exc, BrokenPipeError) and log is not None:
                raise ValueError(
                    f"Video encoder stopped: {log.read_text(errors='replace')}"
                ) from exc
            proc.kill()
            raise
        if proc.wait():
            if log is None:
                raise ValueError("FFmpeg failed to encode batch reel")
            raise ValueError(
                f"Video encoding failed: {log.read_text(errors='replace')}"
            )


def render(run, output, max_seconds, full, crossing=False, occlusion=False):
    # Cache only the current source frame. Timeline and orbit progress may change between repeats.
    replay = None
    if crossing or occlusion:
        mode = OcclusionReplay if occlusion else CrossingReplay
        replay = mode(run, Stream.hss(run))

    @lru_cache(maxsize=1)
    def sample(i):
        values, state = run.read(i)
        if replay:
            return replay.compose(run, i, values)
        if run.ipm is None:
            return values, state
        return values, run.ipm.stitch(values), state

    fps, length = 24, run.duration if full else min(max_seconds, max(3.0, run.duration))
    count = max(1, round(length * fps))
    speed, output = run.duration / (count / fps), output.resolve()
    check(output.suffix.lower() == ".mp4", "Output must be an .mp4 file")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".preview-", dir=output.parent) as temp:
        target = Path(temp) / "video.mp4"
        compose = layout.compose if replay or run.ipm is None else layout.surround
        with video_encoder(
            target, fps, crf=19, log=Path(temp) / "encoder.log"
        ) as write:
            for k in range(count):
                # The simulator's float time step can differ from the ideal cadence by nanoseconds.
                timestamp = run.times[0] + run.duration * k / count
                i = bisect_right(run.times, timestamp + 1e-6) - 1
                if k == count - 1 and count > 1:
                    i = len(run.frames) - 1
                canvas = sample(i)
                if not replay:
                    canvas = compose(run, i, *canvas, k / max(count - 1, 1), speed)
                write(canvas.tobytes())
        os.replace(target, output)
    return count / fps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add = parser.add_argument
    add(
        "recording",
        nargs="?",
        type=Path,
        help="Run directory (default: latest complete run)",
    )
    add("-o", "--output", type=Path, help="Output MP4 (default: RECORDING/preview.mp4)")
    add("--actor", help="Recorded actor name (default: ego or first actor)")
    add("--primary", help="Sensor name for the left view")
    add("--secondary", help="Sensor name for the right view")
    scene = parser.add_mutually_exclusive_group()
    replays = {
        "--occlusion": "Show verified moving-rig walker occlusions",
        "--crossing": "Show the validated pedestrian track, RGB and HSS hits",
    }
    for flag, description in replays.items():
        scene.add_argument(flag, action="store_true", help=description)
    add(
        "--export-ipm",
        type=Path,
        metavar="DIR",
        help="Also export every synchronized metric IPM into a new directory",
    )
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument(
        "--max-seconds",
        type=float,
        default=15,
        help="Preview duration cap, defaults to 15",
    )
    duration.add_argument(
        "--full", action="store_true", help="Play the full run at simulation speed"
    )
    add(
        "--list",
        action="store_true",
        help="List complete recordings under the input directory",
    )
    args = parser.parse_args()
    try:
        check(
            0 < args.max_seconds < math.inf,
            "--max-seconds must be a finite positive number",
        )
        if args.list:
            for path in discover_recordings(args.recording or ROOT / "raw_data"):
                print(path)
            return
        root = args.recording
        if root is None or not (root / "dataset_info.json").is_file():
            root = latest(root)
        run = Recording(root, args.actor, args.primary, args.secondary)
        prefix = (
            "occlusion_" if args.occlusion else "crossing_" if args.crossing else ""
        )
        output = args.output or run.root / (prefix + "preview.mp4")
        if args.export_ipm:
            export_ipm(run, args.export_ipm)
        seconds = render(
            run, output, args.max_seconds, args.full, args.crossing, args.occlusion
        )
    except (OSError, ValueError, KeyError, cv2.error) as exc:
        parser.exit(1, f"Preview failed: {exc}\n")
    print(f"{output.resolve()} • {layout.W}x{layout.H} • {seconds:.2f}s • {run.actor}")


if __name__ == "__main__":
    main()
