"""Stream committed frame groups from one CARLA 1.0 recording, without a server."""

import csv
import json
import math
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from config.config_manager import ConfigManager
from config.sensor_catalog import AGGREGATE_TABLES, PRIMARY_TABLES, RAW_TYPES
from core import check
from core.geometry import POSE_FIELDS
from core.index_checkpoint import verify_checkpoint
from core.recording_index import (
    complete_row,
    csv_rows,
    indexed_file,
    inside,
    same_time,
    world_index,
)
from core.types import ObjectLabel, WorldLabels


@dataclass(frozen=True)
class Observation:
    """Indexed file and pose, with optional raw sidecar, CSV data and pre-encoding digest."""

    path: Path
    pose: dict
    raw_path: Path | None
    data: dict | None
    raw_sha256: str | None = None


@dataclass(frozen=True)
class RecordedFrame:
    frame: int
    timestamp: float
    vehicle_status: dict | None
    observations: dict[str, Observation]
    objects: list[ObjectLabel]


@dataclass(frozen=True)
class ActorFrame:
    """One actor's selected streams and the raw index row used to locate them."""

    vehicle_status: dict | None
    observations: dict[str, Observation]
    sensor_index: dict | None


@dataclass(frozen=True)
class FrameGroup:
    """Synchronized views of multiple actors sharing one clock and world snapshot."""

    frame: int
    timestamp: float
    master: dict
    actors: dict[str, ActorFrame]
    objects: list[ObjectLabel]


def index_rows(stack, path):
    """Decode physical lines on demand, never a torn, uncommitted UTF-8 suffix."""
    stream = stack.enter_context(path.open("rb"))
    return csv_rows(stream, strict=True)


def _metadata(path):
    try:
        value = json.loads(path.read_bytes())
    except ValueError as exc:
        raise ValueError(f"{path}: malformed metadata ({exc})") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a metadata object")
    return value


class _Table:
    def __init__(self, stack, path):
        self.path, self.rows = path, index_rows(stack, path)
        header = self.rows.fieldnames or ()
        check(
            {"frame", "timestamp"}.issubset(header) and len(set(header)) == len(header),
            f"{path}: invalid index header",
        )

    def take(self, frame, timestamp=None):
        try:
            row = next(self.rows, None)
            check(complete_row(row), "missing or malformed row")
            stamp = float(row["timestamp"])
            if (
                int(row["frame"]) != frame
                or not math.isfinite(stamp)
                or (timestamp is not None and not same_time(stamp, timestamp))
            ):
                raise ValueError(
                    f"found frame {row['frame']} at {stamp}, expected timestamp {timestamp}"
                )
            return row
        except (KeyError, ValueError, csv.Error) as exc:
            raise ValueError(f"{self.path} at frame {frame}: {exc}") from exc


def _objects(directory, row, frame, timestamp):
    if not row["pkl_file"] and int(row["object_count"]) == 0:
        return []
    path = indexed_file(directory, row["pkl_file"], frame, "world objects")
    try:
        with path.open("rb") as stream:
            objects = WorldLabels(stream).load()
        if (
            not isinstance(objects, list)
            or len(objects) != int(row["object_count"])
            or any(
                not isinstance(o, ObjectLabel)
                or o.frame != frame
                or not same_time(o.timestamp, timestamp)
                for o in objects
            )
        ):
            raise ValueError("world label count or clock mismatch")
        return objects
    except Exception as exc:
        raise ValueError(f"{path} at frame {frame}: {exc}") from exc


def _observation(directory, kind, index, pose, data, frame):
    name = directory.name
    label, primary = f"{directory.parent.name}/{name}", index.get(name + "_file")
    if kind in PRIMARY_TABLES:
        check(
            primary == PRIMARY_TABLES[kind],
            f"{label} at frame {frame}: unexpected aggregate file {primary!r}",
        )
        path = directory / primary
    else:
        path = indexed_file(directory, primary, frame, label)
    raw = None
    if kind in RAW_TYPES:
        raw = indexed_file(
            directory, index.get(name + "_raw_file"), frame, label + " raw"
        )
        if raw.parent != directory / "raw":
            raise ValueError(f"{label} at frame {frame}: expected raw data in raw/")
    try:
        values = (float(pose[k]) for k in POSE_FIELDS)
        check(all(map(math.isfinite, values)), "non-finite pose")
    except (KeyError, ValueError) as exc:
        raise ValueError(f"{label} at frame {frame}: invalid pose ({exc})") from exc
    return Observation(
        path, pose, raw, data, raw_sha256=index.get(name + "_raw_sha256")
    )


class _ActorTables:
    """Advance all selected files for one actor in lockstep with the master."""

    def __init__(self, run, actor, sensors, table):
        catalog = run.sensors[actor]
        if isinstance(sensors, str):
            sensors = [sensors]
        self.selected = {
            name: catalog[name] for name in (catalog if sensors is None else sensors)
        }
        self.rig = inside(run.root, actor)
        vehicle = run.manifest["actors"][actor]["type"].startswith("vehicle.")
        self.status = table(self.rig / "vehicle_status.csv") if vehicle else None
        self.index = table(self.rig / "sensor_index.csv") if self.selected else None
        self.poses, self.aggregates = {}, {}
        for name, kind in self.selected.items():
            run.calibration(actor, name)
            folder = inside(self.rig, name)
            self.poses[name] = table(folder / "poses.csv")
            if kind in AGGREGATE_TABLES:
                self.aggregates[name] = table(folder / AGGREGATE_TABLES[kind])

    def take(self, frame, timestamp, include_payloads):
        state = self.status.take(frame, timestamp) if self.status else None
        entry = self.index.take(frame, timestamp) if self.index else None
        observations = {}
        for name, kind in self.selected.items():
            # Even before the requested window, advance every stream in lockstep.
            pose = self.poses[name].take(frame, timestamp)
            table = self.aggregates.get(name)
            data = table.take(frame, timestamp) if table else None
            if include_payloads:
                observations[name] = _observation(
                    self.rig / name, kind, entry, pose, data, frame
                )
        return ActorFrame(state, observations, entry)


class RecordingReader:
    """Snapshot the published prefix. Reopen to see later commits in a running take."""

    def __init__(self, directory, *, allow_partial=False):
        self.root = Path(directory).resolve()
        self.manifest = meta = _metadata(self.root / "dataset_info.json")
        status = meta.get("status")
        if status == "complete" and meta.get("failure_reason") is not None:
            raise ValueError(
                f"{self.root}: complete recording carries a failure reason"
            )
        readable = (
            ("complete", "partial", "running") if allow_partial else ("complete",)
        )
        if status not in readable:
            raise ValueError(f"{self.root}: recording status is {status!r}")
        if meta.get("client_version") != "1.0" or meta.get("server_version") != "1.0":
            raise ValueError(f"{self.root}: expected CARLA 1.0 client and server")
        if "index_checkpoint" in meta:
            verify_checkpoint(self.root, meta)
        self.config = ConfigManager().load_recording(self.root, manifest=meta)
        plan = self.config["recording"]
        self.step = plan["frame_step"]
        self.interval = self.step * self.config["world_settings"]["fixed_delta_seconds"]
        expected = len(range(0, plan["frame_total"], self.step))
        self.count = meta.get("complete_frame_groups")
        self.last_frame = meta.get("last_complete_frame")
        if (
            meta.get("frame_step") != self.step
            or meta.get("map") != plan["map"]
            or meta.get("requested_world_steps") != plan["frame_total"]
            or type(self.count) is not int
            or not 0 <= self.count <= expected
            or (
                status == "complete"
                and (meta.get("total_frames") != expected or self.count != expected)
            )
            or (self.count and type(self.last_frame) is not int)
        ):
            raise ValueError(
                f"{self.root}: manifest conflicts with recording plan or committed frame count"
            )
        self.first_frame = (
            self.last_frame - (self.count - 1) * self.step if self.count else None
        )
        self._frames = (
            range(self.first_frame, self.last_frame + 1, self.step)
            if self.count
            else range(0)
        )
        self.sensors = {}
        for actor in self.config["actors"]:
            parent = actor["name"]
            if meta["actors"][parent]["type"] != actor["type"]:
                raise ValueError(f"{parent}: actor type mismatch")
            self.sensors[parent] = {}
            for sensor in actor.get("sensors", []):
                name, kind = sensor["name"], sensor["type"]
                key = f"{parent}/{name}"
                entry = meta["sensors"].get(key, meta["sensors"].get(name, {}))
                if (
                    entry.get("parent") != parent
                    or entry.get("type") != kind
                    or meta["sensor_observations"].get(key) != self.count
                ):
                    raise ValueError(
                        f"{key}: sensor identity or observation count mismatch"
                    )
                self.sensors[parent][name] = kind

    def actor_metadata(self, actor):
        """Identity and static properties, including carla_actor_id for joining vehicle labels."""
        prefix = (
            "vehicle"
            if self.manifest["actors"][actor]["type"].startswith("vehicle.")
            else "infrastructure"
        )
        path = inside(self.root, f"{actor}/{prefix}_metadata.json")
        meta = _metadata(path)
        if meta.get(prefix + "_name") != actor:
            raise ValueError(f"{path}: actor identity mismatch")
        return meta

    def calibration(self, actor, sensor):
        """Return native sensor metadata, including camera_info when available."""
        kind = self.sensors[actor][sensor]
        path = inside(self.root, f"{actor}/{sensor}/sensor_metadata.json")
        meta = _metadata(path)
        if (
            meta.get("sensor_type") != kind
            or meta.get("sensor_id") != sensor
            or meta.get("parent_actor", actor) != actor
        ):
            raise ValueError(f"{path}: sensor identity mismatch")
        return meta

    def read(self, frame, actor, sensors=None, *, world=True) -> RecordedFrame:
        """Read one absolute frame. Reuse frames() for consecutive or windowed access."""
        if frame not in self._frames:
            raise KeyError(f"Frame {frame} is not committed")
        rows = self.frames(
            actor, sensors, first_frame=frame, last_frame=frame, world=world
        )
        with closing(rows):
            return next(rows)

    def frames(
        self,
        actor,
        sensors=None,
        *,
        first_frame=None,
        last_frame=None,
        start_time=None,
        end_time=None,
        world=True,
    ) -> Iterator[RecordedFrame]:
        """Scan inclusive frame and time windows. Pass actor=None for world snapshots alone."""
        selection = {} if actor is None else {actor: sensors}
        if actor is None and sensors:
            raise KeyError("Selecting sensors requires an actor")
        groups = self.frame_groups(
            selection,
            first_frame=first_frame,
            last_frame=last_frame,
            start_time=start_time,
            end_time=end_time,
            world=world,
        )
        with closing(groups):
            for group in groups:
                view = (
                    group.actors[actor]
                    if actor is not None
                    else ActorFrame(None, {}, None)
                )
                yield RecordedFrame(
                    group.frame,
                    group.timestamp,
                    view.vehicle_status,
                    view.observations,
                    group.objects,
                )

    def frame_groups(
        self,
        selection=None,
        *,
        first_frame=None,
        last_frame=None,
        start_time=None,
        end_time=None,
        world=True,
    ) -> Iterator[FrameGroup]:
        """Scan inclusive windows by actor and sensor. None selects all, an empty mapping selects only world data."""
        if any(t is not None and not math.isfinite(t) for t in (start_time, end_time)):
            raise ValueError("Expected finite simulation time")
        if not self.count:
            return
        if selection is None:
            selection = dict.fromkeys(self.sensors)
        with ExitStack() as stack:
            tables = []

            def table(path):
                source = _Table(stack, path)
                tables.append(source)
                return source

            master = table(self.root / "master_index.csv")
            rigs = {
                name: _ActorTables(self, name, sensors, table)
                for name, sensors in selection.items()
            }
            objects = table(world_index(self.root)) if world else None
            previous = None
            for frame in self._frames:
                if last_frame is not None and frame > last_frame:
                    break
                entry = master.take(frame)
                timestamp = float(entry["timestamp"])
                if (
                    previous is not None
                    and abs(timestamp - previous - self.interval) > 1e-5
                ):
                    raise ValueError(
                        f"Invalid master timestamp at frame {frame}: {timestamp}"
                    )
                previous = timestamp
                if end_time is not None and timestamp > end_time:
                    break
                include = (first_frame is None or frame >= first_frame) and (
                    start_time is None or timestamp >= start_time
                )
                row = objects.take(frame, timestamp) if world else None
                actors = {
                    name: rig.take(frame, timestamp, include)
                    for name, rig in rigs.items()
                }
                if include:
                    labels = (
                        _objects(objects.path.parent, row, frame, timestamp)
                        if world
                        else []
                    )
                    yield FrameGroup(frame, timestamp, entry, actors, labels)
            else:
                # Complete scans reject trailing rows. Interrupted takes retain
                # unpublished suffixes, which must never be decoded.
                if self.manifest["status"] == "complete":
                    for source in tables:
                        check(
                            next(source.rows, None) is None,
                            f"{source.path}: unexpected row after frame {self.last_frame}",
                        )
