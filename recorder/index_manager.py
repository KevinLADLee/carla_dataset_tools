"""Publish dataset_info.json after each durable segment of master, sensor and object indices."""

import csv
import hashlib
import io
import logging
import math
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

from config.config_manager import with_actor_names
from config.sensor_catalog import RT_TYPES
from core.frame_sources import SOURCE_INDEX, frame_source
from core.index_checkpoint import interrupted_status, write_manifest

logger = logging.getLogger(__name__)


class IndexManager:
    def __init__(self, base_save_dir: str, config: dict):
        self.base_save_dir = base_save_dir
        self.config = with_actor_names(config)
        self.start_time = datetime.now()
        actors, sensors = {}, {}
        mounted = []
        for actor in self.config.get("actors", []):
            parent = actor["name"]
            actors[parent] = {k: actor.get(k, "unknown") for k in ("type", "role")}
            mounted.extend((parent, s) for s in actor.get("sensors", []))
        # Use short names in the manifest, qualified names for coverage checks.
        names = Counter(s["name"] for _, s in mounted)
        self.expected_sensors = set()
        for parent, sensor in mounted:
            name = sensor["name"]
            path = f"{parent}/{name}"
            self.expected_sensors.add(path)
            sensors[path if names[name] > 1 else name] = self._sensor_entry(
                parent, sensor
            )
        self.sensor_observations = Counter(
            {k: 0 for k in sorted(self.expected_sensors)}
        )
        self.master_index_data = []
        self.actor_index_data = {}
        self.world_index_data = []
        self.source_rows = []
        self._settings = self.config.get("world_settings", {})
        recording = config.get("recording", {})
        self.segment_frames = recording.get("index_segment_frames", 200)
        self._previous = self._start_stamp = None
        self._flush_failed, self._columns, self._hashes = False, {}, {}
        self.queue_peaks = dict
        self.dataset_metadata = dict(
            dataset_name=os.path.basename(base_save_dir),
            created_at=self.start_time.strftime("%Y-%m-%d %H:%M:%S"),
            map=recording.get("map", "unknown"),
            weather=recording.get("weather", "default"),
            frame_rate=1.0 / self._settings.get("fixed_delta_seconds", 0.1),
            frame_step=recording.get("frame_step", 1),
            complete_frame_groups=0,
            total_frames=0,
            last_complete_frame=None,
            duration_seconds=0.0,
            sensor_observations=dict(self.sensor_observations),
            index_checkpoint=dict(
                version=1,
                segment_frames=self.segment_frames,
                segments=0,
                peak_buffered_frames=0,
                files={},
            ),
            actors=actors,
            sensors=sensors,
        )
        logger.info("IndexManager initialized for dataset: %s", base_save_dir)

    @staticmethod
    def _sensor_entry(parent, sensor):
        kind = sensor.get("type", "unknown")
        entry = {"parent": parent, "type": kind}
        if kind.startswith("sensor.camera"):
            entry.update(
                width=sensor.get("image_size_x", 800),
                height=sensor.get("image_size_y", 600),
            )
            if kind in RT_TYPES:
                entry["camera_model"] = sensor.get("camera_model", "perspective")
            # With explicit intrinsics, the ray-traced lens derives coverage from the lens model.
            if kind not in RT_TYPES or float(sensor.get("fx", 0)) <= 0:
                entry["fov"] = sensor.get("fov", 90.0)
        elif kind == "sensor.lidar.hss_lidar":
            fields = (
                "channels",
                "range",
                "horizontal_fov",
                "horizontal_resolution",
                "rotation_frequency",
                "upper_fov",
                "lower_fov",
            )
            entry.update((key, sensor[key]) for key in fields if key in sensor)
        elif kind.startswith("sensor.lidar"):
            entry.update(
                channels=sensor.get("channels", 64),
                range=sensor.get("range", 100.0),
                points_per_second=sensor.get("points_per_second", 100000),
            )
        return entry

    def collect_frame_info(self, frame_id: int, timestamp: float, actors_info: dict):
        if not math.isfinite(timestamp):
            raise ValueError(
                f"Frame {frame_id}: non-finite simulation timestamp {timestamp}"
            )
        previous = self._previous
        if self._flush_failed:
            raise RuntimeError("Index commit failed, refusing additional frames")
        if previous is not None and self._settings.get("synchronous_mode"):
            step = self.config["recording"]["frame_step"]
            elapsed = timestamp - previous["timestamp"]
            expected = step * self._settings["fixed_delta_seconds"]
            if frame_id != previous["frame"] + step or not math.isclose(
                elapsed, expected, abs_tol=1e-5
            ):
                raise ValueError(
                    f"Frame {frame_id} at {timestamp}: expected {step} world steps "
                    f"({expected} s) after frame {previous['frame']} at {previous['timestamp']}"
                )
        clock = dict(frame=frame_id, timestamp=timestamp)
        master = dict(clock, wall_time=datetime.now().isoformat(" ", "milliseconds"))
        rigs, world_rows, measurements = {}, [], {}
        for name, info in actors_info.items():
            kind = info.get("type")
            rig = kind in ("vehicle", "infrastructure")
            if kind == "sensor":
                master[f"has_{name}"] = info.get("file") is not None
            elif rig:
                master[f"has_{name}"] = True
            elif kind == "world":
                master[f"has_{name}_objects"] = info.get("objects_count", 0) > 0
            sensors = info.get("sensors", {})
            for sensor, obs in sensors.items():
                measurements[f"{name}/{sensor}"] = obs
            if rig or name.startswith(("vehicle_", "ego")):
                rigs[name] = self._vehicle_row(clock, sensors)
            elif kind == "world":
                counts = ("vehicle_count", "pedestrian_count", "static_count")
                row = dict(
                    clock,
                    pkl_file=info.get("file", ""),
                    object_count=info.get("objects_count", 0),
                )
                row.update((key, info.get(key, 0)) for key in counts)
                world_rows.append(row)
        observed = {name for name, obs in measurements.items() if obs.get("file")}
        if missing := self.expected_sensors - observed:
            raise ValueError(
                f"Frame {frame_id}: missing indexed observations {sorted(missing)}"
            )
        # Finalize can run after a failure. Only publish rows for complete frames.
        if "capture_endpoint" in self.dataset_metadata:
            root = Path(self.base_save_dir)
            files = (
                root / name / obs[field]
                for name, obs in measurements.items()
                for field in ("file", "raw_file")
                if obs.get(field)
            )
            source = frame_source(
                root, self.dataset_metadata, frame_id, timestamp, files
            )
            self.source_rows.append(source)
        for name, row in rigs.items():
            self.actor_index_data.setdefault(name, []).append(row)
        self.world_index_data.extend(world_rows)
        self.sensor_observations.update(observed)
        self.master_index_data.append(master)
        if self._previous is None:
            self._start_stamp = timestamp
        self._previous = clock
        if len(self.master_index_data) >= self.segment_frames:
            self._flush_segment()

    @staticmethod
    def _vehicle_row(clock, sensors):
        """Index sensor files and counts. Vehicle state stays in vehicle_status.csv."""
        row = clock.copy()
        fields = (
            "file",
            "raw_file",
            "raw_sha256",
            "points_count",
            "event_count",
            "detection_count",
            "message_count",
        )
        for name, obs in sensors.items():
            for field in fields:
                if field not in obs:
                    continue
                column = f"{name}_{field}"
                if column in row:
                    frame_id = clock["frame"]
                    raise ValueError(
                        f"Frame {frame_id}: duplicate sensor_index.csv column {column}"
                    )
                row[column] = obs[field]
        return row

    def _append_rows(self, relative, rows):
        """Append a single table. Only the manifest can make the new bytes visible."""
        path = Path(self.base_save_dir) / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        previous = self.dataset_metadata["index_checkpoint"]["files"].get(relative)
        if previous is None:
            self._columns[relative] = sorted({k for row in rows for k in row})
            self._hashes[relative] = hashlib.sha256()
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=self._columns[relative])
        if previous is None:
            writer.writeheader()
        writer.writerows(rows)
        data = buffer.getvalue().encode("utf-8")
        with path.open("ab" if previous else "xb") as stream:
            if previous and stream.tell() != previous["bytes"]:
                raise ValueError(f"{path}: index size changed outside the recorder")
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            length = stream.tell()
        self._hashes[relative].update(data)
        return {"bytes": length, "sha256": self._hashes[relative].hexdigest()}

    def _flush_segment(self):
        if not self.master_index_data or self._flush_failed:
            return
        # Never retry or publish a failed append. It may leave a partial CSV row.
        self._flush_failed, rows = True, len(self.master_index_data)
        tables = {
            f"{name}/sensor_index.csv": data
            for name, data in self.actor_index_data.items()
        }
        if self.world_index_data:
            tables["others.world_0/objects_index.csv"] = self.world_index_data
        if self.source_rows:
            tables[SOURCE_INDEX] = self.source_rows
        tables["master_index.csv"] = self.master_index_data
        checkpoint = self.dataset_metadata["index_checkpoint"]
        if checkpoint["segments"] and tables.keys() != checkpoint["files"].keys():
            raise ValueError("Indexed actors changed between segments")
        if any(len(t) != rows for t in tables.values()):
            raise ValueError("Inconsistent frame counts in index segment")
        files = {name: self._append_rows(name, data) for name, data in tables.items()}
        last = self.master_index_data[-1]
        total = self.dataset_metadata["complete_frame_groups"] + rows
        state = dict(
            checkpoint,
            segments=checkpoint["segments"] + 1,
            files=files,
            peak_buffered_frames=max(checkpoint["peak_buffered_frames"], rows),
            last_segment_first_frame=self.master_index_data[0]["frame"],
            last_segment_groups=rows,
        )
        self.publish_run(
            index_checkpoint=state,
            complete_frame_groups=total,
            total_frames=total,
            last_complete_frame=last["frame"],
            duration_seconds=last["timestamp"] - self._start_stamp,
            sensor_observations=dict(self.sensor_observations),
            sensor_queue_peaks=self.queue_peaks(),
        )
        for buffer in tables.values():
            buffer.clear()
        self.actor_index_data.clear()
        self._flush_failed = False
        logger.info(
            "Committed index segment %d through frame %d (%d groups)",
            state["segments"],
            last["frame"],
            total,
        )

    def finalize(self):
        self._flush_segment()
        if (
            not self.dataset_metadata["complete_frame_groups"]
            and not self._flush_failed
        ):
            self.publish_run()

    def publish_run(self, **fields):
        status = fields.get("status")
        if status == "complete":
            recording = self.config["recording"]
            expected = len(range(0, recording["frame_total"], recording["frame_step"]))
            if (
                self._flush_failed
                or self.dataset_metadata["complete_frame_groups"] != expected
            ):
                raise ValueError(
                    f"Cannot complete recording without all {expected} groups"
                )
        elif status in ("partial", "failed"):
            # A failed session may have committed a readable prefix before the error.
            fields["status"] = interrupted_status(self.dataset_metadata)
        metadata = dict(self.dataset_metadata, **fields)
        write_manifest(self.base_save_dir, metadata)
        self.dataset_metadata = metadata
        return metadata
