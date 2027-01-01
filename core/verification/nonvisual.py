"""Decode CARLA 1.0 non-image observations and compare them with their frame index."""

import base64
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from plyfile import PlyData

from config.sensor_catalog import PRIMARY_TABLES, SUMMARY_TABLES
from core.recording_index import by_frame, complete_row, csv_rows, same_time
from core.semantic_palette import PALETTE_RGB

from .checks import check, sensor_metadata

LIDAR, HSS = "sensor.lidar.ray_cast", "sensor.lidar.hss_lidar"
SEMANTIC = "sensor.lidar.ray_cast_semantic"
RADAR = "sensor.other.radar"
IMU, GNSS = "sensor.other.imu", "sensor.other.gnss"
CAM, CUSTOM = "sensor.other.v2x", "sensor.other.v2x_custom"
_EXTENSIONS = {
    LIDAR: "ply",
    HSS: "ply",
    SEMANTIC: "ply",
    RADAR: "csv",
    CAM: "json",
    CUSTOM: "json",
}
NONVISUAL_TYPES = set(_EXTENSIONS) | {IMU, GNSS}
RADAR_FIELDS = ["x", "y", "z", "depth", "velocity", "azimuth", "altitude"]
IMU_FIELDS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z", "compass"]
GNSS_FIELDS = ["latitude", "longitude", "altitude"]
POWER_FIELDS = ["avg_power", "min_power", "max_power"]


def _finite(value, field):
    number = float(value)
    check(math.isfinite(number), f"non-finite {field}")
    return number


def _integer(value, low, high, name):
    check(type(value) is int and low <= value <= high, f"invalid {name}: {value!r}")


def _clock(actual, expected):
    check(
        same_time(float(actual), expected),
        f"timestamp {actual} differs from index {expected}",
    )


def _checked_rows(stream, fields, label):
    rows = csv_rows(stream)
    check(rows.fieldnames == list(fields), f"unexpected columns in {label}")
    for record in rows:
        check(complete_row(record), f"bad CSV record in {label}")
        yield record


@lru_cache(maxsize=32)
def _table(path, fields, mtime, size):
    # The cache key includes file metadata so a growing recording is reread.
    with path.open("rb") as stream:
        return by_frame(_checked_rows(stream, fields, path.name), path.name)


def _aggregate(path, fields, frame, timestamp, record=None):
    columns = ("frame", "timestamp", *fields)
    if record is None:
        stat = path.stat()
        records = _table(path, columns, stat.st_mtime_ns, stat.st_size)
        check(frame in records, f"missing frame {frame} in {path.name}")
        record = records[frame]
    else:
        # RecordingReader stops at the published prefix, even with a torn CSV suffix.
        check(tuple(record) == columns, f"unexpected columns in {path.name}")
        check(int(record["frame"]) == frame, f"wrong frame in {path.name}")
    _clock(record["timestamp"], timestamp)
    return record


def _lidar(sensor_type, path, expected_count, metadata):
    vertex = PlyData.read(path)["vertex"].data
    semantic = sensor_type == SEMANTIC
    fields = (
        ("x", "y", "z", "cos_angle", "obj_idx", "obj_tag")
        if semantic
        else ("x", "y", "z", "intensity")
    )
    check(vertex.dtype.names == fields, f"invalid PLY fields {vertex.dtype.names}")
    check(
        len(vertex) == expected_count, f"{len(vertex)} points != index {expected_count}"
    )
    for field in fields[:4]:
        numbers = vertex[field]
        check(
            numbers.dtype.kind == "f" and numbers.itemsize == 4,
            f"{field} must be float32",
        )
        check(np.isfinite(numbers).all(), f"non-finite {field}")
    if semantic:
        check((np.abs(vertex["cos_angle"]) <= 1 + 1e-6).all(), "cos_angle out of range")
        for field in ("obj_idx", "obj_tag"):
            values = vertex[field]
            # Early 1.0 runs had no metadata and used signed IDs. Only lossless values are readable.
            allowed_kinds = "u" if metadata else "ui"
            check(
                values.dtype.kind in allowed_kinds
                and values.itemsize == 4
                and (values >= 0).all(),
                f"{field} must preserve uint32 IDs",
            )
        check(
            (vertex["obj_tag"] < len(PALETTE_RGB)).all(),
            "unknown CARLA 1.0 semantic class",
        )
    else:
        intensity = vertex["intensity"]
        check(
            ((intensity >= -1e-6) & (intensity <= 1 + 1e-6)).all(),
            "invalid lidar intensity",
        )
    attrs = metadata.get("carla_blueprint", {}).get("attributes", {})
    if len(vertex) and "range" in attrs and float(attrs.get("noise_stddev", 0)) == 0:
        xy = np.hypot(vertex["x"], vertex["y"])
        check(
            (np.hypot(xy, vertex["z"]) <= float(attrs["range"]) + 0.02).all(),
            "point outside configured range",
        )
        if sensor_type == HSS:
            azimuth = np.degrees(np.arctan2(vertex["y"], vertex["x"]))
            elevation = np.degrees(np.arctan2(vertex["z"], xy))
            check(
                (np.abs(azimuth) <= float(attrs["horizontal_fov"]) / 2 + 0.01).all(),
                "point outside HSS horizontal FOV",
            )
            check(
                (
                    (elevation >= float(attrs["lower_fov"]) - 0.01)
                    & (elevation <= float(attrs["upper_fov"]) + 0.01)
                ).all(),
                "point outside HSS vertical FOV",
            )


def _radar(path, metadata, expected_count):
    maximum = float(metadata["attributes"]["range"]) + 0.02
    with path.open("rb") as stream:
        count = 0
        for record in _checked_rows(stream, RADAR_FIELDS, path.name):
            x, y, z, depth, _, az, el = [_finite(record[k], k) for k in RADAR_FIELDS]
            check(
                0 <= depth <= maximum and abs(az) <= math.pi and abs(el) <= math.pi / 2,
                "invalid radar polar coordinates",
            )
            planar = depth * math.cos(el)
            expected = (
                planar * math.cos(az),
                -planar * math.sin(az),
                depth * math.sin(el),
            )
            check(
                all(
                    math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-4)
                    for a, b in zip((x, y, z), expected)
                ),
                "radar Cartesian coordinates differ from recorded depth/angles",
            )
            count += 1
        if expected_count is not None:
            check(
                count == int(expected_count), "radar detection count differs from index"
            )


def _v2x(sensor_type, path, frame, timestamp, expected_count, aggregate=None):
    payload = json.loads(path.read_text(encoding="utf-8"))
    check(
        type(payload["frame"]) is int and payload["frame"] == frame,
        "V2X frame mismatch",
    )
    _clock(payload["timestamp"], timestamp)
    messages = payload["messages"]
    check(isinstance(messages, list), "V2X messages must be a list")
    _integer(payload["message_count"], len(messages), len(messages), "V2X count")
    if expected_count is not None:
        check(
            int(expected_count) == len(messages), "V2X message count differs from index"
        )
    if "observation" in payload:
        observation = payload["observation"]
        check(
            observation in {"callback", "no_callback_before_save"},
            "invalid V2X observation",
        )
        check(
            observation == "callback" or not messages,
            "missing callback with received messages",
        )
    message_id = "CAM" if sensor_type == CAM else "CUSTOM"
    powers = []
    for packet in messages:
        powers.append(_finite(packet["power"], "power"))
        header = packet["header"]
        _integer(header["Station ID"], 0, 2**32 - 1, "Station ID")
        _integer(header["Protocol Version"], 0, 255, "Protocol Version")
        check(
            header["Message ID"] == message_id,
            "incorrect V2X Message ID",
        )
        body = packet["message"]
        if sensor_type == CAM:
            _integer(body["Generation Delta Time"], 0, 65535, "Generation Delta Time")
            basic = body["CAM Parameters"]["Basic Container"]
            station = basic["Station Type"]
            check(isinstance(station, str) and station, "missing CAM station type")
            position = basic["Reference Position"]
            for key, limit in [("Latitude", 900000000), ("Longitude", 1800000000)]:
                # The upper sentinel denotes an unavailable coordinate.
                _integer(position[key], -limit, limit + 1, key)
        else:
            check(isinstance(body, str), "custom V2X message must be a string")
            encoding = packet.get("encoding", "utf-8")
            check(encoding in {"utf-8", "base64"}, "unknown V2X encoding")
            data = (
                base64.b64decode(body, validate=True)
                if encoding == "base64"
                else body.encode("utf-8")
            )
            check(len(data) <= 100, "custom V2X payload exceeds CARLA 1.0 buffer")
    summary_file = SUMMARY_TABLES[sensor_type]
    summary = _aggregate(
        path.parent / summary_file,
        ["message_count", *POWER_FIELDS],
        frame,
        timestamp,
        aggregate,
    )
    check(int(summary["message_count"]) == len(messages), "V2X summary count mismatch")
    stats = (
        (sum(powers) / len(powers), min(powers), max(powers))
        if powers
        else (0.0, 0.0, 0.0)
    )
    for key, value in zip(POWER_FIELDS, stats):
        check(
            math.isclose(_finite(summary[key], key), value, rel_tol=0, abs_tol=1e-5),
            f"V2X summary {key} mismatch",
        )


def validate_nonvisual(
    sensor_type, sensor_dir: Path, row: dict, sensor_name: str, *, aggregate=None
):
    """Raise on an invalid sensor observation, keyed by its parent actor's sensor_index row."""
    check(sensor_type in NONVISUAL_TYPES, f"unsupported sensor {sensor_type}")
    frame, timestamp = int(row["frame"]), _finite(row["timestamp"], "timestamp")
    filename = PRIMARY_TABLES.get(sensor_type)
    if filename is None:
        filename = f"{frame:010d}.{_EXTENSIONS[sensor_type]}"
    check(row[f"{sensor_name}_file"] == filename, f"expected indexed file {filename}")
    path = sensor_dir / filename
    if sensor_type in SUMMARY_TABLES:
        count = row.get(f"{sensor_name}_message_count")
        _v2x(sensor_type, path, frame, timestamp, count, aggregate)
    elif sensor_type in PRIMARY_TABLES:
        fields = IMU_FIELDS if sensor_type == IMU else GNSS_FIELDS
        record = _aggregate(path, fields, frame, timestamp, aggregate)
        values = {field: _finite(record[field], field) for field in fields}
        if sensor_type == IMU:
            check(
                -1e-6 <= values["compass"] <= math.tau + 1e-6, "compass outside [0, 2π]"
            )
        else:
            check(
                abs(values["latitude"]) <= 90 and abs(values["longitude"]) <= 180,
                "GNSS outside geographic bounds",
            )
    else:
        # Early semantic LiDAR takes are the only point clouds without metadata.
        source = sensor_dir / "sensor_metadata.json"
        metadata = {}
        if sensor_type != SEMANTIC or source.exists():
            metadata = sensor_metadata(source.read_bytes())
        if sensor_type == RADAR:
            _radar(path, metadata, row.get(f"{sensor_name}_detection_count"))
        else:
            _lidar(sensor_type, path, int(row[f"{sensor_name}_points_count"]), metadata)
