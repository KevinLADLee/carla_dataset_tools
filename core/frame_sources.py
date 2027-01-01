"""Bind optional per-frame capture evidence to the recording, attempt and CARLA world."""

import hashlib
import json
from pathlib import Path

from config.sensor_catalog import PRIMARY_TABLES
from config.validation import finite_number
from core import check

SOURCE_INDEX = "frame_sources.csv"
SOURCE_FIELDS = (
    "capture_endpoint",
    "world_id",
    "actual_map",
    "actual_weather",
    "actual_tm_port",
)


def batch_token(plan, job_id, number):
    return f"{plan['plan_sha256']}:{job_id}:{number}"


def check_attempt_endpoint(plan, instances, job_id, number, entry):
    """Use the same binding for resume, publication and independent replay."""
    if instances is None:
        if "capture_endpoint" in entry:
            raise ValueError(f"{job_id}: missing capture instances")
        return
    token = batch_token(plan, job_id, number)
    if not any(
        entry.get("capture_endpoint") == dict(server, token=token)
        for server in instances
    ):
        raise ValueError(f"{job_id}: unexpected capture endpoint or attempt token")


def _ports(instance):
    if (
        not isinstance(instance, dict)
        or set(instance) != {"host", "port", "tm_port"}
        or not isinstance(instance["host"], str)
        or not instance["host"].strip()
        or type(instance["port"]) is not int
        or not 1 <= instance["port"] <= 65533
        or type(instance["tm_port"]) is not int
        or not 1 <= instance["tm_port"] <= 65535
    ):
        raise ValueError(f"Invalid capture instance: {instance}")
    ports = set(range(instance["port"], instance["port"] + 3))
    if instance["tm_port"] in ports:
        raise ValueError(f"Traffic Manager port overlaps the CARLA server: {instance}")
    return ports | {instance["tm_port"]}


def validate_instances(instances):
    """Offline validation without requiring the capture host to be reachable."""
    check(
        isinstance(instances, list) and len(instances) >= 2,
        "Parallel capture requires at least two instances",
    )
    used = {}
    for instance in instances:
        ports, host = _ports(instance), instance["host"].lower()
        reserved = used.setdefault("127.0.0.1" if host == "localhost" else host, set())
        if ports & reserved:
            raise ValueError(f"Overlapping instance ports: {instance}")
        reserved.update(ports)


def source_summary(meta):
    """Validate actual world evidence and return the fields bound by a publication."""
    if "capture_endpoint" not in meta:
        return {}
    endpoint = meta["capture_endpoint"]
    if (
        not isinstance(endpoint, dict)
        or not isinstance(endpoint.get("token"), str)
        or not endpoint["token"].strip()
    ):
        raise ValueError("Invalid capture_endpoint or missing attempt token")
    _ports({k: v for k, v in endpoint.items() if k != "token"})
    if (
        type(meta["world_id"]) is not int
        or meta["world_id"] < 0
        or type(meta["actual_tm_port"]) is not int
        or meta["actual_tm_port"] != endpoint["tm_port"]
        or meta["actual_map"] != meta["map"].rsplit("/", 1)[-1]
        or meta["actual_weather"] != (meta["weather"] or "default")
    ):
        raise ValueError(
            "Recorded CARLA world, weather or Traffic Manager differs from request"
        )
    weather = meta["weather_parameters"]
    if (
        not isinstance(weather, dict)
        or not weather
        or not all(map(finite_number, weather.values()))
    ):
        raise ValueError("Missing or invalid measured CARLA weather")
    result = {field: meta[field] for field in SOURCE_FIELDS}
    result["frame_sources_sha256"] = meta["index_checkpoint"]["files"][SOURCE_INDEX][
        "sha256"
    ]
    return result


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def frame_source(root, meta, frame, timestamp, files):
    """Hash immutable sensor payloads after the per-frame save barrier."""
    root, hashes = Path(root), {}
    for path in files:
        # IMU and GNSS append to a shared CSV. Their rows are validated by the
        # normal per-observation decoder, never rehashed as a growing file.
        if path.name in PRIMARY_TABLES.values():
            continue
        relative = path.relative_to(root)
        if (
            ".." in relative.parts
            or not path.stem.isdecimal()
            or int(path.stem) != frame
        ):
            raise ValueError(
                f"Unexpected frame source file at frame {frame}: {relative}"
            )
        hashes[relative.as_posix()] = file_sha256(path)
    return dict(
        frame=frame,
        timestamp=float(timestamp),
        **meta["capture_endpoint"],
        world_id=meta["world_id"],
        actual_map=meta["actual_map"],
        actual_weather=meta["actual_weather"],
        weather_parameters=json.dumps(
            meta["weather_parameters"], sort_keys=True, separators=(",", ":")
        ),
        world_sha256=file_sha256(root / "others.world_0" / f"{frame:010d}.pkl"),
        sensor_sha256=json.dumps(hashes, sort_keys=True, separators=(",", ":")),
    )


def check_source(row, expected):
    """Reject swapped payloads even when both worlds have the same clock and layout."""
    frame = expected["frame"]
    if not row or row.keys() != expected.keys():
        raise ValueError(f"Missing or malformed frame source at frame {frame}")
    for field, value in expected.items():
        if row[field] == str(value):
            continue
        if field == "sensor_sha256":
            saved, actual = json.loads(row[field]), json.loads(value)
            for key in sorted(saved.keys() | actual.keys()):
                check(
                    saved.get(key) == actual.get(key),
                    f"{key} at frame {frame}: source SHA-256 mismatch",
                )
        raise ValueError(f"Frame source {field} mismatch at frame {frame}")
