"""Collect, audit and edit a local multi-seed Town10HD batch."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.config_manager import ConfigManager
import itertools
from config.reappearance import add_targets, probe_groups

DEFAULT_PLAN = ROOT / "config/batches/town10hd.yaml"


def atomic_json(path, value):
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        staged.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        staged.replace(path)


def compile_plan(plan):
    """Resolve the baseline rig and archive concrete recording configurations."""
    if (
        plan["profile"] != "pedestrian_occlusion"
        or type(plan["duration_seconds"]) is not int
        or plan["duration_seconds"] < 120
    ):
        raise ValueError("The 20 Hz pedestrian_occlusion batch requires at least 120 seconds per segment")
    plans = plan["segments"]
    for key in ("name", "seed", "destination_xyz", "checkpoint_xy_m"):
        if len(plans) < 3 or len({json.dumps(p[key]) for p in plans}) != len(plans):
            raise ValueError(f"Expected at least three distinct segment values for {key}")
    result = []
    manager = ConfigManager()
    for segment in plans:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", segment["name"]):
            raise ValueError("Invalid segment name")
        goal, checkpoint = segment["destination_xyz"], segment["checkpoint_xy_m"]
        if len(goal) != 3 or len(checkpoint) != 2 or not all(math.isfinite(x) for x in [*goal, *checkpoint]):
            raise ValueError("Expected finite destination XYZ and checkpoint XY")
        config = manager.load_config(ROOT / "config/profiles/pedestrian_occlusion.yaml")
        config["recording"].update(seed=segment["seed"], frame_total=20 * plan["duration_seconds"])
        config["pedestrians"]["seed"] = segment["seed"]
        ego = next(a for a in config["actors"] if a["name"] == "ego_vehicle")
        start = ego["spawn_point"]
        ego["route"] = {
            "mode": "strict",
            "speed_kmh": ego.pop("tm_speed_kmh"),
            "waypoints": [
                {"x": start["x"], "y": -start["y"], "z": start["z"]},
                {"x": checkpoint[0], "y": -checkpoint[1], "z": 0.6},
                dict(zip("xyz", goal, strict=True)),
            ],
        }
        if plan.get("reappearance"):
            add_targets(config)
        source = yaml.safe_dump(config, sort_keys=False).encode()
        result.append((segment, source, hashlib.sha256(source).hexdigest()))
    return result


def complete_run(folder, digest, *, skip_rejected=False, renderer=None, probes=None):
    for manifest in sorted(
        folder.glob("record_*/dataset_info.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True
    ):
        data = json.loads(manifest.read_text())
        validation = manifest.parent / "batch_validation.json"
        if skip_rejected and validation.exists() and json.loads(validation.read_text())["status"] == "failed":
            continue
        if data["status"] == "complete" and data["config_sha256"] == digest:
            if probes and data.get("visibility_probes") != probes:
                continue
            if renderer:
                actual = data.get("renderer", {})
                if any(actual.get(key) != value for key, value in renderer.items()):
                    continue
                if hashlib.sha256((manifest.parent / "Engine.ini").read_bytes()).hexdigest() != renderer["sha256"]:
                    raise ValueError(f"Archived renderer configuration changed in {manifest.parent}")
            if hashlib.sha256((manifest.parent / "capture.yaml").read_bytes()).hexdigest() != digest:
                raise ValueError(f"Archived capture configuration changed in {manifest.parent}")
            return manifest.parent
    return None


def capture(folder, source, digest, host, port, renderer=None, probes=None):
    existing = complete_run(folder, digest, skip_rejected=True, renderer=renderer, probes=probes)
    if existing:
        return existing
    config = folder / "input.yaml"
    config.write_bytes(source)
    log = folder / f"capture_{datetime.now(timezone.utc):%Y%m%d_%H%M%S_%f}.log"
    with log.open("xb") as stream:
        process = subprocess.run(
            [
                sys.executable,
                str(ROOT / "data_recorder.py"),
                "--config",
                str(config),
                "--host",
                host,
                "--port",
                str(port),
                "--output-root",
                str(folder),
                *(["--launch-server", renderer["mode"]] if renderer else []),
                *(value for group in probes or () for value in ["--visibility-probes", *group]),
            ],
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        )
    run = complete_run(folder, digest, skip_rejected=True, renderer=renderer, probes=probes)
    if process.returncode or run is None:
        raise RuntimeError(f"Capture failed. See {log}")
    return run


def audit_stream_clocks(run):
    with (run / "master_index.csv").open(newline="") as stream:
        master = {int(row["frame"]): float(row["timestamp"]) for row in csv.DictReader(stream)}
    summary = {}
    config = ConfigManager().load_config(run / "capture.yaml")
    ego = next(actor for actor in config["actors"] if actor["name"] == "ego_vehicle")
    for sensor in ego["sensors"]:
        name = sensor["name"]
        path = run / ego["name"] / name / "poses.csv"
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        frames = [int(row["frame"]) for row in rows]
        unique = set(frames)
        offsets = [
            abs(float(row["timestamp"]) - master[frame])
            for row, frame in zip(rows, frames)
            if frame in master
        ]
        stats = {
            "samples": len(rows),
            "missing": len(master.keys() - unique),
            "duplicates": len(frames) - len(unique),
            "unexpected": len(unique - master.keys()),
            "out_of_order": sum(b < a for a, b in itertools.pairwise(frames)),
            "max_clock_offset_s": max(offsets) if offsets else None,
        }
        if (
            any(stats[key] for key in ("missing", "duplicates", "unexpected", "out_of_order"))
            or not offsets
            or not all(math.isfinite(d) and d <= 1e-6 for d in offsets)
        ):
            raise ValueError(f"{name} failed the per-stream clock check: {stats}")
        summary[name] = stats
    return summary


def audit(run, segment, duration, digest, probes=None):
    log = run.parent / "acceptance.log"
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OPENCV_FOR_THREADS_NUM="2")
    with log.open("w") as stream:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "tests/validate_occlusion_recording.py"), str(run)],
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
            env=env,
        )
    expected = 20 * duration
    visibility = {}
    if probes:
        metadata = json.loads((run / "dataset_info.json").read_text())
        if metadata["visibility_probes"] != probes or metadata["renderer"]["mode"] != "capture":
            raise ValueError(f"{segment['name']} has different capture settings or probe groups")
        probe_log = run.parent / "reappearance.log"
        with probe_log.open("w") as stream:
            checked = subprocess.run([sys.executable, str(ROOT / "tests/validate_render_reappearance.py"),
                                      "audit", str(run), "--expected-frames", str(expected)],
                                     stdout=stream, stderr=subprocess.STDOUT, env=env)
        if checked.returncode:
            raise RuntimeError(f"Instance reappearance audit failed. See {probe_log}")
        verified = json.loads((run / "reappearance.json").read_text())
        if verified["config_sha256"] != digest or not verified["both_types"] or verified["misses"]:
            raise ValueError(f"{segment['name']} failed the first-frame identity criteria")
        if sum(verified["geometry_counts"].values()) != expected * sum(len(group) - 1 for group in probes):
            raise ValueError(f"{segment['name']} has incomplete per-view target evidence")
        visibility = {"instances": verified["instance_ids"], "binding_frames": verified["binding_frames"],
                      "unbound_targets": verified["unbound_targets"], "geometry_counts": verified["geometry_counts"],
                      "reappearances": [e for e in verified["events"] if e["complete_hidden_ticks"] >= 3],
                      "renderer_sha256": metadata["renderer"]["sha256"]}
    if proc.returncode:
        raise RuntimeError(f"Full recording audit failed. See {log}")
    report = json.loads((run / "occlusion_acceptance.json").read_text())
    counts = {
        "sensor.camera.rt_lens": 6 * expected,
        "sensor.camera.instance_segmentation": 6 * expected,
        "sensor.lidar.hss_lidar": expected,
    }
    if (
        not all(report["checks"].values())
        or report["config_sha256"] != digest
        or report["decoded"] != counts
        or report["samples"] != expected
        or report["vehicles_m"]["ego_vehicle"] < 50
    ):
        raise ValueError(f"{segment['name']} failed batch sensor, duration or distance criteria")
    with (run / "ego_vehicle/vehicle_status.csv").open(newline="") as stream:
        status = list(csv.DictReader(stream))
    xy = np.array([[float(r[k]) for k in "xy"] for r in status])
    dist = np.linalg.norm(xy - segment["checkpoint_xy_m"], axis=1)
    near = int(np.argmin(dist))
    if dist[near] > 10:
        raise ValueError(f"{segment['name']} missed route checkpoint by {dist[near]:.1f} m")
    stream_clocks = audit_stream_clocks(run)
    if probes:
        edges = report["rgb_boundary_alignment"]
        if (len(edges) != 6 or any(item["frames"] != expected or not math.isfinite(item["median_px"])
                                  for item in edges.values()) or any(
                visibility["instances"].get(name) != code for name, code in report["instance_ids"].items())):
            raise ValueError(f"{segment['name']} failed the independent fisheye or pedestrian identity check")
        visibility["rgb_boundary_alignment"] = edges
        visibility["max_vehicle_position_error_m"] = report["max_vehicle_position_error_m"]
    compact_tracks = {n: {k: v for k, v in t.items() if k != "views"} for n, t in report["tracks"].items()}
    return {
        **segment,
        "recording": f"{segment['name']}/{run.name}",
        "config_sha256": digest,
        "frames": expected,
        "first_frame": report["first_frame"],
        "last_frame": report["last_frame"],
        "max_clock_offset_s": report["max_clock_offset_s"],
        "decoded": counts,
        "sensor_streams": stream_clocks,
        "missing_frames": sum(s["missing"] for s in stream_clocks.values()),
        "duplicate_frames": sum(s["duplicates"] for s in stream_clocks.values()),
        "ego_distance_m": report["vehicles_m"]["ego_vehicle"],
        "checkpoint_distance_m": float(dist[near]),
        "checkpoint_frame": int(status[near]["frame"]),
        "walkers": compact_tracks,
        "events": report["events"],
        **visibility,
    }


def audit_and_save(run, segment, duration, digest, probes=None):
    status = run / "batch_validation.json"
    try:
        summary = audit(run, segment, duration, digest, probes)
    except Exception as exc:
        atomic_json(status, {"status": "failed", "error": str(exc), "config_sha256": digest})
        raise
    atomic_json(status, {"status": "passed", "summary": summary})
    return summary


def execute(output, plan, stage, host, port, launch_server=False):
    compiled = compile_plan(plan)
    frozen = output / "batch_plan.json"
    definition = {"plan": plan, "config_sha256": {s["name"]: h for s, _, h in compiled}}
    previous = json.loads(frozen.read_text()) if frozen.exists() else None
    renderer = previous.get("renderer") if previous else None
    if launch_server or (renderer and stage in ("capture", "all")):
        from recorder.render_server import VISIBILITY

        renderer = {"mode": "capture", "sha256": hashlib.sha256(VISIBILITY.read_bytes()).hexdigest()}
    if renderer:
        definition["renderer"] = renderer
    if previous is not None and previous != definition:
        raise ValueError("Existing batch uses different inputs. Choose a new output directory")
    if not frozen.exists():
        atomic_json(frozen, definition)
    result_path = output / "batch_acceptance.json"
    if stage in ("all", "capture", "audit"):
        if stage in ("all", "audit"):
            atomic_json(result_path, {"status": "running", "segments": []})
        jobs = []
        with ThreadPoolExecutor(max_workers=1) as worker:
            for segment, source, digest in compiled:
                folder = output / segment["name"]
                folder.mkdir(exist_ok=True)
                probes = probe_groups(yaml.safe_load(source)) if plan.get("reappearance") else None
                if stage in ("capture", "all"):
                    print(f"Recording {folder.name}", flush=True)
                    run = capture(folder, source, digest, host, port, renderer, probes)
                else:
                    run = complete_run(folder, digest, renderer=renderer, probes=probes)
                    if run is None:
                        raise ValueError(f"No complete matching recording in {folder}")
                if stage in ("audit", "all"):
                    jobs.append(worker.submit(audit_and_save, run, segment, plan["duration_seconds"], digest, probes))
            if jobs:
                results = [j.result() for j in jobs]
                atomic_json(
                    result_path,
                    {
                        "status": "passed",
                        "segments": results,
                        "total_frames": sum(s["frames"] for s in results),
                    },
                )
    if stage in ("all", "reel"):
        from tools._batch_reel import render_reel

        result = json.loads(result_path.read_text())
        if (
            result["status"] != "passed"
            or {s["name"]: s["config_sha256"] for s in result["segments"]} != definition["config_sha256"]
        ):
            raise ValueError("A passing audit of this exact batch is required")
        render_reel(output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--stage", choices=["all", "capture", "audit", "reel"], default="all")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--launch-server", action="store_true",
                        help="Start a dedicated corrected CARLA server for each segment and pin its configuration")
    parser.add_argument("--reappearance", action="store_true",
                        help="Use the controlled occlusion targets and all six visibility probes with corrected rendering")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            plan = yaml.safe_load(args.plan.read_bytes())
            frozen = output / "batch_plan.json"
            if args.reappearance or (frozen.is_file() and json.loads(frozen.read_text())["plan"].get("reappearance")):
                plan["reappearance"] = True
            execute(output, plan, args.stage, args.host, args.port, args.launch_server or plan.get("reappearance"))
        except Exception as exc:
            result_path = output / "batch_acceptance.json"
            if result_path.exists() and json.loads(result_path.read_text()).get("status") == "running":
                atomic_json(result_path, {"status": "failed", "error": str(exc)})
            raise


if __name__ == "__main__":
    main()
