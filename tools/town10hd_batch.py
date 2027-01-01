"""Collect, audit and edit a local multi-seed Town10HD batch."""

import argparse
import csv
import fcntl
import json
import math
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.capture import CaptureRequest, RecorderOptions
from config.config_manager import ConfigManager
from core.batch_plan import atomic_json
from core.frame_sources import file_sha256
from core.publication import PUBLICATION_NAME, read_publication
from core.verification.checks import check
from tools.quality.reappearance import audit_stream_clocks
from tools.quality.tables import xy_track
from tools.quality.town10hd import comparison_scene, ego_vehicle, probe_groups

DEFAULT_PLAN, QA = ROOT / "config/batches/town10hd.yaml", ROOT / "tools/occlusion_qa.py"


def compile_plan(plan):
    """Resolve the baseline rig and archive concrete recording configurations."""
    check(
        plan["profile"] == "pedestrian_occlusion"
        and type(plan["duration_seconds"]) is int
        and plan["duration_seconds"] >= 120,
        "The 20 Hz pedestrian_occlusion batch requires at least 120 seconds per segment",
    )
    plans = plan["segments"]
    for key in ("name", "seed", "destination_xyz", "checkpoint_xy_m"):
        check(
            len(plans) >= 3 and len({json.dumps(p[key]) for p in plans}) == len(plans),
            f"Expected at least three distinct segment values for {key}",
        )
    result, manager = [], ConfigManager()
    for segment in plans:
        check(re.fullmatch(r"[a-z][a-z0-9_]*", segment["name"]), "Invalid segment name")
        goal, checkpoint = segment["destination_xyz"], segment["checkpoint_xy_m"]
        check(
            len(goal) == 3
            and len(checkpoint) == 2
            and all(map(math.isfinite, [*goal, *checkpoint])),
            "Expected finite destination XYZ and checkpoint XY",
        )
        config = (
            comparison_scene()
            if plan.get("reappearance")
            else manager.load_config(ROOT / "config/profiles/pedestrian_occlusion.yaml")
        )
        config["recording"].update(
            seed=segment["seed"], frame_total=20 * plan["duration_seconds"]
        )
        config["pedestrians"]["seed"] = segment["seed"]
        ego = ego_vehicle(config)
        start = ego["spawn_point"]
        speed = ego["route"]["speed_kmh"] if "route" in ego else ego.pop("tm_speed_kmh")
        waypoints = [
            dict(x=start["x"], y=-start["y"], z=start["z"]),
            dict(x=checkpoint[0], y=-checkpoint[1], z=0.6),
            dict(zip("xyz", goal, strict=True)),
        ]
        ego["route"] = dict(mode="strict", speed_kmh=speed, waypoints=waypoints)
        request = CaptureRequest.from_mapping(config)
        result.append((segment, request.source_bytes, request.sha256))
    return result


def complete_run(folder, digest, *, skip_rejected=False, renderer=None, probes=None):
    manifests = folder.glob("record_*/dataset_info.json")
    for manifest in sorted(manifests, key=lambda p: p.stat().st_mtime_ns, reverse=True):
        data, root = json.loads(manifest.read_text()), manifest.parent
        validation = root / "batch_validation.json"
        if skip_rejected and validation.exists():
            if json.loads(validation.read_text())["status"] == "failed":
                continue
        if data["status"] != "complete" or data["config_sha256"] != digest:
            continue
        if probes and data.get("visibility_probes") != probes:
            continue
        if renderer:
            if any(data.get("renderer", {}).get(k) != v for k, v in renderer.items()):
                continue
            check(
                file_sha256(root / "Engine.ini") == renderer["sha256"],
                f"Archived renderer configuration changed in {root}",
            )
        check(
            file_sha256(root / "capture.yaml") == digest,
            f"Archived capture configuration changed in {root}",
        )
        return root


def _run_logged(command, log, mode, **options):
    with log.open(mode) as stream:
        return subprocess.run(
            command, stdout=stream, stderr=subprocess.STDOUT, **options
        )


def capture(folder, source, digest, host, port, renderer=None, probes=None):
    settings = dict(skip_rejected=True, renderer=renderer, probes=probes)
    if existing := complete_run(folder, digest, **settings):
        return existing
    config = folder / "input.yaml"
    config.write_bytes(source)
    log = folder / f"capture_{datetime.now(timezone.utc):%Y%m%d_%H%M%S_%f}.log"
    mode = renderer["mode"] if probes or renderer else None
    command = RecorderOptions(
        host=host, port=port, output_root=folder, launch_server=mode
    ).command(config)
    if probes:
        command[1:2] = [str(QA), "record"]
        for group in probes:
            command.extend(["--visibility-probes", *group])
    process = _run_logged(command, log, "xb")
    run = complete_run(folder, digest, **settings)
    if process.returncode or run is None:
        raise RuntimeError(f"Capture failed. See {log}")
    return run


def audit(run, segment, duration, digest, probes=None):
    log, expected = run.parent / "acceptance.log", 20 * duration
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OPENCV_FOR_THREADS_NUM="2")
    command = [sys.executable, str(QA), "audit", str(run)]
    command.extend(["--expected-frames", str(expected)])
    if not probes:
        command.append("--tracks-only")
    if _run_logged(command, log, "w", env=env).returncode:
        raise RuntimeError(f"Full recording audit failed. See {log}")
    name = segment["name"]
    visibility = {}
    if probes:
        metadata = json.loads((run / "dataset_info.json").read_text())
        check(
            metadata["visibility_probes"] == probes
            and metadata["renderer"]["mode"] == "capture",
            f"{name} has different capture settings or probe groups",
        )
        verified = json.loads((run / "reappearance.json").read_text())
        check(
            verified["config_sha256"] == digest
            and verified["both_types"]
            and not verified["misses"],
            f"{name} failed the first-frame identity criteria",
        )
        total = expected * sum(len(group) - 1 for group in probes)
        check(
            sum(verified["geometry_counts"].values()) == total,
            f"{name} has incomplete per-view target evidence",
        )
        fields = ("binding_frames", "unbound_targets", "geometry_counts")
        visibility["instances"] = verified["instance_ids"]
        visibility.update((k, verified[k]) for k in fields)
        visibility["reappearances"] = [
            e for e in verified["events"] if e["complete_hidden_ticks"] >= 3
        ]
        visibility["renderer_sha256"] = metadata["renderer"]["sha256"]
    report = json.loads((run / "occlusion_acceptance.json").read_text())
    counts = {
        "sensor.camera.rt_lens": 6 * expected,
        "sensor.camera.instance_segmentation": 6 * expected,
        "sensor.lidar.hss_lidar": expected,
    }
    check(
        all(report["checks"].values())
        and report["config_sha256"] == digest
        and report["decoded"] == counts
        and report["samples"] == expected
        and not report["vehicles_m"]["ego_vehicle"] < 50,
        f"{name} failed batch sensor, duration or distance criteria",
    )
    with (run / "ego_vehicle/vehicle_status.csv").open(newline="") as stream:
        status = list(csv.DictReader(stream))
    dist = np.linalg.norm(xy_track(status) - segment["checkpoint_xy_m"], axis=1)
    near = int(np.argmin(dist))
    if dist[near] > 10:
        raise ValueError(f"{name} missed route checkpoint by {dist[near]:.1f} m")
    stream_clocks = audit_stream_clocks(run)
    if probes:
        edges = report["rgb_boundary_alignment"]
        ids = report["instance_ids"]
        matching_edges = len(edges) == 6 and all(
            s["frames"] == expected and math.isfinite(s["median_px"])
            for s in edges.values()
        )
        check(
            matching_edges
            and all(visibility["instances"].get(k) == v for k, v in ids.items()),
            f"{name} failed the independent fisheye or pedestrian identity check",
        )
        visibility["rgb_boundary_alignment"] = edges
        visibility["max_vehicle_position_error_m"] = report[
            "max_vehicle_position_error_m"
        ]
    compact_tracks = {
        n: {k: v for k, v in t.items() if k != "views"}
        for n, t in report["tracks"].items()
    }
    return {
        **segment,
        "recording": f"{name}/{run.name}",
        "config_sha256": digest,
        "frames": expected,
        **{k: report[k] for k in ("first_frame", "last_frame", "max_clock_offset_s")},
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
        atomic_json(
            status, {"status": "failed", "error": str(exc), "config_sha256": digest}
        )
        raise
    atomic_json(status, {"status": "passed", "summary": summary})
    return summary


def execute(output, plan, stage, host, port, launch_server=False):
    compiled, frozen = compile_plan(plan), output / "batch_plan.json"
    definition = {"plan": plan, "config_sha256": {s["name"]: h for s, _, h in compiled}}
    previous = json.loads(frozen.read_text()) if frozen.exists() else None
    renderer = previous.get("renderer") if previous else None
    recording = stage in ("all", "capture")
    verifying = stage in ("all", "audit")
    if launch_server or (renderer and recording):
        from recorder.render_server import VISIBILITY

        renderer = {"mode": "capture", "sha256": file_sha256(VISIBILITY)}
    if renderer:
        definition["renderer"] = renderer
    check(
        previous in (None, definition),
        "Existing batch uses different inputs. Choose a new output directory",
    )
    if not frozen.exists():
        atomic_json(frozen, definition)
    result_path = output / PUBLICATION_NAME
    if recording or verifying:
        if verifying:
            atomic_json(result_path, {"status": "running", "segments": []})
        jobs = []
        with ThreadPoolExecutor(max_workers=1) as worker:
            for segment, source, digest in compiled:
                folder = output / segment["name"]
                folder.mkdir(exist_ok=True)
                probes = (
                    probe_groups(yaml.safe_load(source))
                    if plan.get("reappearance")
                    else None
                )
                if recording:
                    print(f"Recording {folder.name}", flush=True)
                    run = capture(folder, source, digest, host, port, renderer, probes)
                else:
                    run = complete_run(folder, digest, renderer=renderer, probes=probes)
                    if run is None:
                        raise ValueError(f"No complete matching recording in {folder}")
                if verifying:
                    # Audit the preceding recording while collecting the next one.
                    args = (run, segment, plan["duration_seconds"], digest, probes)
                    jobs.append(worker.submit(audit_and_save, *args))
            if jobs:
                results = [j.result() for j in jobs]
                total = sum(s["frames"] for s in results)
                report = dict(status="passed", segments=results, total_frames=total)
                atomic_json(result_path, report)
    if stage in ("all", "reel"):
        from tools._batch_reel import render_reel

        result = read_publication(output)
        check(
            result["status"] == "passed"
            and {s["name"]: s["config_sha256"] for s in result["segments"]}
            == definition["config_sha256"],
            "A passing audit of this exact batch is required",
        )
        render_reel(output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument(
        "--stage", choices=["all", "capture", "audit", "reel"], default="all"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument(
        "--launch-server",
        action="store_true",
        help="Start a dedicated corrected CARLA server for each segment and pin its configuration",
    )
    parser.add_argument(
        "--reappearance",
        action="store_true",
        help="Use the controlled occlusion targets and all six visibility probes with corrected rendering",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            plan = yaml.safe_load(args.plan.read_bytes())
            frozen = output / "batch_plan.json"
            if args.reappearance or (
                frozen.is_file()
                and json.loads(frozen.read_text())["plan"].get("reappearance")
            ):
                plan["reappearance"] = True
            launch = args.launch_server or plan.get("reappearance")
            execute(output, plan, args.stage, args.host, args.port, launch)
        except Exception as exc:
            result_path = output / PUBLICATION_NAME
            if (
                result_path.exists()
                and read_publication(output).get("status") == "running"
            ):
                atomic_json(result_path, {"status": "failed", "error": str(exc)})
            raise


if __name__ == "__main__":
    main()
