"""Run two three-frame recordings on a dedicated local CARLA 1.0 server."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import carla
import cv2
import numpy as np
from plyfile import PlyData
import yaml


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "raw_data"


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def verify_recording(directory, config):
    metadata = json.loads((directory / "dataset_info.json").read_text())
    assert metadata["map"] == config["recording"]["map"] and metadata["total_frames"] == 3, metadata
    vehicle = config["actors"][0]
    vehicle_name = vehicle["name"]
    assert metadata["actors"][vehicle_name]["type"] == vehicle["type"], metadata["actors"]
    master = read_rows(directory / "master_index.csv")
    frames = [int(row["frame"]) for row in master]
    assert len(frames) == 3 and frames == list(range(frames[0], frames[0] + 3)), frames
    times = [float(row["timestamp"]) for row in master]
    np.testing.assert_allclose(
        np.diff(times), config["world_settings"]["fixed_delta_seconds"], atol=1e-6
    )

    ego = directory / vehicle_name
    vehicle_metadata = json.loads((ego / "vehicle_metadata.json").read_text())
    assert vehicle_metadata["vehicle_name"] == vehicle_name and vehicle_metadata["carla_actor_id"] > 0
    sensor_index = read_rows(ego / "sensor_index.csv")
    vehicle_status = read_rows(ego / "vehicle_status.csv")
    streams = {"sensor index": sensor_index, "vehicle status": vehicle_status}
    sensors = {sensor["name"]: sensor for sensor in vehicle["sensors"]}
    for sensor_name, sensor in sensors.items():
        is_camera = sensor["type"].startswith("sensor.camera.")
        extension = ".png" if is_camera else ".ply"
        entry = metadata["sensors"][sensor_name]
        assert entry["parent"] == vehicle_name and entry["type"] == sensor["type"], entry
        sensor_dir = ego / sensor_name
        sensor_metadata = json.loads((sensor_dir / "sensor_metadata.json").read_text())
        assert sensor_metadata["sensor_id"] == sensor_name and sensor_metadata["parent_actor"] == vehicle_name
        poses = read_rows(sensor_dir / "poses.csv")
        streams[sensor_name] = poses
        for pose in poses:
            for field in ("x", "y", "z", "roll", "pitch", "yaw"):
                assert math.isfinite(float(pose[field])), (sensor_dir, pose)
        files = {file.name for file in sensor_dir.glob(f"*{extension}")}
        assert files == {row[f"{sensor_name}_file"] for row in sensor_index}, (sensor_dir, files)
        for row in sensor_index:
            file = sensor_dir / row[f"{sensor_name}_file"]
            assert file.parent == sensor_dir and int(file.stem) == int(row["frame"]), file
            if is_camera:
                pixels = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
                expected_shape = (sensor["image_size_y"], sensor["image_size_x"], 4)
                assert pixels is not None and pixels.shape == expected_shape, file
                assert pixels.dtype == np.uint8 and np.ptp(pixels[:, :, :3]) > 0, file
            else:
                points = PlyData.read(str(file))["vertex"].data
                assert len(points) == int(row[f"{sensor_name}_points_count"]) > 0, file
                for field in ("x", "y", "z", "intensity"):
                    assert np.isfinite(points[field]).all(), (file, field)
    for name, rows in streams.items():
        assert [int(row["frame"]) for row in rows] == frames, name
        np.testing.assert_allclose(
            [float(row["timestamp"]) for row in rows], times, rtol=0, atol=1e-6, err_msg=name
        )
    assert all(row[f"has_{vehicle_name}"] == "True" for row in master), master
    controls = [(row["throttle"], row["brake"]) for row in vehicle_status]
    return frames, controls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=2000, help="RPC port of the dedicated simulator")
    args = parser.parse_args()
    client = carla.Client("127.0.0.1", args.port)
    client.set_timeout(30)
    versions = (client.get_client_version(), client.get_server_version())
    assert all(v.split("-")[0] == "1.0" for v in versions), versions

    config = yaml.safe_load((ROOT / "config/profiles/simple.yaml").read_text())
    config["recording"].update(frame_total=3, frame_step=1)
    config["other_vehicles"] = {"count": 0, "spawn_points": []}
    results = []
    with TemporaryDirectory() as temp:
        path = Path(temp) / "simple-3.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        for run in (1, 2):
            existing = set(OUTPUT.glob("record_*"))
            log = Path(temp) / f"run-{run}.log"
            subprocess.run(
                [sys.executable, "data_recorder.py", "--port", str(args.port),
                 "--config", str(path), "--log-file", str(log)],
                cwd=ROOT, env={k: v for k, v in os.environ.items() if k != "CARLA_MAP"},
                check=True, timeout=180,
            )
            created = set(OUTPUT.glob("record_*")) - existing
            assert len(created) == 1, f"Run {run} created {len(created)} recording directories"
            directory = created.pop()
            frames, controls = verify_recording(directory, config)
            assert "Enabled autopilot for 1/1 vehicles" in log.read_text(), "SetAutopilot batch failed"
            world = client.get_world()
            assert not world.get_settings().synchronous_mode, "World left in synchronous mode"
            frame = world.get_snapshot().frame
            assert world.wait_for_tick(10).frame > frame, "World stopped advancing"
            results.append((directory, frames, controls))
    print(f"Both recordings passed on CARLA {versions[1]}. The server advanced after each exit.")
    for directory, frames, controls in results:
        print(f"{directory}: verified frames {frames}, throttle/brake {controls}", flush=True)


if __name__ == "__main__":
    main()
