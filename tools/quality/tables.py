"""Check complete CSV tables against a capture's ordered master clock."""

import csv
import math

import numpy as np
from plyfile import PlyData

from core.verification.checks import check


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or ()
        check(len(header) == len(set(header)), f"{path}: duplicate CSV header fields")
        return list(reader)


def frame_keys(rows, path):
    frames, times = [], []
    for row in rows:
        frames.append(int(row["frame"]))
        times.append(float(row["timestamp"]))
    check(all(map(math.isfinite, times)), f"{path}: non-finite timestamp")
    return frames, times


def aligned_rows(path, frames, times):
    rows = csv_rows(path)
    actual_frames, actual_times = frame_keys(rows, path)
    check(
        frames == actual_frames,
        f"{path}: expected the same ordered frames as master_index.csv",
    )
    for frame, expected, actual in zip(frames, times, actual_times, strict=True):
        check(
            abs(actual - expected) <= 1e-6,
            f"{path}: frame {frame}, timestamp {actual} != {expected}",
        )
    return rows


def xyz_points(path):
    vertices = PlyData.read(path)["vertex"].data
    return np.column_stack([vertices[k] for k in "xyz"])


def xy_track(rows):
    return np.array([[float(row[k]) for k in "xy"] for row in rows])


def consecutive_20hz(frames, times):
    return np.all(np.diff(frames) == 1) and np.allclose(
        np.diff(times), 0.05, atol=1e-6, rtol=0
    )
