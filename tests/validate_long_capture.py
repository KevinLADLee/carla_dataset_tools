"""Stream the S1 RGB / LiDAR workload through the production reader and the format checks."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.recording_reader import RecordingReader
from tests.sensor_acceptance_cameras import validate_camera
from tests.sensor_acceptance_nonvisual import validate_nonvisual
from tests.validate_pedestrian_recording import pose
from tests.validate_sensor_recording import check


ACTOR = 'ego_vehicle'
STREAMS = {'rgb_front': 'sensor.camera.rgb', 'lidar': 'sensor.lidar.ray_cast'}


def check_turn(run, start):
    """Exercise exact frame lookup and an inclusive time window across three segments."""
    stop = start + 599
    first = run.read(start, ACTOR, [], world=False)
    last = run.read(stop, ACTOR, [], world=False)
    rows = list(run.frames(ACTOR, start_time=first.timestamp, end_time=last.timestamp, world=False))
    check([item.frame for item in rows] == list(range(start, stop + 1)), 'Incorrect 30 s time window')
    yaw = np.unwrap([float(item.vehicle_status['yaw']) for item in rows], period=360)
    steering = max(abs(float(item.vehicle_status['steer'])) for item in rows)
    check(np.ptp(yaw) > 30 and steering > .1, 'Expected a driven turn in this window')
    return dict(first=start, last=stop, groups=len(rows), heading_span_deg=float(np.ptp(yaw)),
                peak_absolute_steer=steering)


def analyze(run):
    check(run.sensors[ACTOR] == STREAMS and run.step == 1 and run.interval == .05,
          'Expected a synchronized RGB / LiDAR recording at 20 Hz')
    meta = run.manifest
    state = meta['index_checkpoint']
    check(0 < state['peak_buffered_frames'] <= state['segment_frames'], 'Unbounded index buffer')
    for name in STREAMS:
        check(0 < meta['sensor_queue_peaks'][f'{ACTOR}/{name}'] <= 8, f'{name}: queue depth outside bounds')
    ego_id = run.actor_metadata(ACTOR)['carla_actor_id']
    mounts = {name: pose(run.calibration(ACTOR, name)['transform']['relative_to_parent']) for name in STREAMS}
    rig = run.root / ACTOR
    peak_clock = peak_world = peak_position = peak_rotation = peak_step = 0.
    distance = 0.
    points = groups = 0
    previous = None
    with (rig / 'sensor_index.csv').open('rb') as stream:
        index = csv.DictReader(line.decode() for line in stream)
        for group in run.frames(ACTOR):
            frame, stamp = group.frame, group.timestamp
            row = next(index)
            check(int(row['frame']) == frame, f'Sensor index mismatch at {frame}')
            ego = [o for o in group.objects if o.carla_id == ego_id and o.label_type == 'vehicle']
            check(len(ego) == 1, f'Missing or ambiguous ego ID at {frame}')
            rotation, location = pose(group.vehicle_status)
            if previous is not None:
                distance += float(np.linalg.norm(location[:2] - previous[:2]))
                peak_step = max(peak_step, abs(stamp - last_time - run.interval))
            previous, last_time = location, stamp
            err = float(np.linalg.norm(location - ego[0].transform.location.get_vector().ravel()))
            check(err < .001, f'World and vehicle positions differ at {frame}: {err} m')
            peak_world = max(peak_world, err)
            for name, kind in STREAMS.items():
                observation = group.observations[name]
                peak_clock = max(peak_clock, abs(float(observation.pose['timestamp']) - stamp))
                sensor_rotation, sensor_location = pose(observation.pose)
                axes, offset = mounts[name]
                pos_error = float(np.linalg.norm(sensor_location - location - rotation @ offset))
                rot_error = float(np.max(np.abs(sensor_rotation - rotation @ axes)))
                check(pos_error < .001 and rot_error < 1e-4,
                      f'{name} mount at {frame}: {pos_error} m, rotation element error {rot_error}')
                peak_position = max(peak_position, pos_error)
                peak_rotation = max(peak_rotation, rot_error)
                validate = validate_camera if kind == 'sensor.camera.rgb' else validate_nonvisual
                try:
                    validate(kind, rig / name, row, name)
                except Exception as exc:
                    raise ValueError(f'{ACTOR}/{name} at {frame}: {exc}') from exc
            count = int(row['lidar_points_count'])
            check(count > 0, f'No LiDAR points at {frame}')
            points += count
            groups += 1
    check(groups == run.count and groups > 0, 'Incomplete stream')
    return dict(groups=groups, observations=2 * groups, ego_id=ego_id, first=run.first_frame, last=run.last_frame,
                duration_s=groups * run.interval, timestamp_span_s=meta['duration_seconds'],
                max_step_error_s=peak_step, max_sensor_clock_error_s=peak_clock,
                max_ego_world_error_m=peak_world, max_mount_position_error_m=peak_position,
                max_mount_rotation_element_error=peak_rotation, lidar_points=points, distance_m=distance,
                segments=state['segments'], peak_buffered_frames=state['peak_buffered_frames'],
                sensor_queue_peaks=meta['sensor_queue_peaks'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--turn-offset', type=int, default=600, help='First zero-based frame of a 600-frame turn')
    args = parser.parse_args()
    run = RecordingReader(args.recording)
    check(run.count == 72000, 'Expected 72,000 complete frames')
    check(run.manifest['index_checkpoint']['segment_frames'] == 200, 'Expected 200 frames per segment')
    result = analyze(run)
    check(math.isclose(result['timestamp_span_s'], 3599.95, abs_tol=.001), 'Unexpected timestamp span')
    result['turn'] = check_turn(run, run.first_frame + args.turn_offset)
    print(json.dumps(dict(status='passed', recording=str(run.root), **result), indent=2))


if __name__ == '__main__':
    main()
