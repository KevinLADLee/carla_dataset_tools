"""Record or recheck CARLA 1.0 optical flow against independently tracked RGB road features."""
import argparse
import csv
import json
from pathlib import Path
import sys

import carla
import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.config_manager import ConfigManager
from core.optical_flow import pixel_displacements
from core.recording_index import LabelFrames, indexed_file
from data_recorder import DataRecorder
from tests.validate_sensor_recording import check, validate_recording


# Town02_Opt spawn 25, looking straight down at a paved area with a lane marking.
RIG = 'flow_reference'
ORIGIN = (84.41002, 109.3, 6.0)
WIDTH, HEIGHT = 640, 480
ROI = (32, 32, 350, 448)  # Asphalt and road marking, away from the raised curb and pole.
PHASES = [('still', 0, 0)] * 4 + [('left', 0, .18)] * 4 + [('right', 0, -.18)] * 4 + [
    ('down', .18, 0)] * 4 + [('up', -.18, 0)] * 4 + [('still', 0, 0)] * 3


def make_config():
    cameras = [dict(name=name, type=kind, image_size_x=WIDTH, image_size_y=HEIGHT, fov=90.0,
                    spawn_point={'pitch': 90.0}) for name, kind in (
                        ('rgb', 'sensor.camera.rgb'), ('flow', 'sensor.camera.optical_flow'))]
    return {
        'recording': {'map': 'Town02_Opt', 'weather': 'ClearNoon', 'frame_total': len(PHASES), 'frame_step': 1},
        'world_settings': {'synchronous_mode': True, 'fixed_delta_seconds': .05, 'substepping': True,
                           'max_substep_delta_time': .01, 'max_substeps': 10},
        'traffic_lights': {'red_time': 5.0, 'green_time': 5.0, 'yellow_time': 1.0},
        'actors': [{'type': 'infrastructure', 'name': RIG,
                    'spawn_point': dict(x=ORIGIN[0], y=-ORIGIN[1], z=ORIGIN[2]), 'sensors': cameras}],
        'other_vehicles': {'count': 0, 'spawn_points': []},
    }


class MotionFlowRecorder(DataRecorder):
    def setting_world_and_actors(self, config):
        super().setting_world_and_actors(config)
        cameras = [self.world.get_actors().filter(blueprint)[0] for blueprint in
                   ('sensor.camera.rgb', 'sensor.camera.optical_flow')]
        for _ in range(16):
            self.world.tick()
        self.actor_tree.clear_sensor_queues()
        phases = iter(PHASES)
        x, y, z = ORIGIN
        tick = self.actor_tree.tick_controller

        def move_cameras():
            nonlocal x, y
            tick()
            _, dx, dy = next(phases)
            x, y = x + dx, y + dy
            pose = carla.Transform(carla.Location(x, y, z), carla.Rotation(pitch=-90))
            commands = [carla.command.ApplyTransform(camera.id, pose) for camera in cameras]
            responses = self.carla_client.apply_batch_sync(commands, False)
            for response in responses:
                check(not response.error, f'Could not move both cameras in one tick: {response.error}')

        self.actor_tree.tick_controller = move_cameras


def correspondences(previous, current):
    """Track RGB-only corners both ways; reject occluded/unreliable tracks before reading any flow values."""
    x1, y1, x2, y2 = ROI
    mask = np.zeros_like(previous)
    mask[y1:y2, x1:x2] = 255
    corners = cv2.goodFeaturesToTrack(previous, 180, .008, 7, mask=mask)
    check(corners is not None, 'No road texture features in the RGB ROI')
    here, found, _ = cv2.calcOpticalFlowPyrLK(previous, current, corners, None)
    back, returned, _ = cv2.calcOpticalFlowPyrLK(current, previous, here, None)
    before, after = corners[:, 0], here[:, 0]
    valid = (found.ravel() == 1) & (returned.ravel() == 1)
    valid &= np.linalg.norm(back[:, 0] - before, axis=1) < .5
    valid &= (after[:, 0] >= x1) & (after[:, 0] < x2) & (after[:, 1] >= y1) & (after[:, 1] < y2)
    return before[valid], after[valid]


def verify(run):
    config = ConfigManager().load_config(run / 'capture.yaml')
    counts = validate_recording(run, config)
    reader = LabelFrames(run, RIG, ['rgb', 'flow'])
    check(len(reader.clock) == len(PHASES), 'Unexpected motion sequence length')
    x1, y1, x2, y2 = ROI
    measurements, tracks = [], []
    previous = None
    max_clock_error = 0.0
    for (frame, stamp), (phase, dx, dy) in zip(reader.clock.items(), PHASES):
        inputs = reader.read(frame)
        max_clock_error = max(max_clock_error, *(abs(float(p['timestamp']) - stamp) for p in inputs['poses'].values()))
        current = cv2.imread(str(inputs['files']['rgb']), cv2.IMREAD_GRAYSCALE)
        path = indexed_file(run / RIG / 'flow', reader.index[frame]['flow_raw_file'], frame, 'flow raw')
        raw = np.load(path, allow_pickle=False)
        check(raw.shape == (HEIGHT, WIDTH, 2) and current.shape == raw.shape[:2], f'{frame}: bad image dimensions')
        flow = pixel_displacements(raw)
        row = dict(frame=frame, timestamp=stamp, phase=phase)
        if phase == 'still':
            stationary = float(np.median(np.linalg.norm(flow[y1:y2, x1:x2], axis=2)))
            check(stationary < .5, f'{frame}: static flow {stationary} px')
            row['static_median_px'] = stationary
        if previous is not None:
            before, after = correspondences(previous, current)
            reference = after - before
            if phase != 'still':
                distance = np.linalg.norm(reference, axis=1)
                eligible = (distance >= 5) & (distance <= 20)
                before, after, reference = before[eligible], after[eligible], reference[eligible]
            check(len(after) >= 12, f'{frame}: only {len(after)} eligible RGB tracks')
            xs, ys = np.rint(after).astype(int).T
            estimate = flow[ys, xs]
            error = np.linalg.norm(estimate - reference, axis=1)
            median_epe = float(np.median(error))
            check(median_epe < 2, f'{frame}: endpoint error {median_epe} px')
            row.update(tracks=len(after), rgb_median_xy=np.median(reference, axis=0).tolist(),
                       flow_median_xy=np.median(estimate, axis=0).tolist(), median_epe_px=median_epe)
            if phase != 'still':
                direction = np.array([-dy, dx]) / .18
                check(np.median(reference @ direction) >= 5, f'{frame}: RGB motion contradicts commanded axis')
                swap = float(np.median(np.linalg.norm(estimate[:, ::-1] - reference, axis=1)))
                neg = float(np.median(np.linalg.norm(-estimate - reference, axis=1)))
                check(min(swap, neg) >= 2, f'{frame}: corrupted flow passed the endpoint threshold')
                row.update(swap_epe_px=swap, reversed_epe_px=neg)
            for a, b, e, err in zip(before, after, estimate, error):
                tracks.append([frame, phase, *a, *b, *e, err])
        measurements.append(row)
        previous = current
    report = dict(passed=True, run=run.name, observations=dict(counts), roi_xyxy=ROI, max_clock_error_seconds=max_clock_error,
                  frames=measurements)
    (run / 'motion_flow_acceptance.json').write_text(json.dumps(report, indent=2) + '\n')
    with (run / 'motion_flow_tracks.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 'phase', 'previous_x', 'previous_y', 'current_x', 'current_y', 'flow_dx', 'flow_dy',
                         'endpoint_error_px'])
        writer.writerows(tracks)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--output-root', type=Path, help='Parent directory for a new recording')
    mode.add_argument('--verify', type=Path, help='Verify an existing recording offline')
    parser.add_argument('--port', type=int, default=2000)
    parser.add_argument('--host', default='127.0.0.1')
    args = parser.parse_args()
    if args.verify:
        directory = args.verify.resolve()
    else:
        args.output_root = args.output_root.resolve()
        args.output_root.mkdir(parents=True, exist_ok=True)
        config = make_config()
        recorder = MotionFlowRecorder(args)
        recorder.start_record(config, source_bytes=yaml.safe_dump(config).encode(), config_source='file')
        directory = Path(recorder.base_save_dir)
    verify(directory)
    print(directory / 'motion_flow_acceptance.json')
