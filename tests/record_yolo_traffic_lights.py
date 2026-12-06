"""Record the two-light Town02_Opt fixture on a dedicated CARLA 1.0 server."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import tempfile

import carla
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.config_manager import ConfigManager
from data_recorder import DataRecorder
from tests.yolo_light_phases import FOUR_STATE_HOLD, FOUR_STATE_PHASES, FOUR_STATE_WEATHER, LIGHT_IDS


RIG = 'junction'
FRAMES_PER_PHASE = 40


def capture_config(four_state=None):
    cameras = [
        dict(name=name, type='sensor.camera.' + kind, image_size_x=2560, image_size_y=600,
             fov=51.0, spawn_point={'yaw': 93.0})
        for name, kind in [('rgb', 'rgb'), ('semantic', 'semantic_segmentation'), ('instance', 'instance_segmentation')]
    ]
    return {
        'recording': {'map': 'Town02_Opt', 'weather': four_state or 'ClearNight', 'frame_step': 1,
                      'frame_total': len(FOUR_STATE_PHASES) * FOUR_STATE_HOLD if four_state else 2 * FRAMES_PER_PHASE},
        'world_settings': {'synchronous_mode': True, 'fixed_delta_seconds': 0.05, 'substepping': True,
                           'max_substep_delta_time': 0.01, 'max_substeps': 10},
        'traffic_lights': {'red_time': 5.0, 'green_time': 5.0, 'yellow_time': 1.0},
        'actors': [{'name': RIG, 'type': 'infrastructure', 'spawn_point': {'x': 22.3613, 'y': -219.10566, 'z': 2.72},
                    'sensors': cameras}],
        'other_vehicles': {'count': 0, 'spawn_points': []},
    }


class TrafficLightRecording(DataRecorder):
    def __init__(self, args):
        super().__init__(args)
        self.four_state = getattr(args, 'four_state', None)

    def setting_world_and_actors(self, config):
        super().setting_world_and_actors(config)
        actors = [self.world.get_traffic_light_from_opendrive_id(key) for key in LIGHT_IDS]
        if not all(actors):
            raise RuntimeError(f'Town02_Opt must contain OpenDRIVE lights {LIGHT_IDS}')
        self.world.freeze_all_traffic_lights(True)
        self._cleanup.callback(self.world.freeze_all_traffic_lights, False)
        phases = FOUR_STATE_PHASES if self.four_state else (('Red', 'Green'), ('Green', 'Red'))
        hold = FOUR_STATE_HOLD if self.four_state else FRAMES_PER_PHASE
        if self.four_state:
            altitude = self.world.get_weather().sun_altitude_angle
            path = Path(self.base_save_dir) / 'light_scene.json'
            path.write_text(json.dumps({'weather': self.four_state, 'sun_altitude_angle': altitude}, indent=2) + '\n')
        for actor, state in zip(actors, phases[0]):
            actor.set_state(carla.TrafficLightState.names[state])
        for _ in range(15):
            self.world.tick()
        self.actor_tree.clear_sensor_queues()

        camera, = self.world.get_actors().filter('sensor.camera.rgb')
        view = np.asarray(camera.get_transform().get_inverse_matrix())
        width = int(camera.attributes['image_size_x'])
        height = int(camera.attributes['image_size_y'])
        focal = width / (2 * math.tan(math.radians(float(camera.attributes['fov'])) / 2))
        centers = []
        for actor in actors:
            box, = actor.get_light_boxes()
            pos = box.location
            depth, right, up, _ = view @ [pos.x, pos.y, pos.z, 1]
            if depth <= 0:
                raise RuntimeError(f'Traffic light {actor.id} is behind the camera')
            centers.append((width / 2 + focal * right / depth, height / 2 - focal * up / depth))

        state_file = self._cleanup.enter_context((Path(self.base_save_dir) / 'light_states.csv').open('w', newline=''))
        writer = csv.writer(state_file)
        writer.writerow(['frame', 'timestamp', 'actor_id', 'opendrive_id', 'state', 'center_u', 'center_v'])
        controller = self.actor_tree.tick_controller
        save = self.actor_tree.tick_data_saving
        recorded = 0

        def before_tick():
            controller()
            if recorded and recorded % hold == 0:
                phase = recorded // hold
                for actor, old, new in zip(actors, phases[phase - 1], phases[phase]):
                    if old != new:
                        actor.set_state(carla.TrafficLightState.names[new])

        def save_frame(frame, timestamp):
            nonlocal recorded
            result = save(frame, timestamp)
            for actor, (u, v) in zip(actors, centers):
                writer.writerow([frame, timestamp, actor.id, actor.get_opendrive_id(), str(actor.get_state()), u, v])
            recorded += 1
            return result

        self.actor_tree.tick_controller = before_tick
        self.actor_tree.tick_data_saving = save_frame


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=2000)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--four-state', choices=FOUR_STATE_WEATHER, metavar='WEATHER',
                        help='Record staggered Red/Yellow/Off/Green phases in ClearNoon or ClearNight')
    args = parser.parse_args()
    args.output_root = args.output_root.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    source = yaml.safe_dump(capture_config(args.four_state), sort_keys=False).encode()
    with tempfile.TemporaryDirectory() as tmp:
        cfg = Path(tmp) / 'capture.yaml'
        cfg.write_bytes(source)
        normalized = ConfigManager().load_config(cfg)
    recorder = TrafficLightRecording(args)
    recorder.start_record(normalized, source_bytes=source, config_source='file')
    print(recorder.base_save_dir)
