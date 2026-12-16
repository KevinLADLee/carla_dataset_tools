"""Explicit pedestrian crossings. All motion and observations use the recorder's tick."""
import csv
import math
from pathlib import Path

import carla

from core.transform import carla_transform_to_transform
from param import FRAME_TIMEOUT_SECONDS


def location(point):
    return carla.Location(x=point['x'], y=-point['y'], z=point['z'])


class Crossings:
    def __init__(self, world, spec, directory, cleanup, *, actor_cleanup=None):
        self.world = world
        self.map = world.get_map()
        self.spec = spec
        self.directory = Path(directory)
        self.cleanup = cleanup
        self.actor_cleanup = actor_cleanup if actor_cleanup is not None else cleanup
        self.walkers = []
        self.arrived = set()
        polygons = []
        polygon = []
        for point in self.map.get_crosswalks():
            xy = [point.x, -point.y]
            if polygon and math.dist(xy, polygon[0]) < .02:
                polygons.append(polygon)
                polygon = []
            else:
                polygon.append(xy)
        self.metadata = {'requested': len(spec['crossings']), 'actors': {}, 'map_crosswalks_xy': polygons,
                         'trajectory_file': 'pedestrian_tracks.csv'}

    def spawn(self):
        self.world.set_pedestrians_seed(self.spec['seed'])
        self.world.set_pedestrians_cross_factor(self.spec['cross_factor'])
        lib = self.world.get_blueprint_library()
        controller_bp = lib.find('controller.ai.walker')
        for crossing in self.spec['crossings']:
            name = crossing['name']
            try:
                bp = lib.find(crossing['blueprint'])
                walker = self.world.spawn_actor(bp, carla.Transform(location(crossing['start'])))
                self.actor_cleanup.callback(walker.destroy)
                controller = self.world.spawn_actor(controller_bp, carla.Transform(), attach_to=walker)
                self.actor_cleanup.callback(controller.destroy)
            except (RuntimeError, IndexError) as exc:
                raise RuntimeError(f'Failed to spawn pedestrian {name}: {exc}') from exc
            self.walkers.append((crossing, walker, controller))
            self.metadata['actors'][name] = {'actor_id': walker.id, 'controller_id': controller.id,
                                             'blueprint': walker.type_id}
        self.world.tick(seconds=FRAME_TIMEOUT_SECONDS)
        for crossing, walker, controller in self.walkers:
            controller.start()
            self.actor_cleanup.callback(controller.stop)
            controller.go_to_location(location(crossing['goal']))
            controller.set_max_speed(crossing['speed_mps'])
        stream = self.cleanup.enter_context((self.directory / self.metadata['trajectory_file']).open(
            'x', newline='', buffering=1))
        self.writer = csv.DictWriter(stream, fieldnames=('frame','timestamp','name','actor_id','x','y','z',
                                    'roll','pitch','yaw','driving_lane','arrived'))
        self.writer.writeheader()

    def observe(self, snapshot, save):
        for crossing, walker, controller in self.walkers:
            actor = snapshot.find(walker.id)
            if actor is None:
                raise RuntimeError(f'Pedestrian {walker.id} missing at frame {snapshot.frame}')
            transform = actor.get_transform()
            pose = carla_transform_to_transform(transform).to_dict()
            goal = crossing['goal']
            if walker.id not in self.arrived and math.hypot(pose['x']-goal['x'], pose['y']-goal['y']) <= .5:
                # The native controller chooses another random destination upon arrival.
                controller.set_max_speed(0.)
                self.arrived.add(walker.id)
            if save:
                lane = self.map.get_waypoint(transform.location, project_to_road=False, lane_type=carla.LaneType.Driving)
                self.writer.writerow(dict(frame=snapshot.frame, timestamp=snapshot.timestamp.elapsed_seconds,
                                          name=crossing['name'], actor_id=walker.id, **pose,
                                          driving_lane=int(lane is not None), arrived=int(walker.id in self.arrived)))
