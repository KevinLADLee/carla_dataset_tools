"""Use CARLA's junction cycles and optionally record each light on sampled ticks."""
import csv
from pathlib import Path

import carla


class TrafficLights:
    def __init__(self, world, spec):
        self.world = world
        self.record_states = spec.get('record_states', False)
        self.lights = sorted((actor for actor in world.get_actors() if isinstance(actor, carla.TrafficLight)),
                             key=lambda actor: actor.id)
        if 'red_time' in spec:
            for light in self.lights:
                light.set_red_time(spec['red_time'])
                light.set_green_time(spec['green_time'])
                light.set_yellow_time(spec['yellow_time'])

    def begin(self, directory, cleanup):
        """Read actual timings after warm-up, once the world has applied the settings."""
        if not self.record_states:
            return None
        if not self.lights:
            raise RuntimeError('traffic_lights.record_states requested but the map has no traffic lights')
        actors = {
            str(light.id): dict(opendrive_id=light.get_opendrive_id(), red_time=light.get_red_time(),
                                green_time=light.get_green_time(), yellow_time=light.get_yellow_time())
            for light in self.lights
        }
        path = Path(directory) / 'traffic_light_states.csv'
        stream = cleanup.enter_context(path.open('x', newline='', buffering=1))
        self.writer = csv.writer(stream)
        self.writer.writerow(('frame', 'timestamp', 'actor_id', 'state'))
        return {'file': path.name, 'actors': actors}

    def observe(self, snapshot):
        if not self.record_states:
            return
        # get_state() reads the latest episode state. Reject a competing tick
        # before writing any of this frame's rows.
        rows = [(snapshot.frame, snapshot.timestamp.elapsed_seconds, light.id, str(light.get_state()))
                for light in self.lights]
        current = self.world.get_snapshot()
        if current.id != snapshot.id or current.frame != snapshot.frame:
            raise RuntimeError(f'World changed while sampling traffic lights at frame {snapshot.frame}')
        self.writer.writerows(rows)
