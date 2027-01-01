import csv
from pathlib import Path

import carla

_TIMES = ("red_time", "green_time", "yellow_time")


class TrafficLights:
    def __init__(self, world, spec):
        self.world, self.record_states = world, spec.get("record_states", False)
        lights = (a for a in world.get_actors() if isinstance(a, carla.TrafficLight))
        self.lights = sorted(lights, key=lambda light: light.id)
        if "red_time" in spec:
            for light in self.lights:
                for key in _TIMES:
                    getattr(light, f"set_{key}")(spec[key])

    def begin(self, directory, cleanup):
        """Read actual timings after warm-up, once the world has applied the settings."""
        if not self.record_states:
            return None
        if not self.lights:
            raise RuntimeError(
                "traffic_lights.record_states requested but the map has no traffic lights"
            )
        actors = {
            str(light.id): {
                key: getattr(light, f"get_{key}")() for key in ("opendrive_id", *_TIMES)
            }
            for light in self.lights
        }
        path = Path(directory) / "traffic_light_states.csv"
        self.writer = csv.writer(
            cleanup.enter_context(path.open("x", newline="", buffering=1))
        )
        self.writer.writerow(("frame", "timestamp", "actor_id", "state"))
        return {"file": path.name, "actors": actors}

    def observe(self, snapshot):
        if not self.record_states:
            return
        # Reject competing ticks before writing the live state.
        clock = snapshot.frame, snapshot.timestamp.elapsed_seconds
        rows = [(*clock, light.id, str(light.get_state())) for light in self.lights]
        current = self.world.get_snapshot()
        if current.id != snapshot.id or current.frame != snapshot.frame:
            raise RuntimeError(
                f"World changed while sampling traffic lights at frame {snapshot.frame}"
            )
        self.writer.writerows(rows)
