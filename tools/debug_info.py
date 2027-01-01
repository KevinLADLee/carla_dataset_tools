#!/usr/bin/python3
import argparse
import sys
import time
from pathlib import Path

import carla

sys.path.append(Path(__file__).parent.parent.as_posix())
from recorder.carla_transform import carla_transform_to_transform


def show_spawn_points(world: carla.World, debug_helper: carla.DebugHelper):
    def mark(location, label, size, rotation, **style):
        debug_helper.draw_string(
            carla.Location(location.x, location.y + 1.0, location.z + 1.0),
            label,
            **style,
        )
        debug_helper.draw_box(
            carla.BoundingBox(location, carla.Vector3D(size, size, 0.1)),
            rotation=rotation,
            **style,
        )

    for i, point in enumerate(world.get_map().get_spawn_points()):
        mark(point.location, f"SpawnPoint-{i}", 0.1, carla.Rotation())
    for actor in world.get_actors():
        if actor.type_id == "traffic.traffic_light":
            mark(
                actor.get_location(),
                f"TrafficLight-{actor.id}",
                0.5,
                actor.get_transform().rotation,
                color=carla.Color(0, 255, 0),
            )


def main():
    parser = argparse.ArgumentParser(
        description="Show spawn points and print the spectator pose."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("-p", "--port", type=int, default=2000)
    args = parser.parse_args()
    carla_client = carla.Client(args.host, args.port)
    carla_client.set_timeout(2.0)
    carla_world = carla_client.get_world()
    spectator = carla_world.get_spectator()
    show_spawn_points(carla_world, carla_world.debug)
    try:
        while True:
            print(carla_transform_to_transform(spectator.get_transform()))
            time.sleep(0.1)
    except KeyboardInterrupt:
        # This observer does not own the world or any of its actors.
        return


if __name__ == "__main__":
    main()
