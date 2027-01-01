import argparse
import sys
from pathlib import Path

import carla
import open3d as o3d

sys.path.append(str(Path(__file__).resolve().parents[1]))
from recorder.carla_transform import carla_bbox_to_bbox
from tools._map_view import server_arguments


def main():
    argparser = argparse.ArgumentParser(description=__doc__)
    server_arguments(argparser)
    argparser.add_argument(
        "-m", "--map", default="Town02_Opt", help="Load a new map to visualize"
    )
    args = argparser.parse_args()
    client = carla.Client(args.host, args.port, worker_threads=1)
    client.set_timeout(10.0)
    client.load_world(args.map)
    boxes = client.get_world().get_level_bbs(carla.CityObjectLabel.Buildings)
    o3d.visualization.draw_geometries(
        [carla_bbox_to_bbox(box).to_open3d(color=[0.7, 0.5, 0.5]) for box in boxes]
    )


if __name__ == "__main__":
    main()
