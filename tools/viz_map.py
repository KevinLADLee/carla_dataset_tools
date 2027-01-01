import argparse
import pickle
import sys
from pathlib import Path

import carla as carla

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import _map_view as maps


class Line:
    x, y = [], []


class MapVisualization:
    lateral_shift = staticmethod(maps.lateral_shift)

    def __init__(self, args):
        self.plt, self.carla_client, self.world, self.map = maps.map_context(args)
        self.fig, self.ax = self.plt.subplots()
        self.line_list = []

    def destroy(self):
        self.carla_client = self.world = self.map = None

    def draw_line(self, points: list):
        line = Line()
        line.x, line.y = maps.coordinates(points)
        self.line_list.append(line)
        self.ax.plot(line.x, line.y, color="darkslategrey", markersize=2)
        return True

    def draw_spawn_points(self):
        maps.spawn_labels(self.ax, self.map)

    def draw_roads(self):
        for points in maps.road_edges(self.map, self.lateral_shift):
            self.draw_line(points=points)


def main():
    argparser = argparse.ArgumentParser(description=__doc__)
    maps.server_arguments(argparser)
    argparser.add_argument(
        "-m",
        "--map",
        help="Load this map on a dedicated server. Omit to view the current map.",
    )
    args = argparser.parse_args()
    try:
        viz = MapVisualization(args)
    except ModuleNotFoundError as e:
        maps.plot_error(argparser, e, "Map visualization")
    viz.draw_roads()
    viz.draw_spawn_points()
    viz.destroy()
    viz.plt.axis("equal")
    Path("/tmp/map_info.pkl").write_bytes(pickle.dumps(viz.line_list))
    viz.plt.show()


if __name__ == "__main__":
    main()
