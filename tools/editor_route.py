#!/usr/bin/env python3
"""Click on a CARLA map to edit a route, then save it as YAML and pickle."""

import pickle
import sys
from itertools import pairwise
from pathlib import Path

import carla
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))
from tools import _map_view as maps
from tools._view_cli import example_parser, trace_error


class RouteEditor:
    _lateral_shift = staticmethod(maps.lateral_shift)

    def __init__(self, args):
        from recorder.agents.navigation.global_route_planner import GlobalRoutePlanner

        self.args = args
        context = maps.map_context(args, editing=True)
        self.plt, self.carla_client, self.world, self.map = context
        self.map_name = self.map.name.split("/")[-1]
        print("Initializing route planner...")
        self.grp = GlobalRoutePlanner(self.map, 2.0)
        print("Route planner ready!")
        self.waypoints, self.waypoint_circles = [], []
        self.route_lines, self.topology_lines = [], []
        self.selected_waypoint = None
        self.is_loop = False
        self.fig, self.ax = self.plt.subplots(figsize=(14, 12), dpi=150)
        self.fig.canvas.manager.set_window_title(f"Route Editor - {self.map_name}")
        self.ax.grid(True, alpha=0.2, linestyle="--", linewidth=0.5)
        self._draw_roads()
        self._draw_spawn_points()
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self._show_instructions()

    def _show_instructions(self):
        instructions = """Route Editor Controls:
- Left Click: Add waypoint (allows repeats)
- Right Click on circle: Delete waypoint
- Ctrl+Z: Undo last waypoint
- Enter: Save and exit
- Escape: Cancel and exit

Green: Road topology path
Blue dashed: Direct waypoint links
Loop auto-detected if first & last are close"""
        self._note(0.02, 0.98, instructions, "wheat", 0.9, fontsize=9, va="top")

    def _note(self, x, y, text, color, alpha, **style):
        box = dict(boxstyle="round", facecolor=color, alpha=alpha)
        return self.ax.text(x, y, text, transform=self.ax.transAxes, bbox=box, **style)

    def _draw_roads(self):
        print("Drawing road network...")
        for points in maps.road_edges(self.map, self._lateral_shift):
            self.ax.plot(
                *maps.coordinates(points), color="darkslategrey", linewidth=1, alpha=0.5
            )

    def _draw_spawn_points(self):
        maps.spawn_labels(self.ax, self.map, alpha=0.7)

    def _add_waypoint(self, x, y):
        """Add a new waypoint at the clicked position (allows duplicates)"""
        waypoint = self.map.get_waypoint(
            carla.Location(x=x, y=-y, z=0.0), project_to_road=True
        )
        if not waypoint:
            return
        point = waypoint.transform.location
        self.waypoints.append(dict(x=point.x, y=point.y, z=point.z))
        style = dict(color="red", linewidth=2, alpha=0.7, zorder=10, picker=True)
        circle = self.plt.Circle((point.x, -point.y), 3.0, fill=True, **style)
        self.ax.add_patch(circle)
        self.waypoint_circles.append(circle)
        self._refresh(f"Added waypoint {len(self.waypoints)}", self.waypoints[-1])
        if self._is_loop_route():
            print("  → Loop detected: First and last waypoints are close!")

    def _remove_waypoint(self, index):
        if 0 <= index < len(self.waypoints):
            removed = self.waypoints.pop(index)
            self.waypoint_circles.pop(index).remove()
            self._refresh("Removed waypoint", removed)

    def _refresh(self, action, point):
        self._update_route_lines()
        self.fig.canvas.draw_idle()
        print(f"{action}: ({point['x']:.2f}, {point['y']:.2f}, {point['z']:.2f})")

    def _is_loop_route(self, tolerance=5.0):
        if len(self.waypoints) < 3:
            return False
        first, last = self.waypoints[0], self.waypoints[-1]
        return np.sqrt(sum((first[k] - last[k]) ** 2 for k in "xyz")) <= tolerance

    def _update_route_lines(self):
        for lines in (self.route_lines, self.topology_lines):
            for line in lines:
                line.remove()
            lines.clear()
        if len(self.waypoints) < 2:
            return
        self.is_loop = self._is_loop_route()
        suffix = " [LOOP DETECTED]" if self.is_loop else ""
        self.fig.canvas.manager.set_window_title(
            f"Route Editor - {self.map_name}{suffix}"
        )
        points = list(self.waypoints)
        if self.is_loop:
            points.append(points[0])
        segments = len(points) - 1
        print(f"Computing road topology for {segments} segments...")
        locations = (carla.Location(*(float(p[k]) for k in "xyz")) for p in points)
        for i, (start_loc, end_loc) in enumerate(pairwise(locations), 1):
            try:
                if not (route := self.grp.trace_route(start_loc, end_loc)):
                    print(f"  Warning: No path found for segment {i}")
                    continue
                path = maps.coordinates(item[0].transform.location for item in route)
                label = "Road Path" if i == 1 else ""
                style = dict(linewidth=3, alpha=0.9, zorder=6, label=label)
                self.topology_lines.extend(self.ax.plot(*path, "lime", **style))
                print(f"  Segment {i}/{segments}: {len(route)} waypoints")
            except Exception as e:
                print(f"  Error computing segment {i}: {e}")
        x, y = zip(*((point["x"], -point["y"]) for point in points))
        style = dict(linewidth=1.5, alpha=0.5, zorder=5, marker="o", markersize=5)
        self.route_lines.extend(
            self.ax.plot(list(x), list(y), "b--", label="Waypoint Links", **style)
        )
        if self.topology_lines:
            handles, labels = self.ax.get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            self.ax.legend(
                by_label.values(), by_label.keys(), loc="upper right", fontsize=10
            )
        status = f"Waypoints: {len(self.waypoints)}"
        if self.is_loop:
            status += " (LOOP)"
        if hasattr(self, "status_text_obj"):
            self.status_text_obj.remove()
        style = dict(fontsize=11, weight="bold", ha="right", va="bottom")
        self.status_text_obj = self._note(0.98, 0.02, status, "lightblue", 0.8, **style)

    def _on_click(self, event):
        if event.inaxes != self.ax:
            return
        if event.button == 1:
            self._add_waypoint(event.xdata, event.ydata)
        elif event.button == 3:
            for i, circle in enumerate(self.waypoint_circles):
                if circle.contains(event)[0]:
                    return self._remove_waypoint(i)

    def _on_key(self, event):
        if event.key == "enter":
            self._save_and_exit()
        elif event.key == "escape":
            print("Cancelled. No route saved.")
            self.plt.close(self.fig)
        elif event.key in ("ctrl+z", "cmd+z") and self.waypoints:
            self._remove_waypoint(len(self.waypoints) - 1)
            print("Undo: Removed last waypoint")

    def _save_and_exit(self):
        if len(self.waypoints) < 2:
            print("Error: Route must have at least 2 waypoints!")
            return
        routes_dir = Path("routes")
        routes_dir.mkdir(exist_ok=True)
        name = self.args.name or f"{self.map_name}_route_01"
        yaml_path = routes_dir / f"{name}.yaml"
        pkl_path = routes_dir / f"{name}.pkl"
        metadata = dict(
            waypoint_count=len(self.waypoints),
            is_loop=self.is_loop,
            created_with="editor_route.py",
        )
        route_data = dict(
            map=self.map_name,
            waypoints=self.waypoints,
            mode="strict",
            loop=self.is_loop,
            metadata=metadata,
        )
        yaml_path.write_text(yaml.dump(route_data, sort_keys=False))
        print(f"\nRoute saved to: {yaml_path}")
        pkl_path.write_bytes(pickle.dumps(route_data))
        print(f"Route saved to: {pkl_path}")
        rule = "=" * 60
        print(
            f"\n{rule}\nYAML Configuration Snippet (copy to actors config):\n{rule}\nroute:\n  mode: strict"
        )
        if self.is_loop:
            print("  loop: true  # Closed loop route")
        print("  waypoints:")
        for wp in self.waypoints:
            print(f"    - {{x: {wp['x']:.2f}, y: {wp['y']:.2f}, z: {wp['z']:.2f}}}")
        print(
            f"\n# Or load from file:\n# route:\n#   from_file: {yaml_path.name}\n{rule}"
        )
        if self.is_loop:
            print(
                "\nNote: This is a LOOP route - vehicle will return to start and repeat."
            )
        self.plt.close(self.fig)

    def run(self):
        self.plt.axis("equal")
        self.plt.tight_layout()
        print(
            f"\nRoute editor ready for map: {self.map_name}\nClick on the map to add waypoints..."
        )
        self.plt.show()


def main():
    argparser = example_parser(
        "Interactive Route Editor for CARLA Dataset Tools",
        "python3 tools/editor_route.py",
        ("Create a route for Town02_Opt", "--map Town02_Opt --name my_route_01"),
        ("Edit route on current map", "--name test_route"),
        indent="    ",
    )
    maps.server_arguments(argparser)
    argparser.add_argument(
        "-m",
        "--map",
        help="CARLA map to use (e.g., Town02_Opt). If not specified, uses current map.",
    )
    argparser.add_argument(
        "-n", "--name", help="Name for the route file (default: <map>_route_01)"
    )
    args = argparser.parse_args()
    try:
        RouteEditor(args).run()
    except KeyboardInterrupt:
        print("\nCancelled by user.")
    except ModuleNotFoundError as e:
        maps.plot_error(argparser, e, "Route editing")
    except Exception as e:
        sys.exit(trace_error(f"\nError: {e}"))


if __name__ == "__main__":
    main()
