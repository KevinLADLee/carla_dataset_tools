#!/usr/bin/python3
"""Visualize an actor hierarchy from configuration files using Graphviz."""

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.config_manager import ConfigManager, ConfigValidationError
from tools._view_cli import example_parser, trace_error


def check_graphviz():
    try:
        import graphviz  # noqa: F401 - verify that the optional dependency actually imports

        return True
    except ImportError:
        return False


class ActorTreeVisualizer:
    COLORS = {
        "world": "#87CEEB",
        "vehicle": "#90EE90",
        "infrastructure": "#FFB347",
        "camera": "#B0E0E6",
        "lidar": "#DDA0DD",
        "radar": "#FFD700",
        "other_sensor": "#D3D3D3",
        "other_vehicle": "#FFE4B5",
    }
    SENSOR_ICONS = {"camera": "📷", "lidar": "🚨", "radar": "📡", "other_sensor": "🔌"}
    SENSOR_PARAMS = {
        "camera": {"fov": "FOV: {}°"},
        "lidar": {
            "range": "range: {}m",
            "channels": "channels: {}",
            "points_per_second": "pps: {:,}",
            "rotation_frequency": "freq: {}Hz",
        },
        "radar": {
            "horizontal_fov": "H-FOV: {}°",
            "vertical_fov": "V-FOV: {}°",
            "range": "range: {}m",
        },
    }

    def __init__(self, config: dict[str, Any]):
        import graphviz

        self.config = config
        self.graphviz = graphviz
        self.node_id = 0
        self.graph = graphviz.Digraph(
            name="Actor_Tree",
            comment="CARLA Actor Tree Visualization",
            format="png",
            graph_attr=dict(
                rankdir="TB",
                splines="ortho",
                nodesep="0.5",
                ranksep="0.8",
                bgcolor="white",
                fontname="Arial",
                fontsize="12",
            ),
            node_attr=dict(
                shape="box",
                style="filled,rounded",
                fontname="Arial",
                fontsize="10",
                margin="0.2,0.1",
            ),
            edge_attr=dict(fontname="Arial", fontsize="9", color="#666666"),
        )

    def _node(self, lines, color, parent=None, **attrs):
        # Generate IDs independently of labels so duplicate names stay distinct.
        node_id = f"node_{self.node_id}"
        self.node_id += 1
        self.graph.node(node_id, r"\n".join(lines), fillcolor=color, **attrs)
        if parent is not None:
            self.graph.edge(parent, node_id)
        return node_id

    def _format_spawn_point(self, spawn_point: Any) -> str:
        if isinstance(spawn_point, int):
            return f"Spawn #{spawn_point}"
        if not isinstance(spawn_point, dict):
            return "Unknown"
        position = tuple(spawn_point.get(k, 0) for k in "xyz")
        rotation = tuple(spawn_point.get(k, 0) for k in ("roll", "pitch", "yaw"))
        triple = "({:.1f}, {:.1f}, {:.1f})"
        label = "pos: " + triple.format(*position)
        if any(x != 0 for x in rotation):
            label += r"\nrot: " + triple.format(*rotation)
        return label

    def _add_sensor(self, sensor, parent):
        sensor_type = sensor["type"]
        kind = next((k for k in self.SENSOR_PARAMS if k in sensor_type), "other_sensor")
        lines = [f"{self.SENSOR_ICONS[kind]} {sensor['name']}", f"type: {sensor_type}"]
        if kind == "camera" and "image_size_x" in sensor:
            height = sensor.get("image_size_y", 600)
            lines.append(f"resolution: {sensor['image_size_x']}x{height}")
        for key, template in self.SENSOR_PARAMS.get(kind, {}).items():
            if key in sensor:
                lines.append(template.format(sensor[key]))
        lines.append(self._format_spawn_point(sensor["spawn_point"]))
        self._node(lines, self.COLORS[kind], parent)

    def _create_summary_node(self):
        recording, actors = self.config["recording"], self.config["actors"]
        lines = ["=== Configuration Summary ===", f"Map: {recording['map']}"]
        if recording.get("weather"):
            lines.append(f"Weather: {recording['weather']}")
        lines += [
            f"Frames: {recording['frame_total']} (step: {recording['frame_step']})",
            f"Delta seconds: {self.config['world_settings']['fixed_delta_seconds']}s",
            "",
            f"Total Actors: {len(actors)}",
        ]
        for kind, title in (
            ("vehicle", "Vehicles"),
            ("infrastructure", "Infrastructure"),
        ):
            count = sum(a["type"].startswith(kind) for a in actors)
            lines.append(f"  {title}: {count}")
        total = sum(len(a.get("sensors", [])) for a in actors)
        lines.append(f"  Total Sensors: {total}")
        if "other_vehicles" in self.config:
            other = self.config["other_vehicles"]
            count = other.get("count", 0) + len(other.get("spawn_points", []))
            lines.append(f"  Background Vehicles: {count}")
        return self._node(lines, "#FFFACD", shape="note", style="filled", fontsize="11")

    def _add_actor(self, actor, world):
        name = actor["type"]
        if name.startswith("vehicle"):
            kind = "vehicle"
            title = f"🚗 {actor.get('name', name)}"
            route = actor.get("route", {})
        elif name.startswith("infrastructure"):
            kind = name = "infrastructure"
            title = f"🚨 {actor.get('name', 'Infrastructure')}"
            route = {}
        else:
            return
        lines = [title, f"type: {name}", self._format_spawn_point(actor["spawn_point"])]
        if "from_file" in route:
            lines.append(f"route: {route['from_file']}")
        elif "waypoints" in route:
            mode = route.get("mode", "strict")
            lines.append(f"route: {len(route['waypoints'])} waypoints ({mode})")
        parent = self._node(lines, self.COLORS[kind], world)
        for sensor in actor.get("sensors", []):
            self._add_sensor(sensor, parent)

    def _create_other_vehicles_node(self, parent_id: str):
        other = self.config.get("other_vehicles", {})
        count, spawns = other.get("count", 0), other.get("spawn_points", [])
        if count == 0 and not spawns:
            return
        lines = ["🚙 Background Vehicles"]
        if count > 0:
            lines.append(f"random: {count}")
        if spawns:
            lines += [
                f"fixed: {len(spawns)} positions",
                f"spawns: {spawns[:5]}{'...' if len(spawns) > 5 else ''}",
            ]
        self._node(lines, self.COLORS["other_vehicle"], parent_id)

    def build_tree(self):
        summary = self._create_summary_node()
        world = self._node(
            ["World", f"(Map: {self.config['recording']['map']})"],
            self.COLORS["world"],
            shape="ellipse",
            fontsize="12",
            style="filled",
        )
        self.graph.edge(summary, world, style="invis")
        for actor in self.config["actors"]:
            self._add_actor(actor, world)
        self._create_other_vehicles_node(world)

    def render(self, output_path: str, format: str = "png", view: bool = False):
        """Render the graph to output_path (without extension) and optionally open it."""
        self.graph.format = format
        try:
            return self.graph.render(output_path, cleanup=True, view=view)
        except Exception as e:
            raise RuntimeError(f"Failed to render graph: {e}")


def main():
    parser = example_parser(
        "Visualize CARLA actor tree from configuration file",
        "python3 tools/viz_actor_tree.py",
        ("Visualize default profile", "default"),
        ("Visualize with custom output", "simple --output my_tree --format svg"),
        ("Visualize and open automatically", "argoverse --view"),
        ("List available profiles", "--list"),
    )
    arg = parser.add_argument
    arg("config", nargs="?", help="Configuration file path or profile name")
    arg(
        "--output",
        "-o",
        default="actor_tree",
        help="Output file path (without extension, default: actor_tree)",
    )
    arg(
        "--format",
        "-f",
        choices=["png", "svg", "pdf"],
        default="png",
        help="Output format (default: png)",
    )
    arg(
        "--view",
        "-v",
        action="store_true",
        help="Open the visualization after generation",
    )
    arg("--list", action="store_true", help="List all available configuration profiles")
    args = parser.parse_args()
    manager = ConfigManager()
    if args.list:
        print(
            "Available configuration profiles:",
            *(f"  - {p}" for p in manager.list_profiles()),
            sep="\n",
        )
        return 0
    if not args.config:
        parser.print_help()
        print(
            "\nError: Please specify a configuration file or profile name\nUse --list to see available profiles"
        )
        return 1
    try:
        if Path(args.config).exists():
            kind, load = "file", manager.load_config
        else:
            kind, load = "profile", manager.load_profile
        print(f"Loading configuration {kind}: {args.config}")
        config = load(args.config)
        print("Configuration loaded successfully\n")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        if available := manager.list_profiles():
            print(f"\nAvailable profiles: {', '.join(available)}")
        return 1
    except ConfigValidationError as e:
        print(f"Configuration validation failed:\n  {e}")
        return 1
    if not check_graphviz():
        print(
            "\nError: graphviz Python package is not installed\n\nTo install:\n  pip install graphviz"
            "\n\nYou may also need to install the graphviz system package:\n  Ubuntu/Debian: sudo apt-get install graphviz"
            "\n  Fedora/RHEL: sudo dnf install graphviz\n  macOS: brew install graphviz"
        )
        return 1
    try:
        print("Building actor tree visualization...")
        visualizer = ActorTreeVisualizer(config)
        visualizer.build_tree()
        print(f"Rendering to {args.format.upper()} format...")
        output_file = visualizer.render(args.output, format=args.format, view=args.view)
        print(f"\n✓ Visualization saved to: {output_file}")
        if args.view:
            print("Opening visualization...")
        return 0
    except Exception as e:
        return trace_error(f"Error: {e}")


if __name__ == "__main__":
    exit(main())
