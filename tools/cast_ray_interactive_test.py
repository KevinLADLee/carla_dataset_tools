#!/usr/bin/env python3
"""Cast rays between spectator positions, coloring intersections by semantic tag."""

import argparse
import sys
from pathlib import Path

import carla

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.semantic_palette import CARLA_LABELS, TAG_BY_NAME, UNKNOWN_RGB


class RayCastTester:
    def __init__(self, host="localhost", port=2000, map_name=None):
        self.client = carla.Client(host, port)
        self.client.set_timeout(10.0)
        self.map_name = map_name
        self.world = self.debug = self.spectator = None
        self.start_point = self.end_point = None
        self.active_visualizations = []
        self.connect_to_world()

    def connect_to_world(self):
        try:
            if self.map_name:
                print(f"🗺️ Loading map: {self.map_name}")
                self.client.load_world(self.map_name)
                print(f"✓ Map '{self.map_name}' loaded successfully")
            else:
                print("🗺️ Using current CARLA world")
            self.world = self.client.get_world()
            self.debug, self.spectator = self.world.debug, self.world.get_spectator()
            current_map = self.world.get_map()
            name = current_map.name if current_map else "Unknown"
            print(f"✓ Connected to CARLA world (Map: {name})")
        except Exception as e:
            print(f"✗ Failed to connect to CARLA: {e}")
            sys.exit(1)

    def get_current_spectator_location(self):
        return self.spectator.get_transform().location

    def clear_visualizations(self):
        # Cover the persistent markers briefly using the same position and shape.
        black = carla.Color(0, 0, 0)
        for item in self.active_visualizations:
            if item["type"] == "point":
                self.debug.draw_point(item["location"], 0.01, black, 0.01)
            elif item["type"] == "line":
                self.debug.draw_line(item["start"], item["end"], 0.01, black, 0.01)
            elif item["type"] == "string":
                self.debug.draw_string(item["location"], "", False, black, 0.01)
        self.active_visualizations = []
        print("✓ Cleared all visualizations")

    def add_persistent_point(self, location, size, color, label=""):
        self.debug.draw_point(location, size, color, 0)
        self.active_visualizations.append(
            dict(type="point", location=location, size=size, color=color)
        )
        if label:
            self.add_persistent_string(location + carla.Location(z=1.0), label)

    def add_persistent_line(self, start, end, thickness, color):
        self.debug.draw_line(start, end, thickness, color, 0)
        self.active_visualizations.append(
            dict(type="line", start=start, end=end, thickness=thickness, color=color)
        )

    def add_persistent_string(self, location, text):
        self.debug.draw_string(location, text, False, carla.Color(255, 255, 255), 0)
        self.active_visualizations.append(
            dict(type="string", location=location, text=text)
        )

    def set_start_point(self):
        self._mark("start", carla.Color(255, 255, 255))

    def set_end_point(self):
        self._mark("end", carla.Color(0, 0, 255))

    def _mark(self, name, color):
        point = self.get_current_spectator_location()
        setattr(self, f"{name}_point", point)
        print(f"✓ {name.title()} point set to: {point}")
        self.add_persistent_point(point, 0.3, color, name.upper())

    def get_color_for_label(self, label):
        """Look up a Python API label or its enum name in the sensor palette."""
        if isinstance(label, str):
            label = TAG_BY_NAME.get(label)
        info = CARLA_LABELS.get(int(label)) if label is not None else None
        return carla.Color(*(info["color"] if info else UNKNOWN_RGB), 255)

    def cast_ray(self):
        start, end = self.start_point, self.end_point
        for name, point in [("start", start), ("end", end)]:
            if not point:
                print(
                    f"✗ {name.title()} point not set! Use '{name[0]}' to set {name} point first."
                )
                return
        print(f"\n🎯 Casting ray from {start} to {end}")
        try:
            points = self.world.cast_ray(start, end)
            if not points:
                print("  No intersections detected")
                return self.add_persistent_line(
                    start, end, 0.15, carla.Color(0, 255, 0)
                )
            print(f"✓ Found {len(points)} intersections:")
            self.draw_segmented_ray(points)
            for i, point in enumerate(points, 1):
                self._draw_intersection(i, point)
                print(f"  {i}: Location={point.location}, Label='{point.label}'")
        except Exception as e:
            print(f"✗ Error casting ray: {e}")

    def _draw_intersection(self, index, point):
        location, color = point.location, self.get_color_for_label(point.label)
        # Two translucent layers behind the persistent marker.
        for size, brightness, alpha in [(0.5, 0.5, 128), (0.35, 0.7, 180)]:
            rgb = [int(v * brightness) for v in (color.r, color.g, color.b)]
            self.debug.draw_point(location, size, carla.Color(*rgb, alpha), 0)
        self.add_persistent_point(location, 0.2, color)
        lines = [
            f"#{index}: {point.label}",
            f"({location.x:.2f}, {location.y:.2f}, {location.z:.2f})",
        ]
        for j, line in enumerate(lines):
            position = location + carla.Location(x=0.5, z=1.5 + j * 0.8)
            shadow = position + carla.Location(x=0.1, y=0.1)
            self.debug.draw_string(shadow, line, True, carla.Color(0, 0, 0), 0)
            self.add_persistent_string(position, line)
        start = location + carla.Location(x=0.25, z=0.3)
        end = location + carla.Location(x=0.5, z=1.5)
        self.debug.draw_line(start, end, 0.05, color, 0)

    def draw_segmented_ray(self, labelled_points):
        current = self.start_point
        for point in labelled_points:
            color = self.get_color_for_label(point.label)
            self.add_persistent_line(current, point.location, 0.2, color)
            current = point.location
        if current:
            self.add_persistent_line(
                current, self.end_point, 0.2, carla.Color(255, 255, 255)
            )

    def show_status(self):
        location = self.get_current_spectator_location()
        print(f"\n📍 Current spectator location: {location}")
        print(f"🎯 Start point: {self.start_point or 'Not set'}")
        print(f"🏁 End point: {self.end_point or 'Not set'}")

    def show_help(self):
        print("""
📖 Commands:
  s - Set current spectator position as start point
  e - Set current spectator position as end point
  r - Cast ray from start to end and visualize results
  c - Clear all debug visualization
  h - Show this help information
  q - Quit the program

💡 Usage:
  1. Move spectator in CARLA to desired start position
  2. Press 's' to set start point (white marker)
  3. Move spectator to desired end position
  4. Press 'e' to set end point (blue marker)
  5. Press 'r' to cast ray and see results
  6. Use 'c' to clear visualizations when needed

🎨 Visualization Features:
  • Segmented rays colored by semantic labels
  • Enhanced intersection points with glow effects
  • 3D world text showing coordinates and labels
  • Object colors follow the CARLA 1.0 CityScapesPalette""")

    def run(self):
        print("🚗 CARLA Interactive Cast Ray Test Program", "=" * 50, sep="\n")
        self.show_help()
        print("\n" + "=" * 50)
        actions = {
            "s": self.set_start_point,
            "e": self.set_end_point,
            "r": self.cast_ray,
            "c": self.clear_visualizations,
            "h": self.show_help,
        }
        try:
            while True:
                self.show_status()
                print("\nEnter command (h for help): ", end="")
                try:
                    command = input().lower().strip()
                except EOFError:
                    command = "q"
                if not command:
                    continue
                if command == "q":
                    print("\n👋 Goodbye!")
                    break
                if command in actions:
                    actions[command]()
                else:
                    print(f"✗ Unknown command: '{command}'. Type 'h' for help.")
                print("\n" + "-" * 30)
        except KeyboardInterrupt:
            print("\n\n👋 Program interrupted. Goodbye!")
        self.clear_visualizations()


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="CARLA Interactive Cast Ray Test Program",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                           # Use current CARLA world
  %(prog)s -m Town01_Opt                 # Load Town01_Opt map
  %(prog)s --map Town02_Opt              # Load Town02_Opt map
  %(prog)s --host 192.168.1.100      # Connect to remote CARLA server

Map names come from the server and its installed content packs.
        """,
    )
    parser.add_argument(
        "-H",
        "--host",
        default="localhost",
        help="CARLA server host (default: localhost)",
    )
    parser.add_argument(
        "-p", "--port", type=int, default=2000, help="CARLA server port (default: 2000)"
    )
    parser.add_argument(
        "-m",
        "--map",
        dest="map_name",
        help="CARLA map to load (e.g., Town01_Opt, Town02_Opt, etc.)",
    )
    return parser.parse_args()


def main():
    RayCastTester(**vars(parse_arguments())).run()


if __name__ == "__main__":
    main()
