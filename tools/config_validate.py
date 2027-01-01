#!/usr/bin/python3
"""Validate YAML configuration files for CARLA dataset recording."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.config_manager import ConfigManager, ConfigValidationError
from config.traffic import pedestrian_population, vehicle_population


def main():
    parser = argparse.ArgumentParser(
        description="Validate CARLA dataset recording configuration"
    )
    parser.add_argument(
        "config", nargs="?", help="Configuration file path or profile name"
    )
    parser.add_argument("--profile", help="Profile name to validate")
    parser.add_argument(
        "--list", action="store_true", help="List all available profiles"
    )
    args, config_manager = parser.parse_args(), ConfigManager()
    if args.list:
        profiles = config_manager.list_profiles()
        print("Available configuration profiles:")
        for profile in profiles:
            print(f"  - {profile}")
        return 0
    name = args.config or args.profile
    if not name:
        parser.print_help()
        print("\nError: Please specify a configuration file or profile name")
        return 1
    try:
        file = args.profile is None and (Path(name).is_file() or Path(name).suffix)
        print(f"Validating configuration {'file' if file else 'profile'}: {name}")
        _summary(
            config_manager.load_config(name)
            if file
            else config_manager.load_profile(name)
        )
        return 0
    except FileNotFoundError as e:
        print(f"\n✗ Error: {e}")
        available = config_manager.list_profiles()
        if available:
            print(f"\nAvailable profiles: {', '.join(available)}")
        return 1
    except ConfigValidationError as e:
        print(f"\n✗ Validation failed:\n  {e}")
    except Exception as e:
        print(f"\n✗ Unexpected error:\n  {e}")
        import traceback

        traceback.print_exc()
    return 1


def _summary(config):
    recording, world = config["recording"], config["world_settings"]
    frames, step = recording["frame_total"], recording["frame_step"]
    delta = world["fixed_delta_seconds"]
    print("\n✓ Configuration is valid!\n\nConfiguration summary:")
    print(f"  Map: {recording['map']}\n  Total frames: {frames}\n  Frame step: {step}")
    print(
        f"  Simulation duration: {frames * delta:g} s\n  Requested frame groups: {len(range(0, frames, step))}"
    )
    print(
        f"  Synchronous mode: {world['synchronous_mode']}\n  Fixed delta seconds: {delta}"
    )
    print(f"  Number of actors: {len(config['actors'])}")
    if "other_vehicles" in config:
        vehicles = vehicle_population(config)
        print(f"  Requested background vehicles: {vehicles.requested}")
        print(f"  Traffic Manager seed: {vehicles.seed}")
    if "pedestrians" in config:
        people = pedestrian_population(config)
        print(f"  Pedestrian crossings: {people.fixed_count}")
        print(f"  Random pedestrians: {people.count}, seed: {people.seed}")
    for key in ("other_vehicles", "pedestrians"):
        if "radius_m" in config.get(key, {}):
            print(
                f"  {key} spawn radius: {config[key]['radius_m']} m around {config['actors'][0]['name']}"
            )
    lights, timing = config.get("traffic_lights", {}), "map defaults"
    if "red_time" in lights:
        timing = f"red {lights['red_time']}s, green {lights['green_time']}s, yellow {lights['yellow_time']}s"
    print(
        f"  Traffic lights: {timing}, record states: {lights.get('record_states', False)}"
    )
    print(
        f"  Total sensors: {sum(len(a.get('sensors', [])) for a in config['actors'])}"
    )


if __name__ == "__main__":
    exit(main())
