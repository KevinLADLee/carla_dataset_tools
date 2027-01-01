#!/usr/bin/python3
"""List Available Configuration Profiles Shows all available YAML configuration profiles"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.config_manager import ConfigManager
from config.traffic import vehicle_population


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    config_manager = ConfigManager()
    profiles = config_manager.list_profiles()
    if not profiles:
        print("No configuration profiles found in config/profiles/")
        return 1
    print("Available Configuration Profiles:", "=" * 70, sep="\n")
    failed = False
    for profile in profiles:
        try:
            config = config_manager.load_profile(profile)
            recording, actors = config["recording"], config["actors"]
            count = sum(len(a.get("sensors", [])) for a in actors)
            print(
                f"\n{profile}",
                "-" * 70,
                f"  Map: {recording['map']}",
                f"  Frames: {recording['frame_total']} (step: {recording['frame_step']})",
                f"  Actors: {len(actors)}",
                f"  Sensors: {count}",
                sep="\n",
            )
            if "other_vehicles" in config:
                print(f"  Background vehicles: {vehicle_population(config).requested}")
            print(f"  File: {config_manager.profiles_dir / (profile + '.yaml')}")
        except Exception as e:
            failed = True
            print(f"\n{profile}\n  Error loading profile: {e}")
    print("\n" + "=" * 70 + "\n\nUsage:")
    for tool in ("data_recorder", "tools/config_validate"):
        print(f"  python3 {tool}.py --profile <profile_name>")
    return int(failed)


if __name__ == "__main__":
    exit(main())
