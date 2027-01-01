#!/usr/bin/python3
"""Convert CARLA 1.0 recording JSON to validated YAML without replacing existing files."""

import argparse
import json
import sys
from pathlib import Path

import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.config_manager import ConfigManager, ConfigValidationError


def _unique_mapping(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate configuration key {key!r}")
        result[key] = value
    return result


def convert_json_to_yaml(json_path):
    data = json.loads(Path(json_path).read_bytes(), object_pairs_hook=_unique_mapping)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a configuration mapping in {json_path}")
    return data


def load_nested_json_config(world_config_path, config_root):
    """Keep inline fields intact and resolve explicit actor and sensor references."""
    world, root = convert_json_to_yaml(world_config_path), Path(config_root)
    if "actor_settings" in world:
        actors = convert_json_to_yaml(root / world.pop("actor_settings"))
        if world.keys() & actors.keys():
            raise ValueError("Conflicting world and actor configuration fields")
        world.update(actors)
        if "recording" not in world:
            fields = (
                "map",
                "frame_total",
                "frame_step",
                "weather",
                "seed",
                "index_segment_frames",
            )
            world["recording"] = {k: world.pop(k) for k in fields if k in world}
        for old, new in [
            ("spectator_pose", "spectator"),
            ("traffic_light_setting", "traffic_lights"),
        ]:
            if old in world and new not in world:
                world[new] = world.pop(old)
        vehicles = world.get("other_vehicles")
        if (
            isinstance(vehicles, dict)
            and "vehicle_num" in vehicles
            and "count" not in vehicles
        ):
            vehicles["count"] = vehicles.pop("vehicle_num")
    for actor in world.get("actors", []):
        if "sensors_setting" in actor:
            if "sensors" in actor:
                raise ValueError("Specify either sensors or sensors_setting")
            actor["sensors"] = convert_json_to_yaml(
                root / actor.pop("sensors_setting")
            )["sensors"]
    return world


def save_yaml(config, output_path):
    ConfigManager().publish(output_path, config)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_file", type=Path, help="Capture JSON file or directory")
    parser.add_argument(
        "-o", "--output", type=Path, help="New YAML file or batch output directory"
    )
    parser.add_argument(
        "--config-root", type=Path, help="Root for nested JSON references"
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Convert a directory tree of capture JSON files",
    )
    args = parser.parse_args(argv)
    source = args.json_file
    batch = args.batch or source.is_dir()
    if batch and not source.is_dir():
        parser.error("--batch requires a directory")
    if (
        batch
        and args.output
        and (args.output.is_file() or args.output.suffix.lower() in (".yaml", ".yml"))
    ):
        parser.error("Batch output must be a directory")
    files = sorted(source.rglob("*.json")) if batch else [source]
    if not files:
        parser.error(f"No JSON files in {source}")
    failed = False
    for path in files:
        output = path.with_suffix(".yaml")
        if args.output:
            output = args.output / output.relative_to(source) if batch else args.output
        try:
            config = load_nested_json_config(
                path, args.config_root or (source if batch else path.parent)
            )
            save_yaml(config, output)
            print(f"Validated {output}")
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            OverflowError,
            yaml.YAMLError,
            ConfigValidationError,
        ) as exc:
            print(f"Failed to convert {path}: {exc}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
