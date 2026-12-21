"""Generate a self-contained CARLA capture YAML offline, without overwriting an earlier run."""
import argparse
import os
import shlex
import sys
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.config_manager import ConfigManager, ConfigValidationError
from config.traffic import pedestrian_population, vehicle_population


DEFAULT_CONFIG = ROOT / 'config/examples/capture.yaml'


def _world_steps(duration, delta):
    """Require an exact number of world ticks, independent of the save interval."""
    try:
        seconds = Decimal(str(duration))
    except InvalidOperation as exc:
        raise ValueError('--duration requires a number of simulation seconds') from exc
    tick = Decimal(str(delta))
    if not seconds.is_finite() or not tick <= seconds <= sys.maxsize * tick:
        raise ValueError(f'--duration must give 1 to {sys.maxsize} world steps of {tick} seconds')
    steps = Fraction(seconds) / Fraction(tick)
    if steps.denominator != 1:
        raise ValueError(f'--duration must be a multiple of world_settings.fixed_delta_seconds ({tick})')
    return int(steps)


def generate_config(output, source=DEFAULT_CONFIG, *, duration=None, map_name=None, weather=None,
                    background=None, seed=None):
    """Validate both the input and the standalone file before publishing it."""
    manager = ConfigManager()
    request = manager.load_request(source)
    # Edit the source mapping to preserve unnamed actors and nested sensor attributes.
    original = yaml.safe_load(request.source_bytes)
    recording = original['recording'].copy()
    spec = dict(original, recording=recording)
    if duration is not None:
        recording['frame_total'] = _world_steps(duration, spec['world_settings']['fixed_delta_seconds'])
    if map_name is not None:
        recording['map'] = map_name
    if weather is not None:
        recording['weather'] = weather
    if seed is not None:
        recording['seed'] = seed
    if background is not None:
        vehicles = spec.get('other_vehicles', {})
        pinned = vehicle_population(spec).fixed_count
        if background < pinned:
            raise ValueError(f'--background must include all {pinned} fixed other_vehicles.spawn_points')
        spec['other_vehicles'] = dict(vehicles, count=background - pinned)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / 'capture.yaml'
        if spec == original:
            staged.write_bytes(request.source_bytes)
        else:
            staged.write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True), encoding='utf-8')
        # Check the edited map against any external route before removing the reference.
        request = manager.load_request(staged)
        external = [i for i, actor in enumerate(spec['actors']) if 'from_file' in actor.get('route', {})]
        if external:
            for i in external:
                spec['actors'][i]['route'] = request.config['actors'][i]['route']
            staged.write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True), encoding='utf-8')
            request = manager.load_request(staged)
        # Publish without replacing existing files, including the original YAML.
        os.link(staged, output)
    return request.config, request.sha256


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('output', type=Path, help='New YAML file')
    parser.add_argument('--from-config', type=Path, default=DEFAULT_CONFIG,
                        help='Existing YAML (default: config/examples/capture.yaml)')
    parser.add_argument('--duration', help='Simulation seconds, an exact multiple of the world step')
    parser.add_argument('--map', dest='map_name', help='Map name, checked against installed maps at recording time')
    parser.add_argument('--weather', help='CARLA weather preset')
    parser.add_argument('--background', type=int, help='Total background vehicles, including fixed spawn points')
    parser.add_argument('--seed', type=int, help='Default recording seed. Explicit vehicle and pedestrian seeds take precedence.')
    args = parser.parse_args(argv)
    try:
        config, digest = generate_config(args.output, args.from_config, duration=args.duration,
                                         map_name=args.map_name, weather=args.weather, background=args.background,
                                         seed=args.seed)
    except FileExistsError:
        parser.error(f'{args.output} already exists, choose a new output path')
    except (ConfigValidationError, OSError, ValueError, OverflowError, yaml.YAMLError) as exc:
        parser.error(str(exc))

    recording = config['recording']
    steps = recording['frame_total']
    delta = config['world_settings']['fixed_delta_seconds']
    vehicles = vehicle_population(config)
    print(f'Validated {args.output} (SHA-256 {digest})')
    print(f"Map {recording['map']}, weather {recording.get('weather') or 'map default'}, "
          f"{len(config['actors'])} configured actors, {vehicles.requested} background vehicles")
    default = 'seed' not in recording and 'seed' not in config.get('other_vehicles', {})
    print(f"Traffic seed {vehicles.seed}" + (" (default)" if default else ""))
    if 'pedestrians' in config:
        people = pedestrian_population(config)
        print(f"Random pedestrians {people.count}, seed {people.seed}")
    print(f"{steps} steps × {delta} s = {steps * delta:g} s, "
          f"{len(range(0, steps, recording['frame_step']))} saved frame groups")
    for actor in config['actors']:
        for sensor in actor.get('sensors', []):
            print(f"{actor['name']}/{sensor['name']} ({sensor['type']})")
    print('Record on a dedicated server with the following command')
    print(shlex.join([sys.executable, str(ROOT / 'data_recorder.py'), '--config', str(args.output.absolute())]))


if __name__ == '__main__':
    main()
