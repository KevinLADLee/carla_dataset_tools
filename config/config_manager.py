#!/usr/bin/python3
"""
Configuration Manager for CARLA Dataset Tools
Provides unified YAML configuration loading and validation
"""
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Dict, Any, Optional

import yaml

from config.capture import CaptureRequest
from config.sensor_catalog import (MESSAGE_TYPES, RAW_TYPES, RT_TYPES, SENSOR_ATTRIBUTES as BLUEPRINT_ATTRIBUTES,
                                   rt_lens_attributes)
from config.traffic import pedestrian_population, validate_pedestrians, validate_traffic, vehicle_population, walker_name
from config.validation import ConfigValidationError, check_fields, check_name, check_seed, number


class _CaptureLoader(yaml.SafeLoader):
    """Reject silent overwrites before PyYAML flattens template merges."""

    def compose_mapping_node(self, anchor):
        node = super().compose_mapping_node(anchor)
        seen = {}
        for key, _ in node.value:
            if not isinstance(key, yaml.ScalarNode):
                continue  # SafeLoader handles invalid compound keys.
            token = key.tag, key.value
            if token in seen:
                raise yaml.constructor.ConstructorError(
                    "first occurrence", seen[token],
                    f"duplicate configuration key {key.value!r}", key.start_mark,
                )
            seen[token] = key.start_mark
        return node


def _check_pose(value, path):
    check_fields(value, {'x', 'y', 'z', 'roll', 'pitch', 'yaw'}, path)
    for key, coord in value.items():
        number(coord, f"{path}.{key}")


def traffic_seed(config):
    return vehicle_population(config).seed


def pedestrian_seed(config):
    return pedestrian_population(config).seed


def with_actor_names(config):
    """Assign stable output directory names before creating either actors or their manifest."""
    actors = config.get('actors', [])
    for i, actor in enumerate(actors):
        # World writer identity, directory and master CSV flag, respectively.
        if actor.get('name') in ('others.world', 'others.world_0', 'others.world_objects'):
            raise ConfigValidationError(f"actors[{i}].name {actor['name']!r} is reserved for world snapshots")
    if all('name' in actor for actor in actors):
        return config
    reserved = {actor['name'] for actor in actors if 'name' in actor}
    resolved = []
    for position, actor in enumerate(actors, 1):
        if 'name' not in actor:
            prefix = 'others.infrastructure' if actor['type'].startswith('infrastructure') else actor['type']
            check_name(prefix, f'actors[{position - 1}].type')
            suffix = position
            name = f"{prefix}_{suffix}"
            while name in reserved:
                suffix += 1
                name = f"{prefix}_{suffix}"
            reserved.add(name)
            actor = dict(actor, name=name)
        resolved.append(actor)
    return dict(config, actors=resolved)


def reject_scene_probes(config):
    """Reject obsolete fields for new YAML and in-memory capture requests."""
    if isinstance(config, dict) and 'occlusion' in config:
        raise ConfigValidationError(
            "Remove 'occlusion' from the capture YAML. For visibility checks use tools/occlusion_qa.py record."
        )


class ConfigManager:
    """Manages loading and validation of YAML configuration files"""

    # Attribute names exposed by the packaged 1.0 server (see the catalog's source).
    SENSOR_ATTRIBUTES = BLUEPRINT_ATTRIBUTES
    VALID_SENSOR_TYPES = set(SENSOR_ATTRIBUTES)

    # Weather presets supported by the profiles.
    VALID_WEATHER_PRESETS = {
        'Default',
        'ClearNoon', 'ClearSunset', 'ClearNight',
        'CloudyNoon', 'CloudySunset', 'CloudyNight',
        'WetNoon', 'WetSunset', 'WetNight',
        'WetCloudyNoon', 'WetCloudySunset', 'WetCloudyNight',
        'SoftRainNoon', 'SoftRainSunset', 'SoftRainNight',
        'MidRainyNoon', 'MidRainSunset', 'MidRainyNight',
        'HardRainNoon', 'HardRainSunset', 'HardRainNight',
        'DustStorm',
    }

    # Required configuration keys
    REQUIRED_KEYS = {
        'recording': ['frame_total', 'frame_step', 'map'],
        'world_settings': ['synchronous_mode', 'fixed_delta_seconds',
                          'substepping', 'max_substep_delta_time', 'max_substeps'],
        'actors': [],  # List, will be validated separately
    }

    # Maximum config file size (10MB for security)
    MAX_CONFIG_SIZE = 10 * 1024 * 1024

    def __init__(self, config_root: Optional[str] = None):
        """
        Initialize ConfigManager

        Args:
            config_root: Root directory for config files.
                        Defaults to project_root/config
        """
        if config_root is None:
            # Get project root (parent of config directory)
            self.config_root = Path(__file__).parent
        else:
            self.config_root = Path(config_root)

        self.profiles_dir = self.config_root / 'profiles'
        self.config = None
        self.source_bytes = None

    def load_request(self, path=None, *, profile=None, expected_hash=None) -> CaptureRequest:
        """Resolve exactly one input. Only named profiles consult CARLA_MAP.

        A published batch can supply its frozen digest to read an archived YAML.
        """
        if (path is None) == (profile is None):
            raise ValueError('Specify either a configuration path or a profile')
        if profile is not None:
            if expected_hash is not None:
                raise ValueError('Only archived files may supply a configuration hash')
            path = self.profiles_dir / f"{profile}.yaml"
            override = os.environ.get('CARLA_MAP')
            if override is not None:
                print(f"Config override: map = {override} (from CARLA_MAP env)")
            return self._load_file(path, config_source='profile', map_override=override)
        return self._load_file(Path(path), expected_hash=expected_hash)

    def load_profile(self, profile_name: str) -> Dict[str, Any]:
        """Load effective settings for a named profile, including environment overrides."""
        return self.load_request(profile=profile_name).config

    def load_config(self, config_path: str) -> Dict[str, Any]:
        """Load effective settings for an explicit YAML file."""
        return self.load_request(config_path).config

    def load_recording(self, directory, *, manifest=None):
        """Resolve archived settings against the reader's manifest snapshot, never the live environment."""
        self.config = None
        self.source_bytes = None
        root = Path(directory)
        if manifest is None:
            manifest = json.loads((root / 'dataset_info.json').read_text())
        path, digest = root / 'capture.yaml', manifest.get('config_sha256')
        if 'resolved_config_file' in manifest or 'resolved_config_sha256' in manifest:
            path = root / 'capture.resolved.yaml'
            if manifest.get('resolved_config_file') != path.name:
                raise ConfigValidationError(f'{root}: unexpected resolved configuration filename')
            digest = manifest.get('resolved_config_sha256')
            if not digest:
                raise ConfigValidationError(f'{path}: missing configuration hash')
        source = manifest.get('config_source', 'file')
        override = manifest.get('config_overrides', {}).get('recording.map') if source == 'profile' else None
        return self._load_file(path, config_source=source, map_override=override, expected_hash=digest).config

    def _load_file(self, config_path, *, config_source='file', map_override=None, expected_hash=None):
        self.config = None
        self.source_bytes = None
        with config_path.open('rb') as stream:
            source = stream.read(self.MAX_CONFIG_SIZE + 1)
        if len(source) > self.MAX_CONFIG_SIZE:
            raise ConfigValidationError(f"Configuration file too large: {config_path}")
        if expected_hash is not None and hashlib.sha256(source).hexdigest() != expected_hash:
            raise ConfigValidationError(f'{config_path}: configuration hash mismatch')
        try:
            config = yaml.load(source, Loader=_CaptureLoader)
        except yaml.YAMLError as exc:
            raise ConfigValidationError(f"Failed to parse YAML configuration {config_path}: {exc}") from exc
        if not isinstance(config, dict):
            raise ConfigValidationError(f"{config_path} must contain a configuration mapping")
        if map_override is not None and isinstance(config.get('recording'), dict):
            config['recording']['map'] = map_override
        # Only archived takes and published batch snapshots supply a verified digest.
        # Retain earlier probe requests for offline comparison against their manifests.
        scene = config
        if expected_hash is not None and 'occlusion' in config:
            scene = config.copy()
            del scene['occlusion']
        self._validate_config(scene, str(config_path))
        self.config = with_actor_names(config)
        self.source_bytes = source
        return CaptureRequest(self.config, source, config_source, map_override)

    def _validate_config(self, config: Dict[str, Any], config_path: str):
        """
        Validate configuration structure and values

        Args:
            config: Configuration dictionary to validate
            config_path: Path to config file (for error messages)

        Raises:
            ConfigValidationError: If validation fails
        """
        reject_scene_probes(config)
        optional = {'spectator', 'sensor_templates', 'other_vehicles', 'pedestrians', 'traffic_lights'}
        check_fields(config, self.REQUIRED_KEYS.keys() | optional, config_path)
        optional_fields = {
            'recording': {'weather', 'seed', 'index_segment_frames'},
            'world_settings': {'vehicle_stabilization'},
        }
        # Check top-level required sections
        for section, required_keys in self.REQUIRED_KEYS.items():
            if section not in config:
                raise ConfigValidationError(
                    f"Missing required section '{section}' in {config_path}"
                )

            # Check required keys in section
            if required_keys:
                check_fields(config[section], set(required_keys) | optional_fields[section], section)
                for key in required_keys:
                    if key not in config[section]:
                        raise ConfigValidationError(
                            f"Missing required key '{section}.{key}' in {config_path}"
                        )

        # Validate recording settings
        if 'seed' in config['recording']:
            check_seed(config['recording']['seed'], 'recording.seed')
        self._validate_recording_settings(config['recording'], config_path)

        # Validate world settings
        self._validate_world_settings(config['world_settings'], config_path)

        if config.get('spectator') is not None:
            _check_pose(config['spectator'], 'spectator')
            for key in ('x', 'y', 'z'):
                if key not in config['spectator']:
                    raise ConfigValidationError(f'spectator.{key} is required')
        self._validate_actors(config['actors'], config_path, config['recording']['map'])
        validate_traffic(with_actor_names(config))
        self._validate_sampling(config)

    @staticmethod
    def _validate_sampling(config):
        # The frame barrier expects every periodic stream on every saved world step.
        delta = config['world_settings']['fixed_delta_seconds']
        period = delta * config['recording']['frame_step']
        for i, actor in enumerate(config['actors']):
            for j, sensor in enumerate(actor.get('sensors', [])):
                tick = sensor.get('sensor_tick', 0)
                path = f'actors[{i}].sensors[{j}].sensor_tick'
                number(tick, path, minimum=0)
                if tick <= delta:
                    continue
                if sensor['type'] in MESSAGE_TYPES:
                    continue
                # A slower sensor must be able to produce all requested saved frames.
                steps = tick / delta
                if not math.isclose(steps, round(steps)) or config['recording']['frame_step'] % round(steps):
                    raise ConfigValidationError(
                        f'{path} ({tick} seconds) cannot align to a {period}-second recording interval'
                    )

    def _validate_recording_settings(self, recording: Dict[str, Any], config_path: str):
        """Validate recording section"""
        for key in ('frame_total', 'frame_step'):
            number(recording[key], f'recording.{key}', integer=True, minimum=1)
        number(recording.get('index_segment_frames', 200), 'recording.index_segment_frames',
                integer=True, minimum=1)
        map_name = recording['map']
        # Installed content packs determine map availability at connection time.
        if not isinstance(map_name, str) or not map_name.strip():
            raise ConfigValidationError(f"Expected a non-empty map name in {config_path}")

        # Validate weather preset if specified
        if 'weather' in recording and recording['weather'] is not None:
            weather = recording['weather']
            if not isinstance(weather, str) or weather not in self.VALID_WEATHER_PRESETS:
                raise ConfigValidationError(
                    f"Invalid recording.weather preset '{weather}' in {config_path}.\n"
                    f"Available presets: {sorted(self.VALID_WEATHER_PRESETS)}"
                )

    def _validate_world_settings(self, world_settings: Dict[str, Any], config_path: str):
        """Validate world_settings section for CARLA 1.0"""
        for key in ('synchronous_mode', 'substepping'):
            if not isinstance(world_settings[key], bool):
                raise ConfigValidationError(f'world_settings.{key} must be a boolean')
        if not world_settings['synchronous_mode']:
            raise ConfigValidationError('world_settings.synchronous_mode must be true for synchronized recording')
        number(world_settings['fixed_delta_seconds'], 'world_settings.fixed_delta_seconds')
        if not 0 < world_settings['fixed_delta_seconds'] <= 0.1:
            raise ConfigValidationError('world_settings.fixed_delta_seconds must be in (0, 0.1] seconds')
        number(world_settings['max_substep_delta_time'], 'world_settings.max_substep_delta_time', minimum=0)
        number(world_settings['max_substeps'], 'world_settings.max_substeps', integer=True, minimum=0)
        if 'vehicle_stabilization' in world_settings:
            path = 'world_settings.vehicle_stabilization'
            stabilization = world_settings['vehicle_stabilization']
            check_fields(stabilization, {'init_tick_num'}, path)
            number(stabilization.get('init_tick_num', 5), path + '.init_tick_num', integer=True, minimum=0)

        # Validate substepping parameters
        if world_settings['substepping']:
            if world_settings['max_substep_delta_time'] <= 0:
                raise ConfigValidationError(
                    f"max_substep_delta_time must be > 0 when substepping is enabled in {config_path}"
                )

            if world_settings['max_substeps'] <= 0:
                raise ConfigValidationError(
                    f"max_substeps must be > 0 when substepping is enabled in {config_path}"
                )

            # Check constraint: fixed_delta_seconds <= max_substep_delta_time * max_substeps
            max_allowed = world_settings['max_substep_delta_time'] * world_settings['max_substeps']
            if world_settings['fixed_delta_seconds'] > max_allowed:
                raise ConfigValidationError(
                    f"fixed_delta_seconds ({world_settings['fixed_delta_seconds']}) must be <= "
                    f"max_substep_delta_time * max_substeps ({max_allowed}) in {config_path}"
                )

    _validate_pedestrians = staticmethod(validate_pedestrians)

    def _validate_actors(self, actors: list, config_path: str, map_name=None):
        """Validate actors configuration"""
        if not isinstance(actors, list):
            raise ConfigValidationError(
                f"'actors' must be a list in {config_path}"
            )

        names = set()
        for i, actor in enumerate(actors):
            path = f'actors[{i}]'
            check_fields(actor, {'type', 'name', 'role', 'spawn_point', 'sensors', 'route', 'parked', 'tm_speed_kmh'}, path)
            if 'spawn_point' in actor:
                if isinstance(actor['spawn_point'], dict):
                    _check_pose(actor['spawn_point'], path + '.spawn_point')
                else:
                    number(actor['spawn_point'], path + '.spawn_point', minimum=0, integer=True)
            actor_type = actor.get('type')
            if 'tm_speed_kmh' in actor:
                number(actor['tm_speed_kmh'], path + '.tm_speed_kmh', minimum=0)
                if not str(actor_type).startswith('vehicle.') or 'route' in actor or actor.get('parked'):
                    raise ConfigValidationError(f'{path}.tm_speed_kmh requires a Traffic Manager vehicle')
            if 'parked' in actor and (type(actor['parked']) is not bool or
                    not str(actor_type).startswith('vehicle.') or (actor['parked'] and 'route' in actor)):
                raise ConfigValidationError(f'{path}.parked requires a vehicle and is exclusive with an active route')
            if not isinstance(actor_type, str) or not (
                    actor_type.startswith(('vehicle.', 'infrastructure.')) or actor_type == 'infrastructure'):
                raise ConfigValidationError(f"{path}.type must be a vehicle blueprint or infrastructure")
            if 'name' in actor:
                name = actor['name']
                check_name(name, path + '.name')
                if name in names:
                    raise ConfigValidationError(f"{path}.name duplicates actor {name!r}")
                names.add(name)
            if 'spawn_point' not in actor:
                raise ConfigValidationError(f"{path}.spawn_point is required")

            if 'route' in actor:
                if not actor_type.startswith('vehicle.'):
                    raise ConfigValidationError(f'{path}.route requires a vehicle')
                # Freeze file-backed routes before spawning, retaining source_bytes verbatim.
                actor['route'] = self.resolve_route(actor['route'], path + '.route', map_name)

            # Validate sensors if present
            if 'sensors' in actor:
                self._validate_sensors(actor['sensors'], i, config_path)

    def _load_route_file(self, filename, path):
        if not isinstance(filename, str) or not filename.strip() or '\x00' in filename:
            raise ConfigValidationError(f'{path}.from_file must be a filename')
        relative = Path(filename)
        if relative.is_absolute() or '..' in relative.parts:
            raise ConfigValidationError(f'{path}.from_file path traversal detected: {filename}')
        try:
            directory = (self.config_root.parent / 'routes').resolve()
            source = (directory / relative).resolve(strict=True)
            if not source.is_relative_to(directory) or not source.is_file():
                raise ConfigValidationError(f'{path}.from_file must be a file within routes/: {filename}')
            limit = 1024 * 1024
            with source.open('rb') as stream:
                data = stream.read(limit + 1)
            if len(data) > limit:
                raise ConfigValidationError(f'{path} route file too large: {filename} (max 1 MB)')
            return yaml.load(data, Loader=_CaptureLoader)
        except FileNotFoundError as exc:
            raise ConfigValidationError(f'{path} route file not found: {filename}') from exc
        except (OSError, RuntimeError, yaml.YAMLError) as exc:
            raise ConfigValidationError(f'{path} cannot load route file {filename}: {exc}') from exc

    def resolve_route(self, route, path='route', map_name=None):
        """Return the validated inline route, with actor options overriding editor file defaults."""
        options = {'mode', 'loop', 'speed_kmh', 'waypoints'}
        check_fields(route, options | {'from_file'}, path)
        if 'from_file' in route:
            if 'waypoints' in route:
                raise ConfigValidationError(f'{path} cannot combine from_file and waypoints')
            data = self._load_route_file(route['from_file'], path)
            check_fields(data, options | {'map', 'metadata'}, f"{path} ({route['from_file']})")
            defaults = {k: v for k, v in data.items() if k in options}
            if route.get('mode') == 'disabled':
                defaults.pop('speed_kmh', None)
            route = defaults | {k: v for k, v in route.items() if k != 'from_file'}
            if 'map' in data and route.get('mode', 'strict') == 'strict':
                expected = data['map']
                if not isinstance(expected, str) or not expected.strip():
                    raise ConfigValidationError(f'{path} file must specify a non-empty map name')
                if map_name and expected.rsplit('/', 1)[-1] != map_name.rsplit('/', 1)[-1]:
                    raise ConfigValidationError(f'{path} map {expected!r} differs from recording.map {map_name!r}')

        mode = route.get('mode', 'strict')
        if mode not in ('strict', 'disabled'):
            raise ConfigValidationError(f'{path}.mode must be strict or disabled')
        if 'speed_kmh' in route:
            number(route['speed_kmh'], f'{path}.speed_kmh', minimum=0)
            if mode != 'strict':
                raise ConfigValidationError(f'{path}.speed_kmh requires strict waypoint following')
        if 'loop' in route and not isinstance(route['loop'], bool):
            raise ConfigValidationError(f'{path}.loop must be a boolean')
        if mode == 'strict' or 'waypoints' in route:
            waypoints = route.get('waypoints')
            if not isinstance(waypoints, list) or len(waypoints) < 2:
                raise ConfigValidationError(f'{path}.waypoints requires at least 2 waypoints')
            for i, waypoint in enumerate(waypoints):
                waypoint_path = f'{path}.waypoints[{i}]'
                check_fields(waypoint, set('xyz'), waypoint_path)
                for axis in 'xyz':
                    number(waypoint.get(axis), f'{waypoint_path}.{axis}')
        return route

    def _validate_sensors(self, sensors: list, actor_index: int, config_path: str):
        """Validate sensor configurations"""
        if not isinstance(sensors, list):
            raise ConfigValidationError(
                f"Actor {actor_index} sensors must be a list in {config_path}"
            )

        names = set()
        for j, sensor in enumerate(sensors):
            path = f'actors[{actor_index}].sensors[{j}]'
            if not isinstance(sensor, dict):
                raise ConfigValidationError(f'{path} must be a mapping')
            if 'type' not in sensor:
                raise ConfigValidationError(
                    f'{path}.type is required in {config_path}'
                )

            sensor_type = sensor['type']
            if not isinstance(sensor_type, str) or sensor_type not in self.VALID_SENSOR_TYPES:
                raise ConfigValidationError(
                    f"{path}.type: invalid sensor type '{sensor_type}'. "
                    f"Valid types: {self.VALID_SENSOR_TYPES} in {config_path}"
                )

            if 'name' not in sensor:
                raise ConfigValidationError(
                    f'{path}.name is required in {config_path}'
                )

            if 'spawn_point' not in sensor:
                raise ConfigValidationError(
                    f'{path}.spawn_point is required in {config_path}'
                )

            name = sensor['name']
            check_name(name, path + '.name')
            if name in names:
                raise ConfigValidationError(f'{path}.name duplicates {name!r} in actors[{actor_index}]')
            names.add(name)
            _check_pose(sensor['spawn_point'], path + '.spawn_point')

            # Both profile syntaxes produce one flat configuration for spawning and metadata.
            if 'attributes' in sensor:
                attributes = sensor['attributes']
                if not isinstance(attributes, dict):
                    raise ConfigValidationError(f"Sensor {sensor['name']}: attributes must be a mapping")
                if any(not isinstance(key, str) for key in attributes):
                    raise ConfigValidationError(f"Sensor {sensor['name']}: attribute keys must be strings")
                duplicates = attributes.keys() & sensor.keys()
                if duplicates:
                    raise ConfigValidationError(f"Sensor {sensor['name']}: duplicate fields {sorted(duplicates)}")
                del sensor['attributes']
                sensor.update(attributes)

            fields = set(self.SENSOR_ATTRIBUTES[sensor_type]) | {'type', 'name', 'spawn_point'}
            check_fields(sensor, fields, path)
            if sensor_type in RT_TYPES:
                rt_lens_attributes(sensor)

        # Raw sidecars and primary files share the same per-actor CSV.
        for sensor in sensors:
            name = sensor['name']
            if sensor['type'] in RAW_TYPES and f'{name}_raw' in names:
                raise ConfigValidationError(
                    f"actors[{actor_index}].sensors: {name!r} and '{name}_raw' both write "
                    f"'{name}_raw_file' in sensor_index.csv. Rename one sensor."
                )

    def list_profiles(self) -> list:
        """
        List all available configuration profiles

        Returns:
            List of profile names (without .yaml extension)
        """
        if not self.profiles_dir.exists():
            return []

        profiles = []
        for yaml_file in self.profiles_dir.glob('*.yaml'):
            profiles.append(yaml_file.stem)

        return sorted(profiles)

    def get_config(self) -> Optional[Dict[str, Any]]:
        """Get the currently loaded configuration"""
        return self.config


# Convenience function for simple usage
def load_config(profile_or_path: str, config_root: Optional[str] = None) -> Dict[str, Any]:
    """
    Load configuration from profile name or file path

    Args:
        profile_or_path: Profile name or path to YAML file
        config_root: Optional config root directory

    Returns:
        Configuration dictionary
    """
    manager = ConfigManager(config_root)

    # Check if it's a file path
    if os.path.exists(profile_or_path):
        return manager.load_config(profile_or_path)

    # Try as profile name
    return manager.load_profile(profile_or_path)
