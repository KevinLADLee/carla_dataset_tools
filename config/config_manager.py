"""Load and validate capture YAML for CARLA Dataset Tools."""

import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from config import sensor_catalog, traffic
from config.capture import CaptureRequest
from config.traffic import walker_name as walker_name
from config.validation import (
    ConfigValidationError,
    boolean,
    check_fields,
    check_name,
    check_seed,
    check_xyz,
    number,
    require,
)


class _CaptureLoader(yaml.SafeLoader):
    """Reject silent overwrites before PyYAML flattens template merges."""

    def compose_mapping_node(self, anchor):
        node, seen = super().compose_mapping_node(anchor), {}
        for key, _ in node.value:
            if not isinstance(key, yaml.ScalarNode):
                continue  # SafeLoader handles invalid compound keys.
            token = key.tag, key.value
            if token in seen:
                raise yaml.constructor.ConstructorError(
                    "first occurrence",
                    seen[token],
                    f"duplicate configuration key {key.value!r}",
                    key.start_mark,
                )
            seen[token] = key.start_mark
        return node


def _read_limited(path, limit, error):
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    require(len(data) <= limit, error)
    return data


def _check_pose(value, path):
    check_fields(value, {"x", "y", "z", "roll", "pitch", "yaw"}, path)
    for key, coord in value.items():
        number(coord, f"{path}.{key}")


def traffic_seed(config):
    return traffic.vehicle_population(config).seed


def pedestrian_seed(config):
    return traffic.pedestrian_population(config).seed


def with_actor_names(config):
    """Assign stable output directory names before creating either actors or their manifest."""
    actors = config.get("actors", [])
    # An explicit name can occur after an unnamed actor in YAML. Reserve all
    # explicit names first, including names that resemble generated ones.
    reserved = {a["name"] for a in actors if "name" in a}
    world_names = ("others.world", "others.world_0", "others.world_objects")
    resolved = []
    generated = False
    for position, actor in enumerate(actors, 1):
        if actor.get("name") in world_names:
            raise ConfigValidationError(
                f"actors[{position - 1}].name {actor['name']!r} is reserved for world snapshots"
            )
        if "name" not in actor:
            generated = True
            prefix = actor["type"]
            if prefix.startswith("infrastructure"):
                prefix = "others.infrastructure"
            check_name(prefix, f"actors[{position - 1}].type")
            suffix = position
            while (name := f"{prefix}_{suffix}") in reserved:
                suffix += 1
            reserved.add(name)
            actor = dict(actor, name=name)
        resolved.append(actor)
    return dict(config, actors=resolved) if generated else config


def reject_scene_probes(config):
    """Reject obsolete fields for new YAML and in-memory capture requests."""
    if isinstance(config, dict) and "occlusion" in config:
        raise ConfigValidationError(
            "Remove 'occlusion' from the capture YAML. For visibility checks use tools/occlusion_qa.py record."
        )


class ConfigManager:
    SENSOR_ATTRIBUTES = sensor_catalog.SENSOR_ATTRIBUTES
    VALID_SENSOR_TYPES = set(SENSOR_ATTRIBUTES)
    VALID_WEATHER_PRESETS = {
        "Default",
        "DustStorm",
        "MidRainyNoon",
        "MidRainSunset",
        "MidRainyNight",
    } | {
        weather + time
        for weather in ("Clear", "Cloudy", "Wet", "WetCloudy", "SoftRain", "HardRain")
        for time in ("Noon", "Sunset", "Night")
    }
    REQUIRED_KEYS = {
        "recording": ["frame_total", "frame_step", "map"],
        "world_settings": [
            "synchronous_mode",
            "fixed_delta_seconds",
            "substepping",
            "max_substep_delta_time",
            "max_substeps",
        ],
        "actors": [],
    }
    MAX_CONFIG_SIZE = 10 * 1024 * 1024

    def __init__(self, config_root: str | None = None):
        """Use the project's config directory unless a custom root is supplied."""
        self.config_root = (
            Path(__file__).parent if config_root is None else Path(config_root)
        )
        self.profiles_dir = self.config_root / "profiles"
        self.config = self.source_bytes = None

    def load_request(
        self, path=None, *, profile=None, expected_hash=None
    ) -> CaptureRequest:
        """Only named profiles consult CARLA_MAP. Only archived files may supply a digest."""
        if (path is None) == (profile is None):
            raise ValueError("Specify either a configuration path or a profile")
        if profile is not None:
            if expected_hash is not None:
                raise ValueError("Only archived files may supply a configuration hash")
            path = self.profiles_dir / f"{profile}.yaml"
            override = os.getenv("CARLA_MAP")
            if override is not None:
                print(f"Config override: map = {override} (from CARLA_MAP env)")
            return self._load_file(path, config_source="profile", map_override=override)
        return self._load_file(Path(path), expected_hash=expected_hash)

    def load_profile(self, profile_name: str) -> dict:
        return self.load_request(profile=profile_name).config

    def load_config(self, config_path: str) -> dict:
        return self.load_request(config_path).config

    def publish(self, output, spec, *, original=None, freeze=False):
        """Validate staged YAML before atomic, no-overwrite publication. Optionally inline file-backed routes."""
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as tmp:
            stage = Path(tmp) / "capture.yaml"

            def validate(data=None):
                if data is None:
                    text = yaml.safe_dump(spec, sort_keys=False, allow_unicode=True)
                    data = text.encode()
                stage.write_bytes(data)
                return self.load_request(stage)

            request = validate(original)
            if freeze:
                # Use the validated route, preserving other source fields and YAML aliases.
                changed = False
                for actor, resolved in zip(
                    spec["actors"], request.config["actors"], strict=True
                ):
                    if "from_file" in actor.get("route", {}):
                        actor["route"] = resolved["route"]
                        changed = True
                if changed:
                    request = validate()
            os.link(stage, output)
            return request

    def load_recording(self, directory, *, manifest=None):
        """Resolve archived settings against the reader's manifest snapshot, never the live environment."""
        self.config = self.source_bytes = None
        root = Path(directory)
        if manifest is None:
            manifest = json.loads((root / "dataset_info.json").read_text())
        path, digest = root / "capture.yaml", manifest.get("config_sha256")
        if "resolved_config_file" in manifest or "resolved_config_sha256" in manifest:
            path = root / "capture.resolved.yaml"
            require(
                manifest.get("resolved_config_file") == path.name,
                f"{root}: unexpected resolved configuration filename",
            )
            digest = manifest.get("resolved_config_sha256")
            require(digest, f"{path}: missing configuration hash")
        source = manifest.get("config_source", "file")
        overrides = manifest.get("config_overrides", {}) if source == "profile" else {}
        override = overrides.get("recording.map")
        return self._load_file(
            path, config_source=source, map_override=override, expected_hash=digest
        ).config

    def _load_file(
        self,
        config_path,
        *,
        config_source="file",
        map_override=None,
        expected_hash=None,
    ):
        self.config = self.source_bytes = None
        source = _read_limited(
            config_path,
            self.MAX_CONFIG_SIZE,
            f"Configuration file too large: {config_path}",
        )
        if expected_hash is not None:
            digest = hashlib.sha256(source).hexdigest()
            require(
                digest == expected_hash, f"{config_path}: configuration hash mismatch"
            )
        try:
            config = yaml.load(source, Loader=_CaptureLoader)
        except yaml.YAMLError as exc:
            raise ConfigValidationError(
                f"Failed to parse YAML configuration {config_path}: {exc}"
            ) from exc
        require(
            isinstance(config, dict),
            f"{config_path} must contain a configuration mapping",
        )
        if map_override is not None and isinstance(config.get("recording"), dict):
            config["recording"]["map"] = map_override
        # Legacy archived probes must survive manifest comparison, but not new requests.
        scene = config
        if expected_hash is not None and "occlusion" in config:
            scene = config.copy()
            scene.pop("occlusion")
        self.config = self._validate_config(scene, str(config_path))
        if scene is not config:
            self.config = dict(config, actors=self.config["actors"])
        self.source_bytes = source
        return CaptureRequest(self.config, source, config_source, map_override)

    def _validate_config(self, config: dict, config_path: str):
        """Raise ConfigValidationError on invalid capture structure or settings."""
        reject_scene_probes(config)
        optional = {
            "spectator",
            "sensor_templates",
            "other_vehicles",
            "pedestrians",
            "traffic_lights",
        }
        check_fields(config, self.REQUIRED_KEYS.keys() | optional, config_path)
        optional_fields = {
            "recording": {"weather", "seed", "index_segment_frames"},
            "world_settings": {"vehicle_stabilization"},
        }
        for section, required in self.REQUIRED_KEYS.items():
            require(
                section in config,
                f"Missing required section '{section}' in {config_path}",
            )
            if required:
                fields = config[section]
                check_fields(fields, set(required) | optional_fields[section], section)
                for key in required:
                    require(
                        key in fields,
                        f"Missing required key '{section}.{key}' in {config_path}",
                    )
        recording = config["recording"]
        if "seed" in recording:
            check_seed(recording["seed"], "recording.seed")
        self._validate_recording_settings(recording, config_path)
        self._validate_world_settings(config["world_settings"], config_path)
        spectator = config.get("spectator")
        if spectator is not None:
            _check_pose(spectator, "spectator")
            for key in "xyz":
                require(key in spectator, f"spectator.{key} is required")
        self._validate_actors(config["actors"], config_path, recording["map"])
        resolved = with_actor_names(config)
        traffic.validate_traffic(resolved)
        self._validate_sampling(config)
        return resolved

    @staticmethod
    def _validate_sampling(config):
        # The frame barrier expects every periodic stream on every saved world step.
        delta = config["world_settings"]["fixed_delta_seconds"]
        step = config["recording"]["frame_step"]
        for i, actor in enumerate(config["actors"]):
            for j, sensor in enumerate(actor.get("sensors", [])):
                if "sensor_tick" not in sensor:
                    continue
                tick = sensor["sensor_tick"]
                path = f"actors[{i}].sensors[{j}].sensor_tick"
                number(tick, path, minimum=0)
                if tick <= delta or sensor["type"] in sensor_catalog.MESSAGE_TYPES:
                    continue
                # A slower sensor must be able to produce all requested saved frames.
                steps = tick / delta
                period = round(steps)
                if not math.isclose(steps, period) or step % period:
                    raise ConfigValidationError(
                        f"{path} ({tick} seconds) cannot align to a {delta * step}-second recording interval"
                    )

    def _validate_recording_settings(self, recording: dict, config_path: str):
        for key in ("frame_total", "frame_step"):
            number(recording.get(key), f"recording.{key}", integer=True, minimum=1)
        if "index_segment_frames" in recording:
            number(
                recording["index_segment_frames"],
                "recording.index_segment_frames",
                integer=True,
                minimum=1,
            )
        map_name = recording["map"]
        # Installed content packs determine map availability at connection time.
        require(
            isinstance(map_name, str) and map_name.strip(),
            f"Expected a non-empty map name in {config_path}",
        )
        weather = recording.get("weather")
        if weather is not None and (
            not isinstance(weather, str) or weather not in self.VALID_WEATHER_PRESETS
        ):
            raise ConfigValidationError(
                f"Invalid recording.weather preset '{weather}' in {config_path}.\n"
                f"Available presets: {sorted(self.VALID_WEATHER_PRESETS)}"
            )

    def _validate_world_settings(self, world_settings: dict, config_path: str):
        settings = world_settings
        for key in ("synchronous_mode", "substepping"):
            boolean(settings[key], f"world_settings.{key}")
        require(
            settings["synchronous_mode"],
            "world_settings.synchronous_mode must be true for synchronized recording",
        )
        delta = settings["fixed_delta_seconds"]
        number(delta, "world_settings.fixed_delta_seconds")
        require(
            0 < delta <= 0.1,
            "world_settings.fixed_delta_seconds must be in (0, 0.1] seconds",
        )

        substeps = ("max_substep_delta_time", "max_substeps")
        for key in substeps:
            number(
                settings[key],
                f"world_settings.{key}",
                integer=key == "max_substeps",
                minimum=0,
            )
        if "vehicle_stabilization" in settings:
            path = "world_settings.vehicle_stabilization"
            stabilization = settings["vehicle_stabilization"]
            check_fields(stabilization, {"init_tick_num"}, path)
            ticks = stabilization.get("init_tick_num", 5)
            number(ticks, path + ".init_tick_num", integer=True, minimum=0)
        if not settings["substepping"]:
            return
        for key in substeps:
            require(
                settings[key] > 0,
                f"{key} must be > 0 when substepping is enabled in {config_path}",
            )
        # A simulation tick must fit entirely inside the physics substeps.
        capacity = settings["max_substep_delta_time"] * settings["max_substeps"]
        require(
            delta <= capacity,
            f"fixed_delta_seconds ({delta}) must be <= "
            f"max_substep_delta_time * max_substeps ({capacity}) in {config_path}",
        )

    _validate_pedestrians = staticmethod(traffic.validate_pedestrians)

    def _validate_actors(self, actors: list, config_path: str, map_name=None):
        require(isinstance(actors, list), f"'actors' must be a list in {config_path}")
        identity = {"type", "name", "role", "spawn_point", "sensors"}
        allowed = identity | {"route", "parked", "tm_speed_kmh"}
        names = set()
        for i, actor in enumerate(actors):
            path = f"actors[{i}]"
            check_fields(actor, allowed, path)
            if "spawn_point" in actor:
                spawn = actor["spawn_point"]
                if isinstance(spawn, dict):
                    _check_pose(spawn, path + ".spawn_point")
                else:
                    number(spawn, path + ".spawn_point", minimum=0, integer=True)
            actor_type = actor.get("type")
            vehicle = isinstance(actor_type, str) and actor_type.startswith("vehicle.")
            if "tm_speed_kmh" in actor:
                number(actor["tm_speed_kmh"], path + ".tm_speed_kmh", minimum=0)
                if not vehicle or "route" in actor or actor.get("parked"):
                    raise ConfigValidationError(
                        f"{path}.tm_speed_kmh requires a Traffic Manager vehicle"
                    )
            if "parked" in actor and (
                type(actor["parked"]) is not bool
                or not vehicle
                or (actor["parked"] and "route" in actor)
            ):
                raise ConfigValidationError(
                    f"{path}.parked requires a vehicle and is exclusive with an active route"
                )
            if not isinstance(actor_type, str) or not (
                actor_type.startswith(("vehicle.", "infrastructure."))
                or actor_type == "infrastructure"
            ):
                raise ConfigValidationError(
                    f"{path}.type must be a vehicle blueprint or infrastructure"
                )
            if "name" in actor:
                name = actor["name"]
                check_name(
                    name, path + ".name", seen=names, duplicate=f"actor {name!r}"
                )
            require("spawn_point" in actor, f"{path}.spawn_point is required")
            if "route" in actor:
                require(vehicle, f"{path}.route requires a vehicle")
                # Freeze file-backed routes before spawning, retaining source_bytes verbatim.
                actor["route"] = self.resolve_route(
                    actor["route"], path + ".route", map_name
                )
            if "sensors" in actor:
                self._validate_sensors(actor["sensors"], i, config_path)

    def _load_route_file(self, filename, path):
        require(
            isinstance(filename, str) and filename.strip() and "\x00" not in filename,
            f"{path}.from_file must be a filename",
        )
        relative = Path(filename)
        if relative.is_absolute() or ".." in relative.parts:
            raise ConfigValidationError(
                f"{path}.from_file path traversal detected: {filename}"
            )
        try:
            directory = (self.config_root.parent / "routes").resolve()
            source = (directory / relative).resolve(strict=True)
            if not source.is_relative_to(directory) or not source.is_file():
                raise ConfigValidationError(
                    f"{path}.from_file must be a file within routes/: {filename}"
                )
            data = _read_limited(
                source, 1024**2, f"{path} route file too large: {filename} (max 1 MB)"
            )
            return yaml.load(data, Loader=_CaptureLoader)
        except FileNotFoundError as exc:
            raise ConfigValidationError(
                f"{path} route file not found: {filename}"
            ) from exc
        except (OSError, RuntimeError, yaml.YAMLError) as exc:
            raise ConfigValidationError(
                f"{path} cannot load route file {filename}: {exc}"
            ) from exc

    def resolve_route(self, route, path="route", map_name=None):
        """Return the validated inline route, with actor options overriding editor file defaults."""
        options = {"mode", "loop", "speed_kmh", "waypoints"}
        check_fields(route, options | {"from_file"}, path)
        if "from_file" in route:
            require(
                "waypoints" not in route,
                f"{path} cannot combine from_file and waypoints",
            )
            data = self._load_route_file(route["from_file"], path)
            check_fields(
                data, options | {"map", "metadata"}, f"{path} ({route['from_file']})"
            )
            defaults = {k: v for k, v in data.items() if k in options}
            if route.get("mode") == "disabled":
                defaults.pop("speed_kmh", None)
            route = defaults | {k: v for k, v in route.items() if k != "from_file"}
            if "map" in data and route.get("mode", "strict") == "strict":
                expected = data["map"]
                require(
                    isinstance(expected, str) and expected.strip(),
                    f"{path} file must specify a non-empty map name",
                )
                if (
                    map_name
                    and expected.rsplit("/", 1)[-1] != map_name.rsplit("/", 1)[-1]
                ):
                    raise ConfigValidationError(
                        f"{path} map {expected!r} differs from recording.map {map_name!r}"
                    )
        mode = route.get("mode", "strict")
        require(
            mode in ("strict", "disabled"), f"{path}.mode must be strict or disabled"
        )
        if "speed_kmh" in route:
            number(route["speed_kmh"], f"{path}.speed_kmh", minimum=0)
            require(
                mode == "strict", f"{path}.speed_kmh requires strict waypoint following"
            )
        boolean(route.get("loop", False), f"{path}.loop")
        if mode == "strict" or "waypoints" in route:
            waypoints = route.get("waypoints")
            require(
                isinstance(waypoints, list) and len(waypoints) >= 2,
                f"{path}.waypoints requires at least 2 waypoints",
            )
            for i, waypoint in enumerate(waypoints):
                check_xyz(waypoint, f"{path}.waypoints[{i}]")
        return route

    def _validate_sensors(self, sensors: list, actor_index: int, config_path: str):
        require(
            isinstance(sensors, list),
            f"Actor {actor_index} sensors must be a list in {config_path}",
        )
        names, prefix = set(), f"actors[{actor_index}]"
        for j, sensor in enumerate(sensors):
            path = f"{prefix}.sensors[{j}]"
            require(isinstance(sensor, dict), f"{path} must be a mapping")
            for field in ("type", "name", "spawn_point"):
                require(field in sensor, f"{path}.{field} is required in {config_path}")
            sensor_type = sensor["type"]
            if (
                not isinstance(sensor_type, str)
                or sensor_type not in self.VALID_SENSOR_TYPES
            ):
                raise ConfigValidationError(
                    f"{path}.type: invalid sensor type '{sensor_type}'. "
                    f"Valid types: {self.VALID_SENSOR_TYPES} in {config_path}"
                )
            name = sensor["name"]
            check_name(
                name, path + ".name", seen=names, duplicate=f"{name!r} in {prefix}"
            )
            _check_pose(sensor["spawn_point"], path + ".spawn_point")
            # Both profile syntaxes produce one flat configuration for spawning and metadata.
            if "attributes" in sensor:
                attributes = sensor["attributes"]
                require(
                    isinstance(attributes, dict),
                    f"Sensor {name}: attributes must be a mapping",
                )
                if any(not isinstance(key, str) for key in attributes):
                    raise ConfigValidationError(
                        f"Sensor {name}: attribute keys must be strings"
                    )
                duplicates = attributes.keys() & sensor.keys()
                if duplicates:
                    raise ConfigValidationError(
                        f"Sensor {name}: duplicate fields {sorted(duplicates)}"
                    )
                sensor.update(sensor.pop("attributes"))
            allowed = set(self.SENSOR_ATTRIBUTES[sensor_type])
            check_fields(sensor, allowed | {"type", "name", "spawn_point"}, path)
            if sensor_type in sensor_catalog.RT_TYPES:
                sensor_catalog.rt_lens_attributes(sensor)
        # Raw sidecars and primary files share the same per-actor CSV.
        for sensor in sensors:
            name = sensor["name"]
            if sensor["type"] in sensor_catalog.RAW_TYPES and f"{name}_raw" in names:
                raise ConfigValidationError(
                    f"{prefix}.sensors: {name!r} and '{name}_raw' both write "
                    f"'{name}_raw_file' in sensor_index.csv. Rename one sensor."
                )

    def list_profiles(self) -> list:
        return sorted(path.stem for path in self.profiles_dir.glob("*.yaml"))

    def get_config(self) -> dict | None:
        return self.config


def load_config(profile_or_path: str, config_root: str | None = None) -> dict:
    """Load an existing YAML path, otherwise resolve a profile under config_root."""
    manager = ConfigManager(config_root)
    load = (
        manager.load_config if os.path.exists(profile_or_path) else manager.load_profile
    )
    return load(profile_or_path)
