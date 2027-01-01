"""Traffic settings shared by offline tools and the simulator. Inputs are never mutated."""

import math
import re
from dataclasses import dataclass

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

DEFAULT_CROSS_FACTOR = 0.2


@dataclass(frozen=True, slots=True)
class Population:
    """Resolved sampling parameters. Fixed entries are additional to the random count."""

    count: int
    fixed_count: int
    radius_m: float | None
    seed: int

    @property
    def requested(self):
        return self.fixed_count + self.count

    def contains(self, x, y, origin):
        """Check a random candidate in the same horizontal coordinate frame as the origin."""
        if self.radius_m is None:
            return True
        if origin is None:
            raise ValueError("radius_m requires a spawn origin")
        return math.hypot(x - origin.x, y - origin.y) <= self.radius_m


def _population(config, section, fixed):
    spec = config.get(section, {})
    seed = spec.get("seed", config.get("recording", {}).get("seed", 42))
    return Population(
        spec.get("count", 0), len(spec.get(fixed, ())), spec.get("radius_m"), seed
    )


def vehicle_population(config):
    return _population(config, "other_vehicles", "spawn_points")


def pedestrian_population(config):
    return _population(config, "pedestrians", "crossings")


def walker_name(index):
    """A stable name for a random walker, independent of CARLA actor IDs."""
    return f"walker_{index + 1:04d}"


def _check_population(spec, section, extra_fields):
    check_fields(spec, {"count", "radius_m", "seed"} | extra_fields, section)
    number(spec.get("count", 0), f"{section}.count", minimum=0, integer=True)
    if "radius_m" in spec:
        number(spec["radius_m"], f"{section}.radius_m", minimum=0, positive=True)
    if "seed" in spec:
        check_seed(spec["seed"], f"{section}.seed")


def validate_pedestrians(spec, settings):
    _check_population(spec, "pedestrians", {"cross_factor", "crossings"})
    require(settings["synchronous_mode"], "pedestrians requires synchronous_mode")
    factor = spec.get("cross_factor", DEFAULT_CROSS_FACTOR)
    number(factor, "pedestrians.cross_factor", minimum=0)
    require(factor <= 1, "pedestrians.cross_factor must be <= 1")
    crossings = spec.get("crossings", [])
    if not isinstance(crossings, list) or (not crossings and "count" not in spec):
        raise ConfigValidationError(
            "pedestrians requires count or a non-empty crossings list"
        )
    names = set()
    for i, crossing in enumerate(crossings):
        path = f"pedestrians.crossings[{i}]"
        check_fields(
            crossing, {"name", "blueprint", "start", "goal", "speed_mps"}, path
        )
        name = crossing.get("name")
        check_name(name, path + ".name", seen=names, duplicate=name)
        bp = crossing.get("blueprint")
        if not isinstance(bp, str) or not re.fullmatch(
            r"walker\.pedestrian\.[0-9]+", bp
        ):
            raise ConfigValidationError(
                f"{path}.blueprint must identify one walker.pedestrian blueprint"
            )
        for key in ("start", "goal"):
            check_xyz(crossing.get(key), f"{path}.{key}")
        require(
            not all(crossing["start"][k] == crossing["goal"][k] for k in "xy"),
            f"{path} needs distinct XY endpoints",
        )
        number(crossing.get("speed_mps"), path + ".speed_mps", minimum=0, positive=True)


def validate_traffic(config):
    """Validate traffic sections after resolving the names of the capture actors."""
    if "traffic_lights" in config:
        lights = config["traffic_lights"]
        times = ("red_time", "green_time", "yellow_time")
        check_fields(lights, {*times, "record_states"}, "traffic_lights")
        boolean(lights.get("record_states", False), "traffic_lights.record_states")
        if not lights or any(key in lights for key in times):
            for key in times:
                number(lights.get(key), f"traffic_lights.{key}", minimum=0)
    if "other_vehicles" in config:
        traffic = config["other_vehicles"]
        _check_population(traffic, "other_vehicles", {"spawn_points"})
        points = traffic.get("spawn_points", [])
        require(
            isinstance(points, list),
            "other_vehicles.spawn_points must be a list of map indices",
        )
        for i, point in enumerate(points):
            number(point, f"other_vehicles.spawn_points[{i}]", integer=True, minimum=0)
    if "pedestrians" in config:
        people = config["pedestrians"]
        validate_pedestrians(people, config["world_settings"])
        walkers = {p["name"] for p in people.get("crossings", [])}
        actors = {a["name"] for a in config["actors"]}
        for name in walkers & actors:
            raise ConfigValidationError(
                f"pedestrians.crossings duplicates actor name {name!r}"
            )
        # Check only the names in the request, even for a very large random population.
        count = people.get("count", 0)
        for name in walkers | actors:
            suffix = name.removeprefix("walker_")
            if suffix.isdecimal() and len(suffix) <= max(4, len(str(count))):
                index = int(suffix) - 1
                if 0 <= index < count and name == walker_name(index):
                    raise ConfigValidationError(
                        f"Random pedestrian duplicates actor name {name!r}"
                    )
    if not config["actors"] and any(
        "radius_m" in config.get(k, {}) for k in ("other_vehicles", "pedestrians")
    ):
        raise ConfigValidationError("radius_m requires an actors[0] spawn point")
