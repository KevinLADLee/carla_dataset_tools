"""Validate the sampled traffic roster before joining it to committed world frames."""

import math
import re

from config.traffic import pedestrian_population, vehicle_population, walker_name

from .checks import check, finite_number


def _point(point, label):
    check(
        isinstance(point, dict) and all(finite_number(point.get(k)) for k in "xyz"),
        f"{label}: expected finite XYZ",
    )
    return tuple(point[k] for k in "xyz")


def _sampling(config, key, meta, population, minimum_attempts):
    check(
        type(meta.get("seed")) is int and meta["seed"] == population.seed,
        f"{key}: seed differs from request",
    )
    check(
        type(meta.get("attempts")) is int and meta["attempts"] >= minimum_attempts,
        f"{key}: too few spawn attempts",
    )
    radius = population.radius_m
    check(
        "radius_m" in meta
        and meta["radius_m"] == radius
        and type(meta["radius_m"]) is not bool,
        f"{key}: radius_m differs from request",
    )
    if not config["actors"]:
        check(
            radius is None and meta.get("origin") is None, f"{key}: unexpected origin"
        )
        return None
    origin = _point(meta.get("origin"), f"{key}.origin")
    anchor = config["actors"][0]["spawn_point"]
    # Map indices are resolved only on the server. Explicit positions can be checked offline.
    if isinstance(anchor, dict):
        check(
            math.dist(origin, [anchor.get(k, 0.0) for k in "xyz"]) < 0.005,
            f"{key}: origin differs from first configured spawn point",
        )
    return origin


def _start(actor, origin, radius, label):
    start = _point(actor.get("start"), f"{label}.start")
    if radius is not None:
        check(
            math.dist(start[:2], origin[:2]) <= radius + 1e-6,
            f"{label}: spawn outside radius_m",
        )
    return start


def _background(config, manifest):
    spec, population = config.get("other_vehicles", {}), vehicle_population(config)
    requested = population.requested
    if "background_traffic" not in manifest:
        # Early CARLA 1.0 recordings have counts only. Never downgrade a new request.
        sampled = (
            "radius_m" in spec
            or "seed" in spec
            or "count" in config.get("pedestrians", {})
        )
        check(not requested or not sampled, "Missing background_traffic roster")
        return []
    meta = manifest["background_traffic"]
    actors = meta.get("actors")
    check(
        requested and isinstance(actors, list) and len(actors) == requested,
        "Background traffic roster differs from request",
    )
    origin = _sampling(config, "other_vehicles", meta, population, requested)
    fixed, indices, ids = [], set(), []
    for actor in actors:
        index = actor.get("spawn_index")
        check(
            type(index) is int and index >= 0 and index not in indices,
            "Invalid or duplicate vehicle spawn_index",
        )
        indices.add(index)
        check(
            type(actor.get("random")) is bool
            and re.fullmatch(r"vehicle\.[\w.-]+", actor.get("blueprint", "")),
            f"Invalid background vehicle at spawn index {index}",
        )
        if not actor["random"]:
            fixed.append(index)
        _start(
            actor,
            origin,
            population.radius_m if actor["random"] else None,
            f"Background vehicle {index}",
        )
        ids.append(actor["actor_id"])
    check(
        fixed == spec.get("spawn_points", []),
        "Fixed background spawn points differ from request",
    )
    return ids


def _pedestrians(config, manifest):
    plan = config.get("pedestrians", {})
    crossings = {c["name"]: c["blueprint"] for c in plan.get("crossings", [])}
    population = pedestrian_population(config)
    count, total = population.count, population.requested
    if not total:
        check("pedestrians" not in manifest, "Unexpected pedestrians in manifest")
        return {}, []
    meta = manifest.get("pedestrians", {})
    actors = meta.get("actors", {})
    check(
        type(meta.get("requested")) is int
        and meta["requested"] == total
        and len(actors) == total
        and meta.get("trajectory_file") == "pedestrian_tracks.csv"
        and all(
            actors.get(name, {}).get("blueprint") == kind
            for name, kind in crossings.items()
        ),
        "Pedestrian manifest differs from request",
    )
    if count:
        check(
            type(meta.get("spawned")) is int and meta["spawned"] == total,
            "Pedestrian spawn count mismatch",
        )
        origin = _sampling(config, "pedestrians", meta, population, count)
        if "background_traffic" in manifest:
            check(
                meta.get("origin") == manifest["background_traffic"].get("origin"),
                "Traffic origins differ",
            )
        for crossing in plan.get("crossings", []):
            info = actors[crossing["name"]]
            check(
                all(
                    info.get(key) == crossing[key]
                    for key in ("start", "goal", "speed_mps")
                ),
                f"{crossing['name']}: configured crossing differs from request",
            )
        for i in range(count):
            name = walker_name(i)
            actor = actors.get(name, {})
            check(
                re.fullmatch(r"walker\.pedestrian\.[0-9]+", actor.get("blueprint", "")),
                f"{name}: missing walker or invalid blueprint",
            )
            start = _start(actor, origin, population.radius_m, name)
            goal, speed = (
                _point(actor.get("goal"), f"{name}.goal"),
                actor.get("speed_mps"),
            )
            check(
                start[:2] != goal[:2] and finite_number(speed) and speed > 0,
                f"{name}: invalid destination or speed",
            )
    return (
        {name: actor["actor_id"] for name, actor in actors.items()},
        [actor["controller_id"] for actor in actors.values()],
    )


def is_actor_id(value):
    """CARLA uses uint32 actor IDs. A static environment object can have a uint64 ID."""
    return type(value) is int and 0 < value < 2**32


def population_ids(config, manifest, vehicles):
    background = _background(config, manifest)
    walkers, controllers = _pedestrians(config, manifest)
    ids = [*vehicles.values(), *background, *walkers.values(), *controllers]
    check(all(is_actor_id(i) for i in ids), "Invalid traffic actor or controller ID")
    check(len(set(ids)) == len(ids), "Duplicate traffic actor or controller ID")
    return background, walkers
