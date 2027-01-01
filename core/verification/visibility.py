"""Selection and integrity checks for optional physical visibility evidence."""

from config.config_manager import with_actor_names

from .checks import check


def target_types(actors, config):
    """Resolve only probe-eligible vehicles and named pedestrian crossings."""
    types = {a["name"]: a["type"] for a in actors if a["type"].startswith("vehicle.")}
    for crossing in config.get("pedestrians", {}).get("crossings", ()):
        types[crossing["name"]] = crossing.get("blueprint")
    return types


def validate_probes(config, groups):
    """Check explicit [camera, target, ...] groups against the resolved capture roster."""
    actors = with_actor_names(config)["actors"]
    cameras = {
        f"{a['name']}/{s['name']}"
        for a in actors
        for s in a.get("sensors", [])
        if s["type"] == "sensor.camera.instance_segmentation"
    }
    targets = target_types(actors, config)
    check(
        isinstance(groups, list) and groups,
        "Visibility probes require at least one camera",
    )
    seen = set()
    for group in groups:
        check(
            isinstance(group, list) and len(group) >= 2,
            "Expected an instance camera and named targets",
        )
        camera, *names = group
        check(
            isinstance(camera, str) and camera in cameras,
            f"Unknown instance camera {camera!r}",
        )
        check(camera not in seen, f"Duplicate probe camera {camera!r}")
        seen.add(camera)
        for name in names:
            check(
                isinstance(name, str) and name in targets,
                f"{camera}: unknown visibility target {name!r}",
            )
        check(len(names) == len(set(names)), f"{camera}: duplicate visibility target")
    return groups


def recorded_probes(config, manifest):
    """Check both manifest fields, including the original request in earlier CARLA 1.0 takes."""
    if (
        "occlusion" not in config
        and "visibility_probes" not in manifest
        and "visibility_reference" not in manifest
    ):
        return None
    check(
        manifest.get("visibility_reference") == "visibility_rays.jsonl",
        "Missing or invalid visibility reference",
    )
    groups = validate_probes(config, manifest.get("visibility_probes"))
    if "occlusion" in config:
        spec = config["occlusion"]
        check(
            isinstance(spec, dict)
            and set(spec) == {"cameras", "targets"}
            and spec["cameras"] == [group[0] for group in groups]
            and all(spec["targets"] == group[1:] for group in groups),
            "Visibility probes differ from request",
        )
    return groups
