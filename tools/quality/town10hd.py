"""Town10HD comparison inputs and QA-only target selection."""

from pathlib import Path

from config.config_manager import ConfigManager

FLOW = Path(__file__).resolve().parents[2] / "config/examples/town10hd_flow.yaml"


def ego_vehicle(config):
    return next(actor for actor in config["actors"] if actor["name"] == "ego_vehicle")


def comparison_scene():
    """These experiments supply probes via CLI and pin the original YAML byte order."""
    config = ConfigManager().load_config(FLOW)
    del config["traffic_lights"]["record_states"]
    ego = ego_vehicle(config)
    ego["route"] = ego.pop("route")
    return config


def probe_groups(config):
    """Use the declared ego instance cameras, other named vehicles and all walkers."""
    try:
        ego = ego_vehicle(config)
    except StopIteration:
        raise ValueError(
            "Town10HD QA requires ego_vehicle or explicit --visibility-probes"
        ) from None
    names = [
        a["name"]
        for a in config["actors"]
        if a is not ego and a["type"].startswith("vehicle.")
    ]
    names += [p["name"] for p in config.get("pedestrians", {}).get("crossings", [])]
    return [
        [f"{ego['name']}/{sensor['name']}", *names]
        for sensor in ego.get("sensors", [])
        if sensor["type"] == "sensor.camera.instance_segmentation"
    ]
