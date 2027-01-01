"""CARLA 1.0 blueprint attributes and shared recording layout, independent of the simulator."""

import json
from pathlib import Path
from types import MappingProxyType

from config.validation import ConfigValidationError

SENSOR_ATTRIBUTES = json.loads(
    Path(__file__).with_name("sensor_attributes_1_0.json").read_text(encoding="utf-8")
)["blueprints"]
RT_RGB = "sensor.camera.rt_lens"
RT_DISTANCE = "sensor.camera.rt_lens_distance"
RT_INSTANCE = "sensor.camera.rt_lens_instance"
RT_TYPES = frozenset({RT_RGB, RT_DISTANCE, RT_INSTANCE})
RT_DISTANCE_NPY_FORMAT = dict(
    file_format="npy",
    encoding="float32",
    units="m",
    quantity="ray_distance",
    miss_value=100000.0,
)
RT_DISTANCE_FORMAT = dict(
    RT_DISTANCE_NPY_FORMAT,
    file_format="zst",
    compression="zstd",
    level=1,
    version=1,
    prediction="uint32_horizontal_delta",
    byte_order="little",
    payload="npy_uint8_4hw",
    frame_checksum=True,
    raw_digest="sha256",
)
RT_INSTANCE_FORMAT = dict(
    file_format="png",
    encoding="bgra8",
    compression="lossless",
    bit_depth=32,
    class_channel="R",
    instance_high_byte="B",
    instance_low_byte="G",
    instance_scope="episode",
    miss_class=11,
    miss_instance=65535,
)
# Only IMU and GNSS point their primary index column at append-only CSVs.
PRIMARY_TABLES = MappingProxyType(
    {"sensor.other.imu": "imu_data.csv", "sensor.other.gnss": "gnss_data.csv"}
)
# Radios write a per-frame JSON payload (possibly empty) plus a summary row.
SUMMARY_TABLES = MappingProxyType(
    {
        "sensor.other.v2x": "v2x_summary.csv",
        "sensor.other.v2x_custom": "v2x_custom_summary.csv",
    }
)
AGGREGATE_TABLES = MappingProxyType({**PRIMARY_TABLES, **SUMMARY_TABLES})
MESSAGE_TYPES = frozenset(SUMMARY_TABLES)
RAW_TYPES = frozenset(
    {"sensor.camera.semantic_segmentation", "sensor.camera.optical_flow"}
)


def rt_lens_attributes(sensor):
    """Resolve render settings without mutating a request or its YAML aliases."""
    if sensor["type"] == RT_RGB:
        return {
            "samples_per_pixel": 64,
            "enable_denoiser": True,
            "post_process_profile": "AutomotiveHDR",
            **sensor,
        }
    # Distance and instance measure a single primary ray at each pixel centre.
    settings = {"samples_per_pixel": 1, "enable_denoiser": False}
    for key, required in settings.items():
        value = sensor.get(key, required)
        if type(value) is not type(required) or value != required:
            raise ConfigValidationError(
                f"{sensor['name']} ({sensor['type']}) requires {key}={required}"
            )
    return {**settings, **sensor}
