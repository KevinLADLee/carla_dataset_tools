"""CARLA 1.0 blueprint attributes and shared recording layout, independent of the simulator."""

import json
from pathlib import Path
from types import MappingProxyType


SENSOR_ATTRIBUTES = json.loads(
    Path(__file__).with_name('sensor_attributes_1_0.json').read_text(encoding='utf-8')
)['blueprints']

# The default layout is one file per saved frame. Only these two sensors
# point their primary index column at an append-only CSV.
PRIMARY_TABLES = MappingProxyType({
    'sensor.other.imu': 'imu_data.csv',
    'sensor.other.gnss': 'gnss_data.csv',
})

# Radios write a per-frame JSON payload (possibly empty) plus a summary row.
SUMMARY_TABLES = MappingProxyType({
    'sensor.other.v2x': 'v2x_summary.csv',
    'sensor.other.v2x_custom': 'v2x_custom_summary.csv',
})
AGGREGATE_TABLES = MappingProxyType({**PRIMARY_TABLES, **SUMMARY_TABLES})
MESSAGE_TYPES = frozenset(SUMMARY_TABLES)
RAW_TYPES = frozenset({'sensor.camera.semantic_segmentation', 'sensor.camera.optical_flow'})
