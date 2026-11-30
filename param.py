#!/usr/bin/python3
from pathlib import Path

# Project Root Path
ROOT_PATH = Path(__file__).parent.as_posix()
print("Project Root PATH: {}".format(ROOT_PATH))

RAW_DATA_PATH = "{}/{}".format(ROOT_PATH, 'raw_data')
DATASET_PATH = "{}/{}".format(ROOT_PATH, 'dataset')

# Wall-clock watchdog for a render tick and its periodic sensor callbacks.
FRAME_TIMEOUT_SECONDS = 120.0
