from pathlib import Path

ROOT_PATH = Path(__file__).parent.as_posix()
RAW_DATA_PATH, DATASET_PATH = f"{ROOT_PATH}/raw_data", f"{ROOT_PATH}/dataset"
# Wall-clock watchdog for a render tick and its periodic sensor callbacks.
FRAME_TIMEOUT_SECONDS = 120.0
