"""Safe CSV writing, validation and inspection for sensor data recording."""

import csv
import logging
import os
import tempfile
from typing import Any, Dict, List, Optional


def ensure_directory_exists(directory: str) -> bool:
    """Create the directory if needed and check whether it is writable."""
    try:
        os.makedirs(directory, exist_ok=True)
        # Do not truncate a user's .write_test or race another writer.
        with tempfile.TemporaryFile(dir=directory):
            return True
    except OSError as exc:
        logging.error(f"Failed to access directory {directory}: {exc}")
        return False


def _open_existing(path, flags):
    """An append must fail if a previously committed CSV disappeared."""
    return os.open(path, flags & ~os.O_CREAT)


def _writer(stream, fieldnames, mode):
    writer = csv.DictWriter(stream, fieldnames=fieldnames)
    if mode == "w":
        writer.writeheader()
    return writer


def safe_append_to_csv(
    csv_path: str,
    fieldnames: List[str],
    data: Dict[str, Any],
    is_first_write: bool,
    logger_name: str = None,
) -> Dict[str, Any]:
    """Append one row, creating the header only on first write. Return success, filename and details."""
    logger = logging.getLogger(logger_name or __name__)
    directory, filename = os.path.split(csv_path)
    if not data:
        return dict(
            success=False, error="No data provided for CSV write", file=filename
        )
    if is_first_write and directory and not ensure_directory_exists(directory):
        return dict(
            success=False, error=f"Cannot access directory: {directory}", file=filename
        )
    mode = "w" if is_first_write else "a"
    try:
        with open(
            csv_path,
            mode,
            newline="",
            encoding="utf-8",
            opener=None if is_first_write else _open_existing,
        ) as stream:
            writer = _writer(stream, fieldnames, mode)
            if not is_first_write and stream.tell() == 0:
                raise OSError("Cannot append to an empty CSV without its header")
            writer.writerow(data)
        logger.debug(f"Successfully appended data to {filename}")
        return dict(success=True, file=filename, rows_written=1, mode=mode)
    except OSError as exc:
        error = f"File I/O error writing to {csv_path}: {exc}"
    except csv.Error as exc:
        error = f"CSV formatting error writing to {csv_path}: {exc}"
    except Exception as exc:
        error = f"Unexpected error writing to {csv_path}: {exc}"
    logger.error(error)
    return dict(success=False, error=error, file=filename)


def create_csv_writer(
    csv_path: str, fieldnames: List[str], mode: str = "w", logger_name: str = None
) -> Optional[csv.DictWriter]:
    """Open a CSV writer, writing the header in 'w' mode. Log errors and return None on failure."""
    logger = logging.getLogger(logger_name or __name__)
    directory = os.path.dirname(csv_path)
    if directory and not ensure_directory_exists(directory):
        logger.error(f"Cannot access directory for CSV file: {directory}")
        return None
    try:
        return _writer(
            open(csv_path, mode, newline="", encoding="utf-8"), fieldnames, mode
        )
    except (OSError, csv.Error) as exc:
        logger.error(f"Failed to create CSV writer for {csv_path}: {exc}")
        return None


def validate_csv_data(data: Dict[str, Any], fieldnames: List[str]) -> Dict[str, Any]:
    """Reject missing CSV fields and report extra fields without rejecting them."""
    if not isinstance(data, dict):
        return dict(valid=False, error="Data must be a dictionary")
    missing = [field for field in fieldnames if field not in data]
    if missing:
        return dict(
            valid=False,
            error=f"Missing required fields: {missing}",
            missing_fields=missing,
        )
    extra = [field for field in data if field not in fieldnames]
    return dict(valid=True, extra_fields=extra or None, field_count=len(data))


def get_csv_file_info(csv_path: str) -> Dict[str, Any]:
    """Report CSV existence, byte size, header and data row count, or the read error."""
    if not os.path.exists(csv_path):
        return dict(exists=False, path=csv_path)
    try:
        size = os.stat(csv_path).st_size
        with open(csv_path, encoding="utf-8") as stream:
            reader = csv.reader(stream)
            header, count = next(reader, None), sum(1 for _ in reader)
        return dict(
            exists=True,
            path=csv_path,
            size_bytes=size,
            row_count=count,
            has_header=header is not None,
            header_fields=header,
        )
    except Exception as exc:
        return dict(exists=True, path=csv_path, error=str(exc))
