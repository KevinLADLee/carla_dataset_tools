"""Shared logging configuration for colored console output and log files."""

import logging
import sys
from pathlib import Path
from typing import Optional


class LogColors:
    RESET = "\033[0m"
    GRAY, RED, GREEN, YELLOW, BLUE, MAGENTA, CYAN = (
        f"\033[{code}m" for code in range(90, 97)
    )


class ColoredFormatter(logging.Formatter):
    COLORS = dict(
        DEBUG=LogColors.CYAN,
        INFO=LogColors.GREEN,
        WARNING=LogColors.YELLOW,
        ERROR=LogColors.RED,
        CRITICAL=LogColors.MAGENTA,
    )

    def format(self, record):
        level = record.levelname
        if not (
            hasattr(sys.stdout, "isatty")
            and sys.stdout.isatty()
            and level in self.COLORS
        ):
            return super().format(record)
        try:
            record.levelname = f"{self.COLORS[level]}{level}{LogColors.RESET}"
            return super().format(record)
        finally:
            record.levelname = level  # Preserve the level for other handlers.


def _add_handlers(logger, level, console_output, log_file):
    prefix, datefmt = "%(asctime)s - %(name)s - %(levelname)s - ", "%Y-%m-%d %H:%M:%S"
    if console_output:
        console = logging.StreamHandler(sys.stdout)
        console.setLevel(level)
        console.setFormatter(ColoredFormatter(prefix + "%(message)s", datefmt=datefmt))
        logger.addHandler(console)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file = logging.FileHandler(log_file, encoding="utf-8")
        file.setLevel(logging.DEBUG)
        details = "%(filename)s:%(lineno)d - %(funcName)s() - %(message)s"
        file.setFormatter(logging.Formatter(prefix + details, datefmt=datefmt))
        logger.addHandler(file)


def setup_logger(
    name: str = "carla_dataset_tools",
    log_file: Optional[str] = None,
    level: int = logging.INFO,
    console_output: bool = True,
) -> logging.Logger:
    """Set the log level and add console or file handlers only if none exist."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        _add_handlers(logger, level, console_output, log_file)
    return logger


_default_logger = None


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Use get_logger(__name__) for a module or get_logger() for the default logger."""
    global _default_logger
    if name:
        return logging.getLogger(name)
    if _default_logger is None:
        _default_logger = setup_logger()
    return _default_logger


def configure_global_logging(level: int = logging.INFO, log_file: Optional[str] = None):
    """Replace root handlers so all child loggers inherit the application settings."""
    global _default_logger
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()
    _add_handlers(root, level, True, log_file)
    _default_logger = root


def debug(msg: str):
    get_logger().debug(msg)


def info(msg: str):
    get_logger().info(msg)


def warning(msg: str):
    get_logger().warning(msg)


def error(msg: str):
    get_logger().error(msg)


def critical(msg: str):
    get_logger().critical(msg)
