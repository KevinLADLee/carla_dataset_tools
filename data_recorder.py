import argparse
import logging
from pathlib import Path

from config.config_manager import ConfigManager, ConfigValidationError
from core.logger import configure_global_logging, get_logger
from recorder.session import DataRecorder, RecorderOptions


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', metavar='H', default=RecorderOptions.host,
                        help='IP of the host server (default: %(default)s)')
    parser.add_argument('-p', '--port', metavar='P', default=RecorderOptions.port, type=int,
                        help='TCP port to listen to (default: %(default)s)')
    parser.add_argument('--tm-port', type=int, help='Traffic Manager port (external default 8000, managed RPC + 3)')
    parser.add_argument('--batch-token', help='Bind the recording to this unique scheduler attempt')
    parser.add_argument('--profile', default='default',
                        help='Configuration profile (default: default). List available profiles with tools/config_list.py')
    parser.add_argument('--config', help='Path to custom YAML configuration file (overrides --profile)')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose (DEBUG) logging')
    parser.add_argument('--log-file', help='Path to log file (optional)')
    parser.add_argument('--output-root', type=Path, help='Parent directory for a new recording')
    parser.add_argument('--visibility-probes', nargs='+', action='append', metavar='NAME',
                        help='Record first-hit physics rays per frame. Supply a rig/instance_camera and '
                             'one or more named cars or pedestrians. Repeat for another camera.')
    parser.add_argument('--launch-server', choices=('capture', 'stock'), nargs='?', const='capture',
                        help='Start a local dedicated Epic server with the capture visibility settings (default) '
                             'or stock occlusion settings for an A/B comparison. Uses CARLA_ROOT.')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    configure_global_logging(level=logging.DEBUG if args.verbose else logging.INFO, log_file=args.log_file)
    logger = get_logger(__name__)
    logger.info("CARLA Dataset Tools - Data Recorder")
    try:
        manager = ConfigManager()
        if args.config:
            logger.info("Loading configuration from: %s", args.config)
            config = manager.load_config(args.config)
        else:
            logger.info("Loading configuration profile: %s", args.profile)
            profiles = manager.list_profiles()
            if args.profile not in profiles:
                logger.error("Profile '%s' not found", args.profile)
                logger.info("Available profiles: %s", ', '.join(profiles))
                return 1
            config = manager.load_profile(args.profile)
        plan = config['recording']
        logger.info("Map: %s, frames: %s, frame step: %s, actors: %s",
                    plan['map'], plan['frame_total'], plan['frame_step'], len(config['actors']))
    except FileNotFoundError as exc:
        logger.error("Configuration file not found: %s", exc)
        return 1
    except ConfigValidationError as exc:
        logger.error("Configuration validation error: %s", exc)
        return 1
    except Exception as exc:
        logger.exception("Unexpected error loading configuration: %s", exc)
        return 1

    try:
        recorder = DataRecorder(args)
        recorder.start_record(config, source_bytes=manager.source_bytes,
                              config_source='file' if args.config else 'profile')
    except Exception as exc:
        logger.exception("Fatal error in data recorder: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
