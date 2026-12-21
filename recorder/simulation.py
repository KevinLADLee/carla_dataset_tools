"""CARLA 1.0 episode settings and checks used by capture sessions."""
import logging
import math

import carla

from config.config_manager import ConfigValidationError
from core.geometry import Location, Rotation, Transform
from param import FRAME_TIMEOUT_SECONDS
from recorder.carla_transform import transform_to_carla_transform


RPC_TIMEOUT_SECONDS = 10.0
MAP_LOAD_TIMEOUT_SECONDS = 120.0
WEATHER_FIELDS = ('cloudiness', 'precipitation', 'precipitation_deposits', 'wind_intensity',
                  'sun_altitude_angle', 'sun_azimuth_angle', 'fog_density', 'wetness')
logger = logging.getLogger(__name__)


def map_rpc(client, method, *args):
    """Allow time to load large packaged cities on both entry and cleanup."""
    client.set_timeout(MAP_LOAD_TIMEOUT_SECONDS)
    try:
        return method(*args)
    finally:
        client.set_timeout(RPC_TIMEOUT_SECONDS)


def configure_world(client, world, spec, cleanup):
    settings = world.get_settings()
    settings.no_rendering_mode = False
    for field in ('synchronous_mode', 'fixed_delta_seconds', 'substepping', 'max_substep_delta_time', 'max_substeps'):
        setattr(settings, field, spec[field])
    if settings.fixed_delta_seconds > 0.1:
        raise ValueError("fixed_delta_seconds > 0.1s is not allowed.")
    if settings.substepping and settings.fixed_delta_seconds > settings.max_substep_delta_time * settings.max_substeps:
        raise ValueError(f"Invalid world settings: fixed_delta_seconds ({settings.fixed_delta_seconds}) > "
                         f"max_substep_delta_time ({settings.max_substep_delta_time}) * "
                         f"max_substeps ({settings.max_substeps})")

    # Batch spawns can tick and wait for a full GPU render. get_settings()
    # returns a copy, so an interrupted apply can still restore the original.
    client.set_timeout(FRAME_TIMEOUT_SECONDS)
    cleanup.callback(client.set_timeout, RPC_TIMEOUT_SECONDS)
    cleanup.callback(world.apply_settings, world.get_settings())
    world.apply_settings(settings)
    logger.info("World synchronous=%s, fixed delta=%s, substepping=%s, max substep=%s × %s",
                settings.synchronous_mode, settings.fixed_delta_seconds, settings.substepping,
                settings.max_substep_delta_time, settings.max_substeps)
    return settings


def configure_traffic_manager(client, port, synchronous_mode, seed, cleanup):
    """Connect only after world settings have taken effect."""
    tm = client.get_trafficmanager(port)
    actual_port = tm.get_port()
    if actual_port != port:
        raise RuntimeError(f'Expected Traffic Manager port {port}, got {actual_port}')
    cleanup.callback(tm.set_synchronous_mode, False)
    tm.set_synchronous_mode(synchronous_mode)
    tm.set_global_distance_to_leading_vehicle(2.5)
    tm.global_percentage_speed_difference(30.0)
    tm.set_random_device_seed(seed)
    logger.info("TM port: %s, synchronous=%s, seed=%s", actual_port, synchronous_mode, seed)
    return tm


def configure_environment(world, preset, spectator):
    if preset:
        try:
            world.set_weather(getattr(carla.WeatherParameters, preset))
        except AttributeError as exc:
            raise ConfigValidationError(f"recording.weather: preset {preset!r} is unavailable") from exc
        logger.info("Weather set to %s", preset)
    if spectator is not None:
        pose = Transform(
            Location(spectator['x'], spectator['y'], spectator['z']),
            Rotation(roll=spectator.get('roll', 0.0), pitch=spectator.get('pitch', 0.0),
                     yaw=spectator.get('yaw', 0.0)),
        )
        world.get_spectator().set_transform(transform_to_carla_transform(pose))


def world_identity(world, recording, tm_port):
    """Measure and check actual episode identity after warm-up, before sampling."""
    actual_map = world.get_map().name.rsplit('/', 1)[-1]
    if actual_map != recording['map'].rsplit('/', 1)[-1]:
        raise RuntimeError(f"Expected map {recording['map']}, got {actual_map}")
    preset = recording.get('weather')
    observed = world.get_weather()
    values = {name: getattr(observed, name) for name in WEATHER_FIELDS}
    if preset:
        expected = getattr(carla.WeatherParameters, preset)
        for name, value in values.items():
            if not math.isclose(value, getattr(expected, name), abs_tol=1e-4):
                raise RuntimeError(f'Weather does not match {preset}: {name}={value}')
    return dict(actual_map=actual_map, actual_weather=preset or 'default', weather_parameters=values,
                world_id=world.id, actual_tm_port=tm_port)


def tick_snapshot(world, *, check_episode):
    """Fail before writing if another client advanced or replaced this world."""
    frame_id = world.tick(seconds=FRAME_TIMEOUT_SECONDS)
    snapshot = world.get_snapshot()
    if check_episode and snapshot.id != world.id:
        raise RuntimeError(f'Tick {frame_id} belongs to episode {snapshot.id}, expected {world.id}')
    if snapshot.frame != frame_id:
        raise RuntimeError(f"Requested tick {frame_id}, received world snapshot {snapshot.frame}. "
                           "Verify that this recorder is the only tick driver.")
    return snapshot
