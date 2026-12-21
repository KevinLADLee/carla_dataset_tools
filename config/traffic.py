"""Traffic settings shared by offline tools and the simulator. Inputs are never mutated."""
from dataclasses import dataclass
import math
import re

from config.validation import ConfigValidationError, check_fields, check_name, check_seed, number


DEFAULT_CROSS_FACTOR = 0.2


@dataclass(frozen=True, slots=True)
class Population:
    """Resolved sampling parameters. Fixed entries are additional to the random count."""
    count: int
    fixed_count: int
    radius_m: float | None
    seed: int

    @property
    def requested(self):
        return self.fixed_count + self.count

    def contains(self, x, y, origin):
        """Check a random candidate in the same horizontal coordinate frame as the origin."""
        if self.radius_m is None:
            return True
        if origin is None:
            raise ValueError('radius_m requires a spawn origin')
        return math.hypot(x - origin.x, y - origin.y) <= self.radius_m


def _population(config, section, fixed):
    spec = config.get(section, {})
    seed = spec.get('seed', config.get('recording', {}).get('seed', 42))
    return Population(spec.get('count', 0), len(spec.get(fixed, ())), spec.get('radius_m'), seed)


def vehicle_population(config):
    return _population(config, 'other_vehicles', 'spawn_points')


def pedestrian_population(config):
    return _population(config, 'pedestrians', 'crossings')


def walker_name(index):
    """A stable name for a random walker, independent of CARLA actor IDs."""
    return f'walker_{index + 1:04d}'


def require_background(config, source):
    """File requests and population overrides require all vehicles. Preserve older profile behaviour."""
    vehicles = config.get('other_vehicles', {})
    return (source == 'file' or 'radius_m' in vehicles or 'seed' in vehicles
            or bool(config.get('pedestrians', {}).get('count')))


def _check_population(spec, section, extra_fields):
    check_fields(spec, {'count', 'radius_m', 'seed'} | extra_fields, section)
    number(spec.get('count', 0), f'{section}.count', minimum=0, integer=True)
    if 'radius_m' in spec:
        number(spec['radius_m'], f'{section}.radius_m', minimum=0)
        if spec['radius_m'] == 0:
            raise ConfigValidationError(f'{section}.radius_m must be positive')
    if 'seed' in spec:
        check_seed(spec['seed'], f'{section}.seed')


def validate_pedestrians(spec, settings):
    _check_population(spec, 'pedestrians', {'cross_factor', 'crossings'})
    if not settings['synchronous_mode']:
        raise ConfigValidationError('pedestrians requires synchronous_mode')
    factor = spec.get('cross_factor', DEFAULT_CROSS_FACTOR)
    number(factor, 'pedestrians.cross_factor', minimum=0)
    if factor > 1:
        raise ConfigValidationError('pedestrians.cross_factor must be <= 1')
    crossings = spec.get('crossings', [])
    if not isinstance(crossings, list) or (not crossings and 'count' not in spec):
        raise ConfigValidationError('pedestrians requires count or a non-empty crossings list')
    names = set()
    for i, crossing in enumerate(crossings):
        path = f'pedestrians.crossings[{i}]'
        check_fields(crossing, {'name', 'blueprint', 'start', 'goal', 'speed_mps'}, path)
        name = crossing.get('name')
        check_name(name, path + '.name')
        if name in names:
            raise ConfigValidationError(f'{path}.name duplicates {name}')
        names.add(name)
        bp = crossing.get('blueprint')
        if not isinstance(bp, str) or not re.fullmatch(r'walker\.pedestrian\.[0-9]+', bp):
            raise ConfigValidationError(f'{path}.blueprint must identify one walker.pedestrian blueprint')
        for key in ('start', 'goal'):
            point = crossing.get(key)
            check_fields(point, set('xyz'), path + '.' + key)
            for k in 'xyz':
                number(point.get(k), f'{path}.{key}.{k}')
        if all(crossing['start'][k] == crossing['goal'][k] for k in 'xy'):
            raise ConfigValidationError(f'{path} needs distinct XY endpoints')
        number(crossing.get('speed_mps'), path + '.speed_mps', minimum=0)
        if crossing['speed_mps'] == 0:
            raise ConfigValidationError(f'{path}.speed_mps must be positive')


def validate_traffic(config):
    """Validate traffic sections after resolving the names of the capture actors."""
    if 'traffic_lights' in config:
        lights = config['traffic_lights']
        times = ('red_time', 'green_time', 'yellow_time')
        check_fields(lights, {*times, 'record_states'}, 'traffic_lights')
        if not isinstance(lights.get('record_states', False), bool):
            raise ConfigValidationError('traffic_lights.record_states must be a boolean')
        if not lights or any(key in lights for key in times):
            for key in times:
                number(lights.get(key), f'traffic_lights.{key}', minimum=0)
    if 'other_vehicles' in config:
        traffic = config['other_vehicles']
        _check_population(traffic, 'other_vehicles', {'spawn_points'})
        points = traffic.get('spawn_points', [])
        if not isinstance(points, list):
            raise ConfigValidationError('other_vehicles.spawn_points must be a list of map indices')
        for i, point in enumerate(points):
            number(point, f'other_vehicles.spawn_points[{i}]', integer=True, minimum=0)

    if 'pedestrians' in config:
        people = config['pedestrians']
        validate_pedestrians(people, config['world_settings'])
        walkers = {p['name'] for p in people.get('crossings', [])}
        actors = {a['name'] for a in config['actors']}
        for name in walkers & actors:
            raise ConfigValidationError(f"pedestrians.crossings duplicates actor name {name!r}")
        # Check only the names in the request, even for a very large random population.
        count = people.get('count', 0)
        for name in walkers | actors:
            suffix = name.removeprefix('walker_')
            if suffix.isdecimal() and len(suffix) <= max(4, len(str(count))):
                index = int(suffix) - 1
                if 0 <= index < count and name == walker_name(index):
                    raise ConfigValidationError(f'Random pedestrian duplicates actor name {name!r}')
    if not config['actors'] and any('radius_m' in config.get(k, {}) for k in ('other_vehicles', 'pedestrians')):
        raise ConfigValidationError('radius_m requires an actors[0] spawn point')
