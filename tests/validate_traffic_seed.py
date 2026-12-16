"""Compare the Town12 background spawn positions across three independent takes."""
import argparse
import itertools
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.config_manager import ConfigManager
from core.recording_reader import RecordingReader
from tests.validate_sensor_recording import check
from tools.verify_recording import verify_recording


def first_positions(path, request, seed):
    report = verify_recording(path)
    check(report['passed'], f"{path}: {report['error']}")
    run = RecordingReader(path)
    check(run.config == request and run.manifest['traffic_seed'] == seed,
          f'{path}: unexpected configuration or traffic seed')
    ego = run.actor_metadata('ego_vehicle')['carla_actor_id']
    first = run.read(run.first_frame, 'ego_vehicle')
    vehicles = [item for item in first.objects if item.label_type == 'vehicle' and item.carla_id != ego]
    check(len(vehicles) == len({v.carla_id for v in vehicles}) == 5, f'{path}: expected five background vehicles')
    xyz = [v.transform.location.get_vector().ravel().tolist() for v in vehicles]
    check(all(math.isfinite(n) for point in xyz for n in point), f'{path}: invalid vehicle position')
    return dict(recording=str(run.root), seed=seed, frame=first.frame, positions_m=xyz,
                sha256=report['config_sha256'], verified_groups=report['verified_frame_groups'])


def matching_error(first, second):
    # Cross-episode actor IDs and the order of the five spawn responses may differ.
    return min(max(math.dist(a, b) for a, b in zip(first, candidate, strict=True))
               for candidate in itertools.permutations(second))


def compare(paths):
    check(len({path.resolve() for path in paths}) == 3, 'Expected three independent recording directories')
    spec = ConfigManager().load_config(Path(__file__).resolve().parents[1] / 'config/examples/capture.yaml')
    runs = [first_positions(path, spec, 42) for path in paths[:2]]
    check(runs[0]['sha256'] == runs[1]['sha256'], 'Replay YAML changed')
    spec['recording']['seed'] = 17
    runs.append(first_positions(paths[2], spec, 17))
    replay, alternate = [matching_error(runs[0]['positions_m'], item['positions_m']) for item in runs[1:]]
    check(replay <= .01, f'Replay moved background vehicles by {replay} m')
    check(alternate > .01, 'Alternate seed did not change the spawn positions')
    return dict(passed=True, runs=runs, replay_max_error_m=replay, alternate_max_error_m=alternate)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs=3, type=Path, help='Default take, repeat, then seed 17')
    print(json.dumps(compare(parser.parse_args().runs), indent=2))
