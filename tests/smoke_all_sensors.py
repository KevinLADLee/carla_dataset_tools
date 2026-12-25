"""Record and verify one second of every supported CARLA 1.0 sensor, or replay it offline."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.capture import RecorderOptions
from config.config_manager import ConfigManager
from config.sensor_catalog import RT_DISTANCE, RT_INSTANCE, RT_RGB, RT_TYPES
from core.batch_plan import atomic_json
from core.instances import instance_ids
from core.recording_reader import RecordingReader
from core.rt_lens import RTLens
from core.verification import CAMERA_TYPES, NONVISUAL_TYPES, verify_recording
from core.verification.cameras import depth_metres
from core.verification.checks import check
from core.verification.nonvisual import CAM, CUSTOM, GNSS, HSS, IMU, LIDAR, RADAR, SEMANTIC

CONFIG = ROOT / 'tests/fixtures/all_sensors.yaml'
FRAMES = 20
DVS = 'sensor.camera.dvs'
FLOW = 'sensor.camera.optical_flow'
UNITS = {DVS: 'events', RADAR: 'detections', CAM: 'messages', CUSTOM: 'messages',
         LIDAR: 'points', HSS: 'points', SEMANTIC: 'points'}
# Other blueprints in the Linux 1.0 inventory documented in docs/SENSOR_ACCEPTANCE.md.
# They are outside this test until the recorder registers them.
OTHER_BLUEPRINTS = {
    'sensor.camera.' + suffix for suffix in (
        'normals', 'rgb_fisheye', 'depth_fisheye', 'semantic_segmentation_fisheye',
        'instance_segmentation_fisheye')
} | {'sensor.other.' + suffix for suffix in (
    'collision', 'lane_invasion', 'obstacle', 'autoware_gnss', 'vehicle_status', 'rss')}


def preflight():
    request = ConfigManager().load_request(CONFIG)
    config = request.config
    plan = config['recording']
    check(plan['frame_total'] == FRAMES and plan['frame_step'] == 1 and
          config['world_settings']['synchronous_mode'] is True and
          config['world_settings']['fixed_delta_seconds'] == .05, 'Expected 20 ticks at 20 Hz')
    types = {f"{actor['name']}/{s['name']}": s['type']
             for actor in config['actors'] for s in actor['sensors']}
    supported = ConfigManager.VALID_SENSOR_TYPES
    ego = [kind for key, kind in types.items() if key.startswith('ego/')]
    check(set(ego) == supported, f'Blueprints missing from ego: {sorted(supported - set(ego))}')
    check(len(ego) == len(supported), 'Expected one ego stream per blueprint')
    check(supported == CAMERA_TYPES | NONVISUAL_TYPES, 'Catalog and offline decoders differ')
    check({actor['name'] for actor in config['actors']} == {'ego', 'peer', 'rsu'} and
          {k: v for k, v in types.items() if not k.startswith('ego/')} ==
          {'peer/cam': CAM, 'peer/custom': CUSTOM, 'rsu/custom': CUSTOM}, 'Expected both V2X peers')
    return request, types


def radio_peers(run):
    # A virtual RSU has no vehicle ID. Its radio owns its station ID.
    vehicles = {run.actor_metadata(name)['carla_actor_id']: name for name in ('ego', 'peer')}
    stations = {**vehicles, run.calibration('rsu', 'custom')['carla_actor_id']: 'rsu'}
    check(len(stations) == 3, 'Non-unique station IDs')
    return {CAM: vehicles, CUSTOM: stations}


def messages(path, peers, received, custom):
    packet = json.loads(path.read_bytes())
    for msg in packet['messages']:
        station = msg['header']['Station ID']
        check(station in peers, f'Unexpected V2X station {station}')
        sender = peers[station]
        if custom:
            body = json.loads(msg['message'])
            role = 'RSU' if sender == 'rsu' else 'VEHICLE'
            check(body['name'] == sender and body['type'] == role,
                  f'Custom sender disagrees with station {station} ({sender})')
        received[sender] += 1
    return len(packet['messages'])


def rt_signals(frame, stats):
    """Check the common ray grid. Sky alone must never make an empty image pass."""
    valid, sky = frame.valid, frame.sky
    mismatches = int(np.count_nonzero(sky != ~valid))
    agreement = 1 - mismatches / valid.size
    check(agreement >= .999, f'RT sky and distance disagree at frame {frame.frame}: '
                            f'{mismatches}/{valid.size} pixels')
    stats['frames'] += 1
    stats['pixels'] += valid.size
    stats['sky_mismatches'] += mismatches
    stats['min_sky_agreement'] = min(stats['min_sky_agreement'], agreement)
    stats['max_translation_m'] = max(stats['max_translation_m'], frame.max_translation_m)
    stats['max_rotation_error'] = max(stats['max_rotation_error'], frame.max_rotation_error)
    hit = valid & ~sky

    def varies(values):
        samples = values[hit]
        return samples.size > 0 and samples.min() < samples.max()

    return {
        RT_RGB: int(varies(cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY))),
        RT_DISTANCE: int(varies(frame.distance_m)),
        RT_INSTANCE: int(varies(frame.instance) and varies(frame.semantic)),
    }


def signal(kind, name, obs, row):
    """Fixture-specific activity checks after the production decoder validated each file."""
    if kind in (LIDAR, SEMANTIC, HSS):
        return int(row[name + '_points_count'])
    if kind == RADAR:
        return int(row[name + '_detection_count'])
    if kind == DVS:
        return int(row[name + '_event_count'])
    if kind == FLOW:
        return int(np.any(np.abs(np.load(obs.raw_path, allow_pickle=False)) > 1e-5))
    if kind in (IMU, GNSS):
        fields = ('acc_x', 'acc_y', 'acc_z') if kind == IMU else ('latitude', 'longitude')
        return int(any(float(obs.data[key]) != 0 for key in fields))
    image = cv2.imread(str(obs.raw_path or obs.path), cv2.IMREAD_UNCHANGED)
    if kind == 'sensor.camera.depth':
        values = depth_metres(image)
    elif kind == 'sensor.camera.instance_segmentation':
        values = instance_ids(image)
    elif kind == 'sensor.camera.semantic_segmentation':
        values = image[:, :, 2]
    elif kind == 'sensor.camera.rgb':
        values = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError(f'No signal check for {kind}')
    return int(values.min() < values.max())


def check_content(run, streams):
    stations = radio_peers(run)
    names = {s['type']: key.split('/')[1] for key, s in streams.items() if s['type'] in RT_TYPES}
    lens = RTLens(run, 'ego', names[RT_RGB], names[RT_DISTANCE], names[RT_INSTANCE]) if names else None
    stats = dict(frames=0, pixels=0, sky_mismatches=0, min_sky_agreement=1.,
                 max_translation_m=0., max_rotation_error=0.)
    for group in run.frame_groups():
        signals = rt_signals(lens.read(group.actors['ego'].observations), stats) if lens else {}
        for parent, actor in group.actors.items():
            for name, obs in actor.observations.items():
                key = f'{parent}/{name}'
                stream = streams[key]
                kind = stream['type']
                if stream.get('error'):
                    continue
                offset = abs(float(obs.pose['timestamp']) - group.timestamp)
                stream['max_offset_s'] = max(stream['max_offset_s'], offset)
                try:
                    if kind in signals:
                        n = signals[kind]
                    elif kind in stations:
                        peers = {i: p for i, p in stations[kind].items() if p != parent}
                        received = stream.setdefault('messages_from', dict.fromkeys(peers.values(), 0))
                        n = messages(obs.path, peers, received, kind == CUSTOM)
                    else:
                        n = signal(kind, name, obs, actor.sensor_index)
                    if kind not in (CAM, CUSTOM, RADAR, DVS, FLOW, IMU, GNSS):
                        check(n > 0, 'Empty or uniform payload')
                except Exception as exc:
                    stream['error'] = f'{key} at frame {group.frame}: {exc}'
                    continue
                stream['active_frames'] += int(n > 0)
                stream['total'] += n
    for key, stream in streams.items():
        minimum = 2 if stream['type'] == CAM else 1
        missing = [peer for peer, count in stream.get('messages_from', {}).items() if not count]
        if stream['active_frames'] < minimum:
            stream.setdefault('error', f'{key}: expected at least {minimum} active frames')
        elif missing:
            stream.setdefault('error', f'{key}: no messages from {missing}')
        stream['status'] = 'failed' if 'error' in stream else 'passed'
    return stats


def evaluate(recording):
    """Replay one explicit take against the current fixture without contacting CARLA."""
    report = dict(passed=False, recording=str(recording), error=None, streams={},
                  supported=sorted(ConfigManager.VALID_SENSOR_TYPES),
                  unregistered_1_0=sorted(OTHER_BLUEPRINTS - ConfigManager.VALID_SENSOR_TYPES))
    try:
        request, types = preflight()
        verified = verify_recording(recording, config=CONFIG)
        report.update({k: v for k, v in verified.items()
                       if k not in ('passed', 'sensor_types', 'sensor_observations')})
        counts = verified['sensor_observations']
        report['observations'] = sum(counts.values())
        for key, kind in types.items():
            report['streams'][key] = dict(type=kind, observations=counts.get(key, 0), active_frames=0,
                                          unit=UNITS.get(kind, 'active_frames'), total=0,
                                          max_offset_s=0., status='unverified')
        check(verified['passed'], verified['error'] or 'Recording verification failed')
        check(verified['status'] == 'complete' and verified['verified_frame_groups'] == FRAMES,
              'Expected a complete 20-frame recording')
        check(verified['sensor_types'] == types and counts == dict.fromkeys(types, FRAMES),
              'Unexpected streams or observation totals')
        check(verified['config_sha256'] == request.sha256, 'Fixture changed during verification')
        streams = report['streams']
        report['rt_lens'] = check_content(RecordingReader(recording), streams)
        check(report['rt_lens']['frames'] == FRAMES, 'Expected 20 RT frame triples')
        report['max_offset_s'] = max(s['max_offset_s'] for s in streams.values())
        errors = [s['error'] for s in streams.values() if 'error' in s]
        check(not errors, ' | '.join(errors))
        report['passed'] = True
    except Exception as exc:
        report['error'] = str(exc) or type(exc).__name__
    passed = {s['type'] for s in report['streams'].values() if s['status'] == 'passed'}
    failed = {s['type'] for s in report['streams'].values() if s['status'] == 'failed'}
    report['coverage'] = dict(registered_types=len(report['supported']), passed_types=len(passed - failed),
                              failed_types=sorted(failed), streams=len(report['streams']),
                              unverified_types=sorted(set(report['supported']) - passed - failed))
    return report


def capture(output, port):
    preflight()
    options = RecorderOptions(port=port, launch_server='capture', output_root=output)
    with (output / 'capture.log').open('w') as log:
        result = subprocess.run(options.command(CONFIG), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    runs = list(output.glob('record_*'))
    check(len(runs) == 1, f'Expected one recording, found {len(runs)}. See {output / "capture.log"}')
    report = evaluate(runs[0])
    report['capture_exit_code'] = result.returncode
    if result.returncode:
        report.update(passed=False, error=report['error'] or f'Recorder exited {result.returncode}')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--output', type=Path, help='New directory (default: a unique directory under raw_data)')
    mode.add_argument('--verify-only', type=Path, metavar='RECORDING', help='Replay a trusted recording offline')
    parser.add_argument('--port', type=int, default=3700, help='First of four local CARLA ports')
    args = parser.parse_args(argv)
    try:
        if args.verify_only:
            report = evaluate(args.verify_only)
        else:
            if args.output:
                output = args.output.resolve()
                output.mkdir(parents=True)
            else:
                base = ROOT / 'raw_data'
                base.mkdir(exist_ok=True)
                output = Path(tempfile.mkdtemp(prefix='all-sensors-', dir=base))
            try:
                report = capture(output, args.port)
            except Exception as exc:
                report = dict(passed=False, error=str(exc))
            report['report_file'] = str(output / 'report.json')
            atomic_json(output / 'report.json', report)
    except OSError as exc:
        report = dict(passed=False, error=str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
