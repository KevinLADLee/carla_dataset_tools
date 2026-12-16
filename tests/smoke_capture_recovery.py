"""Interrupt only test-owned CARLA 1.0 processes and verify the published recording prefix."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.index_checkpoint import recover_interrupted, recording_lock
from core.recording_reader import RecordingReader
from recorder.render_server import launch
from tests.validate_long_capture import analyze
from tests.validate_sensor_recording import check


def wait_for_tail(output, client):
    """Let one complete segment and several additional images reach disk."""
    deadline = time.monotonic() + 120
    while client.poll() is None and time.monotonic() < deadline:
        for path in output.glob('record_*/ego_vehicle/rgb_front/poses.csv'):
            if len(path.read_bytes().splitlines()) >= 26:
                return path.parents[2]
        time.sleep(.01)
    raise RuntimeError(f'No first segment. See {output / "recorder.log"}')


def interrupt(output, port, case):
    output.mkdir(exist_ok=False, parents=True)
    spec = yaml.safe_load((ROOT / 'config/examples/long_capture.yaml').read_bytes())
    spec['recording'].update(index_segment_frames=20, frame_total=3000)
    config = output / 'capture.yaml'
    config.write_text(yaml.safe_dump(spec, sort_keys=False))
    command = [sys.executable, '-u', 'data_recorder.py', '--port', str(port), '--config', str(config),
               '--output-root', str(output)]
    # Keep server ownership outside the recorder so even SIGKILL leaves no orphaned server.
    with ExitStack() as server, (output / 'recorder.log').open('wb') as log:
        server.enter_context(launch(output, '127.0.0.1', port, 'capture'))
        client = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        try:
            directory = wait_for_tail(output, client)
            try:
                with recording_lock(directory):
                    raise AssertionError('Writer has no exclusive recording lock')
            except RuntimeError as exc:
                check('Active recorder' in str(exc), str(exc))
            interrupted_at = time.monotonic()
            if case == 'disconnect':
                server.close()
            else:
                client.send_signal({'sigterm': signal.SIGTERM, 'sigkill': signal.SIGKILL}[case])
            result = client.wait(timeout=300)
            elapsed = time.monotonic() - interrupted_at
        finally:
            if client.poll() is None:
                client.kill()
                client.wait()
    check(result != 0, 'An interrupted capture returned success')
    manifest = json.loads((directory / 'dataset_info.json').read_bytes())
    before = manifest['status']
    if case == 'sigterm':
        check(before == 'partial' and 'SIGTERM' in manifest['failure_reason'], manifest)
    if case == 'disconnect':
        check(before == 'partial' and elapsed < 180, f'Unexpected disconnect handling: {before} after {elapsed}s')
    if case == 'sigkill':
        check(result == -signal.SIGKILL and before == 'running', manifest)
    if before == 'running':
        manifest = recover_interrupted(directory)
    check(manifest['status'] == 'partial' and manifest['failure_reason'], manifest)
    run = RecordingReader(directory, allow_partial=True)
    result_data = analyze(run)
    check(20 <= run.count < 3000, f'Unexpected committed prefix: {run.count}')
    rgb = directory / 'ego_vehicle/rgb_front'
    images = sum(1 for _ in rgb.glob('*.png'))
    if case == 'sigkill':
        check(run.count % 20 == 0 and images > run.count, 'Expected a discarded partial segment')
    try:
        run.read(run.last_frame + 1, 'ego_vehicle')
    except KeyError:
        pass
    else:
        raise AssertionError('Reader exposed an unpublished frame')
    return dict(case=case, recording=str(directory), exit_code=result, initial_status=before,
                interrupt_to_exit_s=elapsed,
                status=manifest['status'], failure_reason=manifest['failure_reason'],
                uncommitted_images=images - run.count, **result_data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New directory for these tests')
    parser.add_argument('--port', type=int, default=3470)
    parser.add_argument('--cases', nargs='+', choices=('sigterm', 'sigkill', 'disconnect'),
                        default=('sigterm', 'sigkill', 'disconnect'))
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    for case in args.cases:
        # The external-server recorder uses the standard local Traffic Manager port.
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(('127.0.0.1', 8000))
        result = interrupt(root / case, args.port, case)
        (root / case / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print(f"{case}: verified {result['groups']} committed groups, "
              f"ignored {result['uncommitted_images']} unpublished images", flush=True)


if __name__ == '__main__':
    main()
