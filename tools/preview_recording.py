"""Render an offline H.264 highlight reel from a CARLA Dataset Tools recording."""
import argparse
from bisect import bisect_right
import csv
from functools import cached_property
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import imageio_ffmpeg
import numpy as np
from plyfile import PlyData

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))
from config.sensor_catalog import RT_DISTANCE_FORMAT, RT_INSTANCE_FORMAT
from core.instances import instance_ids
from core.publication import discover_recordings
from core.recording_index import at_frame, committed_limit, indexed, inside, table
from core.rt_distance import read_indexed_distance
from core.verification.cameras import depth_metres, read_instance

if __package__:
    from . import _preview_layout as layout
    from ._occlusion_preview import OcclusionReplay
    from ._crossing_preview import CrossingReplay
    from ._surround_ipm import SurroundIPM, optical_pose
else:
    import _preview_layout as layout
    from _occlusion_preview import OcclusionReplay
    from _crossing_preview import CrossingReplay
    from _surround_ipm import SurroundIPM, optical_pose

PRIORITY = ('rt_lens', 'rgb', 'hss_lidar', 'ray_cast', 'ray_cast_semantic',
            'rt_lens_distance', 'rt_lens_instance', 'semantic_segmentation',
            'instance_segmentation', 'depth', 'radar', 'optical_flow', 'dvs', 'imu', 'gnss', 'v2x', 'v2x_custom')
SPATIAL = {'hss_lidar', 'ray_cast', 'ray_cast_semantic', 'radar'}


class Stream:
    def __init__(self, rig, name, kind, limit=None):
        self.folder = inside(rig, name)
        self.limit = limit
        self.name = name
        self.kind = kind

    @cached_property
    def metadata(self):
        return json.loads((self.folder / 'sensor_metadata.json').read_text())

    def read(self, index):
        def observation(field):
            path = inside(self.folder, index[self.name + field])
            if path.stem.isdecimal() and int(path.stem) != int(index['frame']):
                raise ValueError(f'{path.name} belongs to a different frame')
            return path

        path = observation('_file')
        if self.kind in SPATIAL:
            if self.kind == 'radar':
                points = np.array([[float(r[k]) for k in ('x', 'y', 'z')] for r in table(path)], np.float32)
                return points.reshape(-1, 3)
            vertices = PlyData.read(path)['vertex'].data
            return np.column_stack([vertices[k] for k in ('x', 'y', 'z')])
        if self.kind in ('imu', 'gnss'):
            if getattr(self, '_table_path', None) != path:
                self._records = indexed(path, self.limit)
                self._table_path = path
            return at_frame(self._records, int(index['frame']), float(index['timestamp']), self.name)
        if self.kind in ('v2x', 'v2x_custom'):
            packet = json.loads(path.read_text())
            at_frame({int(packet['frame']): packet}, int(index['frame']), float(index['timestamp']), self.name)
            return packet
        if self.kind == 'dvs':
            w, h = self.metadata['image_size']
            events = np.load(path, allow_pickle=False)
            out = np.zeros((h, w, 3), np.uint8)
            out[events['y'], events['x']] = np.where(events['pol'][:, None], (134, 232, 206), (255, 123, 78))
            return out
        if self.kind == 'optical_flow' and index.get(self.name + '_raw_file'):
            flow = np.load(observation('_raw_file'), allow_pickle=False)
            return layout.flow_rgb(flow)
        if self.kind in ('rt_lens_distance', 'rt_lens_instance'):
            info = self.metadata['camera_info']
            h, w = info['height'], info['width']
            if self.kind == 'rt_lens_distance':
                metres = read_indexed_distance(path, h, w, index.get(self.name + '_raw_sha256'))
                sky = metres == RT_DISTANCE_FORMAT['miss_value']
                image = layout.distance_rgb(metres)
            else:
                tags, ids = read_instance(path, h, w)
                sky = (tags == RT_INSTANCE_FORMAT['miss_class']) & (ids == RT_INSTANCE_FORMAT['miss_instance'])
                image = layout.instance_rgb(tags, ids)
            image[sky] = layout.BG
            return image
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f'Could not decode {path}')
        if self.kind == 'depth':
            return layout.distance_rgb(depth_metres(image))
        if self.kind == 'instance_segmentation':
            return layout.instance_rgb(image[:, :, 2], instance_ids(image))
        if self.kind == 'optical_flow':
            hi = image[:, :, ::2].astype(np.uint16)
            return layout.flow_rgb(((hi << 8) | image[:, :, 1::2]).astype(np.float32) * (4 / 65535) - 2)
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB if image.shape[2] == 4 else cv2.COLOR_BGR2RGB)


class Recording:
    def __init__(self, root, actor=None, primary=None, secondary=None):
        self.root = root.resolve()
        self.meta = json.loads((self.root / 'dataset_info.json').read_text())
        if self.meta.get('status', 'complete') not in ('complete', 'partial'):
            raise ValueError(f"Cannot preview a run with status {self.meta.get('status')!r}")
        limit = committed_limit(self.root, self.meta)
        self.frames = table(self.root / 'master_index.csv', limit)
        if not self.frames:
            raise ValueError('No committed frames in master_index.csv')
        self.times = [float(row['timestamp']) for row in self.frames]
        ids = [int(row['frame']) for row in self.frames]
        if (not all(map(math.isfinite, self.times)) or any(b <= a for a, b in zip(self.times, self.times[1:]))
                or any(b <= a for a, b in zip(ids, ids[1:]))):
            raise ValueError('Master frames and timestamps must increase')
        actors = self.meta['actors']
        candidates = {s['parent'] for s in self.meta['sensors'].values()}
        available = [a for a in actors if a in candidates or (inside(self.root, a) / 'vehicle_status.csv').is_file()]
        self.actor = actor or next((a for a in available if 'ego' in a.lower()), next(iter(available), None))
        if self.actor not in actors:
            raise ValueError(f'Choose an actor from {list(actors)}')
        rig = inside(self.root, self.actor)
        sensors = {key.rsplit('/', 1)[-1]: s['type'].rsplit('.', 1)[-1]
                   for key, s in self.meta['sensors'].items() if s['parent'] == self.actor}
        names = sorted((k for k in sensors if sensors[k] in PRIORITY), key=lambda k: PRIORITY.index(sensors[k]))
        for name in (primary, secondary):
            if name is not None and name not in names:
                raise ValueError(f'Unknown sensor {name!r} on {self.actor}. Available: {names}')
        first = primary or next((n for n in names if n != secondary), None)
        rest = [n for n in names if n != first]
        second = secondary or next((n for n in rest if sensors[n] in SPATIAL and sensors[first] not in SPATIAL),
                                   next(iter(rest), None))
        if first and first == second:
            raise ValueError('Choose distinct primary and secondary sensors')
        self.streams = [Stream(rig, n, sensors[n], limit) for n in (first, second) if n]
        self.ipm = None
        lenses = [Stream(rig, k.rsplit('/', 1)[-1], 'rt_lens') for k, s in self.meta['sensors'].items()
                  if s['parent'] == self.actor and s['type'] == 'sensor.camera.rt_lens'
                  and s.get('camera_model') == 'kannala_brandt']
        if not (primary or secondary) and len(lenses) in (4, 6):
            bearings = []
            for lens in lenses:
                axis = optical_pose(lens.metadata)[0][:, 2]
                bearings.append(math.degrees(math.atan2(axis[1], axis[0])) % 360)
            bearings.sort()
            vehicle_path = rig / 'vehicle_metadata.json'
            vehicle = json.loads(vehicle_path.read_text()) if vehicle_path.exists() else {}
            if 'footprint_xy_m' in vehicle and max(np.diff([*bearings, bearings[0]+360])) <= 105:
                self.ipm = SurroundIPM(lenses, vehicle['footprint_xy_m'])
                self.streams = lenses
                for lens in lenses:
                    poses = indexed(lens.folder / 'poses.csv', limit)
                    for frame, ts in zip(ids, self.times):
                        at_frame(poses, frame, ts, lens.name)
        self.indices = indexed(rig / 'sensor_index.csv', limit) if self.streams else {}
        status_path = rig / 'vehicle_status.csv'
        self.status = indexed(status_path, limit) if status_path.exists() else {}
        if not self.streams and not self.status:
            raise ValueError(f'No visualizable sensors or vehicle states for {self.actor}')
        self.track = np.array([(float(r['x']), float(r['y'])) if (r := self.status.get(f)) else (np.nan, np.nan)
                               for f in ids])
        self.speeds = np.array([float(self.status[f]['speed']) if f in self.status else np.nan for f in ids])
        rate = float(self.meta['frame_rate'])
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError('Invalid simulation frame rate')
        period = self.meta.get('frame_step', 1) / rate
        self.duration = self.times[-1] - self.times[0] + period
        if not math.isfinite(self.duration) or period <= 0:
            raise ValueError('Invalid recording cadence')

    @cached_property
    def speed_scale(self):
        finite = self.speeds[np.isfinite(self.speeds)]
        return max(5., float(finite.max())) if finite.size else 5.

    @cached_property
    def track_bounds(self):
        points = self.track[np.isfinite(self.track).all(axis=1)]
        if len(points):
            return points.min(axis=0), points.max(axis=0)
        return None

    def read(self, i):
        frame = int(self.frames[i]['frame'])
        ts = self.times[i]
        values = []
        for stream in self.streams:
            try:
                values.append(stream.read(at_frame(self.indices, frame, ts, stream.name)))
            except (OSError, ValueError, KeyError, IndexError, cv2.error) as exc:
                raise ValueError(f'{self.actor}/{stream.name}, frame {frame}: {exc}') from exc
        state = at_frame(self.status, frame, ts, self.actor) if self.status else {}
        return values, state


def latest(directory=None):
    directory = directory or ROOT / 'raw_data'
    runs = discover_recordings(directory)
    if not runs:
        raise ValueError(f'No completed recording found in {directory}')
    return max(runs, key=lambda run: ((run / 'master_index.csv').stat().st_mtime_ns, run))


def export_ipm(run, output):
    """Publish one RGBA PNG per master frame and its pixel-to-body convention."""
    if run.ipm is None:
        raise ValueError('IPM export needs four or six perimeter fisheyes, explicit Kannala–Brandt '
                         'intrinsics, and footprint_xy_m in vehicle_metadata.json; omit manual sensor selection')
    output = output.resolve()
    if output.exists():
        raise ValueError(f'Choose a new IPM output directory: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    ipm = run.ipm
    with tempfile.TemporaryDirectory(prefix='.ipm-', dir=output.parent) as temp:
        stage = Path(temp) / 'ipm'
        stage.mkdir()
        def save(name, data):
            if not cv2.imwrite(str(stage / name), data):
                raise OSError(f'Failed to write {name}')
        save('coverage.png', ipm.coverage)  # Pixel values are camera counts, 0..6.
        with (stage / 'index.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(('frame', 'timestamp', 'file'))
            for i, row in enumerate(run.frames):
                images, _ = run.read(i)
                bgra = cv2.cvtColor(ipm.stitch(images), cv2.COLOR_RGB2BGRA)
                bgra[:, :, 3] = np.where(ipm.coverage, 255, 0)
                name = f"{int(row['frame']):010d}.png"
                save(name, bgra)
                writer.writerow((row['frame'], row['timestamp'], name))
        meta = {'actor': run.actor, 'map': run.meta['map'], 'frame_count': len(run.frames),
                'sensors': [s.name for s in run.streams], 'size': [ipm.size, ipm.size],
                'metres_per_pixel': ipm.metres_per_pixel, 'plane_z_body_m': 0,
                'axes': 'top = body +x (forward), left = body +y (left); origin at image centre',
                'alpha': '0 = footprint or unobserved, 255 = observed',
                'coverage': ipm.stats, 'optical_headings_deg': ipm.headings}
        (stage / 'metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
        stage.rename(output)


def render(run, output, max_seconds, full, crossing=False, occlusion=False):
    replay = None
    if occlusion or crossing:
        mode = OcclusionReplay if occlusion else CrossingReplay
        replay = mode(run, Stream(run.root/run.actor, 'hss_lidar', 'hss_lidar'))
    fps = 24
    length = run.duration if full else min(max_seconds, max(3.0, run.duration))
    count = max(1, round(length * fps))
    speed = run.duration / (count / fps)
    output = output.resolve()
    if output.suffix.lower() != '.mp4':
        raise ValueError('Output must be an .mp4 file')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.preview-', dir=output.parent) as temp:
        target = Path(temp) / 'video.mp4'
        log = Path(temp) / 'encoder.log'
        command = [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo',
                   '-pix_fmt', 'rgb24', '-s', f'{layout.W}x{layout.H}', '-r', str(fps), '-i', 'pipe:0',
                   '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '19', '-pix_fmt', 'yuv420p',
                   '-movflags', '+faststart', str(target)]
        with log.open('wb') as err, subprocess.Popen(command, stdin=subprocess.PIPE, stderr=err) as proc:
            prev = None
            try:
                for k in range(count):
                    elapsed = run.duration * k / count
                    # The simulator's float time step can differ from the ideal cadence by nanoseconds.
                    i = bisect_right(run.times, run.times[0] + elapsed + 1e-6) - 1
                    if k == count - 1 and count > 1:
                        i = len(run.frames) - 1
                    if i != prev:
                        values, state = run.read(i)
                        if replay:
                            crossing_frame = replay.compose(run, i, values)
                        elif run.ipm is not None:
                            birdseye = run.ipm.stitch(values)
                        prev = i
                    progress = k / max(count - 1, 1)
                    if replay:
                        canvas = crossing_frame
                    elif run.ipm is None:
                        canvas = layout.compose(run, i, values, state, progress, speed)
                    else:
                        canvas = layout.surround(run, i, values, birdseye, state, progress, speed)
                    proc.stdin.write(canvas.tobytes())
                proc.stdin.close()
            except BrokenPipeError as exc:
                raise ValueError(f'Video encoder stopped: {log.read_text(errors="replace")}') from exc
            except BaseException:
                proc.kill()
                raise
            if proc.wait():
                raise ValueError(f'Video encoding failed: {log.read_text(errors="replace")}')
        os.replace(target, output)
    return count / fps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', nargs='?', type=Path, help='Run directory (default: latest complete run)')
    parser.add_argument('-o', '--output', type=Path, help='Output MP4 (default: RECORDING/preview.mp4)')
    parser.add_argument('--actor', help='Recorded actor name (default: ego or first actor)')
    parser.add_argument('--primary', help='Sensor name for the left view')
    parser.add_argument('--secondary', help='Sensor name for the right view')
    scene = parser.add_mutually_exclusive_group()
    scene.add_argument('--occlusion', action='store_true', help='Show verified moving-rig walker occlusions')
    scene.add_argument('--crossing', action='store_true', help='Show the validated pedestrian track, RGB and HSS hits')
    parser.add_argument('--export-ipm', type=Path, metavar='DIR',
                        help='Also export every synchronized metric IPM into a new directory')
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument('--max-seconds', type=float, default=15, help='Preview duration cap, defaults to 15')
    duration.add_argument('--full', action='store_true', help='Play the full run at simulation speed')
    parser.add_argument('--list', action='store_true', help='List complete recordings under the input directory')
    args = parser.parse_args()
    try:
        if not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
            raise ValueError('--max-seconds must be a finite positive number')
        if args.list:
            for path in discover_recordings(args.recording or ROOT / 'raw_data'):
                print(path)
            return
        root = args.recording
        if root is None or not (root / 'dataset_info.json').is_file():
            root = latest(root)
        run = Recording(root, args.actor, args.primary, args.secondary)
        filename = 'occlusion_preview.mp4' if args.occlusion else 'crossing_preview.mp4' if args.crossing else 'preview.mp4'
        output = args.output or run.root / filename
        if args.export_ipm:
            export_ipm(run, args.export_ipm)
        seconds = render(run, output, args.max_seconds, args.full, args.crossing, args.occlusion)
    except (OSError, ValueError, KeyError, cv2.error) as exc:
        parser.exit(1, f'Preview failed: {exc}\n')
    print(f'{output.resolve()} • {layout.W}x{layout.H} • {seconds:.2f}s • {run.actor}')


if __name__ == '__main__':
    main()
