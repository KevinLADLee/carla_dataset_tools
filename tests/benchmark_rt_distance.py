"""Compare lossless single-frame storage on a trusted, indexed Town10HD distance recording."""
import argparse
import hashlib
from io import BytesIO
import os
from pathlib import Path
import platform
import random
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import lz4.frame
import numpy as np
import zstandard as zstd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.sensor_catalog import RT_DISTANCE
from core.batch_plan import atomic_json
from core.recording_reader import RecordingReader
from core.rt_distance import (
    byte_planes, read_distance, read_indexed_distance, restore_planes, validate_distance, write_distance,
)
from core.verification.checks import check

PLAN = ('npy', 'npz', 'lz4', 'zstd1', 'shuffle-lz4', 'shuffle-zstd1',
        'delta-lz4', 'delta-zstd1', 'delta-zstd3')
MIB = 1024 ** 2


def codec(name, indexed):
    if indexed:
        records = {}

        def save(path, image):
            if name == 'npy':
                validate_distance(image, path)
                np.save(path, image, allow_pickle=False)
                digest = None
            else:
                digest = write_distance(path, image)
            records[path] = (*image.shape, digest)

        return save, lambda path: read_indexed_distance(path, *records[path])
    if name == 'npy':
        return (lambda path, a: np.save(path, a, allow_pickle=False),
                lambda path: np.load(path, allow_pickle=False))
    if name == 'npz':
        def read_npz(path):
            with np.load(path, allow_pickle=False) as archive:
                return archive['distance']
        return lambda p, a: np.savez_compressed(p, distance=a), read_npz
    transform, _, algorithm = name.rpartition('-')
    if algorithm == 'lz4':
        def compress(data):
            return lz4.frame.compress(data, content_checksum=True)
        decompress = lz4.frame.decompress
    else:
        compress = zstd.ZstdCompressor(level=int(algorithm[-1]), write_checksum=True).compress
        decompress = zstd.ZstdDecompressor().decompress

    def write(path, image):
        stream = BytesIO()
        data = byte_planes(image, delta=transform == 'delta') if transform else image
        np.save(stream, data, allow_pickle=False)
        path.write_bytes(compress(stream.getbuffer()))

    def read(path):
        raw = decompress(path.read_bytes())
        data = np.load(BytesIO(raw), allow_pickle=False)
        return restore_planes(data, delta=transform == 'delta') if transform else data

    return write, read


def compare(a, b):
    check(a.dtype == b.dtype == np.float32 and a.shape == b.shape
          and np.array_equal(a.view('u4'), b.view('u4')), 'Distance bytes changed')


def measure(folder, images, order, method, indexed):
    write, read = codec(method, indexed)
    suffix = method.split('-')[-1]
    paths = [folder / f'{i:010d}.{suffix}' for i in range(len(images))]
    test = np.array([[0., -0., 1e5, np.nextafter(np.float32(0), np.float32(1))]], np.float32)
    for sample in (test, *images[:6]):
        write(paths[0], sample)
        compare(sample, read(paths[0]))
    paths[0].unlink()
    start = perf_counter_ns()
    for path, image in zip(paths, images, strict=True):
        write(path, image)
    written = perf_counter_ns()
    for path in paths:
        with path.open('rb') as stream:
            os.fsync(stream.fileno())
    flushed = perf_counter_ns()
    for path in paths:
        path.read_bytes()  # Ensure an identical warm page cache, independent of read order.
    def random_reads():
        reads = []
        for i in order:
            before = perf_counter_ns()
            actual = read(paths[i])
            reads.append(perf_counter_ns() - before)
            compare(images[i], actual)
            del actual
        return reads

    reads = random_reads()
    advised = []
    if indexed:
        # Best effort on this trial's temporary files only. Never drop global caches.
        for path in paths:
            with path.open('rb') as stream:
                os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        advised = random_reads()
    mib = sum(a.nbytes for a in images) / MIB
    return dict(file_bytes=sum(p.stat().st_size for p in paths), bit_exact=len(images),
                write_mib_s=mib * 1e9 / (written - start), synced_mib_s=mib * 1e9 / (flushed - start),
                write_ns=written - start, sync_ns=flushed - written, random_read_ns=reads,
                advised_read_ns=advised)


def summarize(trials):
    baseline = trials['npy'][0]['file_bytes']
    table = {}
    for name, rows in trials.items():
        size, = {r['file_bytes'] for r in rows}
        reads = np.array([r['random_read_ns'] for r in rows]) / 1e6
        rate = float(np.median([r['write_mib_s'] for r in rows]))
        p95 = float(np.percentile(reads, 95))
        table[name] = dict(file_bytes=size, ratio=baseline / size, savings=1 - size / baseline,
                           write_mib_s=rate, synced_mib_s=float(np.median([r['synced_mib_s'] for r in rows])),
                           p50_ms=float(np.median(reads)), p95_ms=p95,
                           eligible=size <= .70 * baseline and rate >= 160 and p95 <= 5)
        if rows[0]['advised_read_ns']:
            cold = np.array([r['advised_read_ns'] for r in rows]) / 1e6
            table[name].update(advised_p50_ms=float(np.median(cold)),
                               advised_p95_ms=float(np.percentile(cold, 95)))
    ok = [k for k, v in table.items() if v['eligible']]
    if not ok:
        return table, 'npy'
    best = max(table[k]['savings'] for k in ok)
    near = [k for k in ok if table[k]['savings'] >= best - .02]
    return table, max(near, key=lambda k: table[k]['write_mib_s'])


def benchmark(recording, output, indexed):
    run = RecordingReader(recording)
    actor = 'ego_vehicle'
    names = sorted(k for k, v in run.sensors[actor].items() if v == RT_DISTANCE)
    check(len(names) == 6 and run.count == 60 and run.step == 1, 'Expected six lenses and 60 ticks')
    images, sources = [], []
    for frame in run.frames(actor, names, world=False):
        for name in names:
            path = frame.observations[name].path
            check(path.suffix == '.npy', 'Use the original uncompressed recording')
            image = read_distance(path, 480, 640)
            images.append(image)
            sources.append(dict(frame=frame.frame, lens=name, sha256=hashlib.sha256(image).hexdigest()))
    check(len(images) == 360, 'Incomplete source')
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / 'inputs.json', sources)
    plan = ('npy', 'zst') if indexed else PLAN
    report = dict(recording=str(run.root), indexed=indexed, python=platform.python_version(), numpy=np.__version__,
                  lz4=lz4.__version__, zstandard=zstd.__version__, seed=17, rounds=3,
                  raw_bytes=sum(a.nbytes for a in images), frames=len(images),
                  affinity=sorted(os.sched_getaffinity(0)), trials={k: [] for k in plan})
    for iteration in range(report['rounds']):
        order = list(range(len(images)))
        random.Random(report['seed'] + iteration).shuffle(order)
        offset = iteration * 3 % len(plan)
        for method in plan[offset:] + plan[:offset]:
            with TemporaryDirectory(dir=output) as folder:
                stats = measure(Path(folder), images, order, method, indexed)
            report['trials'][method].append(stats)
            atomic_json(output / 'measurements.json', report)
            print(iteration + 1, method, stats['file_bytes'], round(stats['write_mib_s'], 2), flush=True)
    table, winner = summarize(report['trials'])
    result = dict(summary=table, selected=winner)
    atomic_json(output / 'report.json', result)
    print('Selected', winner)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--indexed', action='store_true',
                        help='Compare production codecs including validation, raw SHA-256 and post-fadvise reads')
    args = parser.parse_args()
    benchmark(args.recording, args.output, args.indexed)
