"""Bit-level round trips and corruption detection for one independent RT distance frame."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import zstandard as zstd

from core.rt_distance import byte_planes, read_distance, read_indexed_distance, write_distance


class DistanceCodecTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.folder / '0000000123.zst'
        self.image = np.array([[0, -0., 1e5], [1e5, 0., 1.]], '<f4')
        self.image.view('<u4')[1, 1] = 1
        self.digest = write_distance(self.path, self.image)

    def test_exact_bits_and_independent_decoder(self):
        self.assertEqual(self.digest, hashlib.sha256(self.image.tobytes()).hexdigest())
        data = read_indexed_distance(self.path, 2, 3, self.digest)
        self.assertEqual(data.tobytes(), self.image.tobytes())
        raw = zstd.ZstdDecompressor().decompress(self.path.read_bytes())
        planes = np.load(BytesIO(raw), allow_pickle=False)
        self.assertEqual(planes.shape, (4, 2, 3))
        self.assertEqual(planes.dtype, np.uint8)
        for y, row in enumerate(self.image.view('<u4')):
            word = 0
            for x, expected in enumerate(row):
                step = int.from_bytes(planes[:, y, x].tobytes(), 'little')
                word = (word + step) % (1 << 32)
                self.assertEqual(word, expected)

    def test_singleton_dimensions_and_parallel_writers(self):
        def round_trip(i):
            shape = ((1, 1), (1, 17), (19, 1), (17, 29))[i % 4]
            a = np.random.default_rng(i).integers(0, 0x47c35001, size=shape, dtype='u4').view('<f4')
            path = self.folder / f'{i:010d}.zst'
            before = a.tobytes()
            digest = write_distance(path, a)
            self.assertEqual(a.tobytes(), before)
            self.assertEqual(read_indexed_distance(path, *shape, digest).tobytes(), before)
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(round_trip, range(30)))

    def test_reject_incomplete_duplicate_or_damaged_frame(self):
        payload = self.path.read_bytes()
        broken = bytearray(payload)
        broken[-1] ^= 1
        for damaged in (b'', payload[:6], payload[:-1], broken, payload + b'x', payload + payload):
            with self.subTest(size=len(damaged)), self.assertRaisesRegex(ValueError, 'distance'):
                self.path.write_bytes(damaged)
                read_distance(self.path, 2, 3)

    def test_reject_wrong_shape_dtype_length_or_encoding(self):
        with self.assertRaisesRegex(ValueError, 'distance'):
            read_distance(self.path, 3, 2)
        planes = byte_planes(self.image)
        for data, checksum, extra in ((planes, False, b''), (planes, True, b'x'),
                                      (planes.astype('i1'), True, b''), (self.image, True, b''),
                                      (np.asfortranarray(planes), True, b'')):
            stream = BytesIO()
            np.save(stream, data)
            compressed = zstd.ZstdCompressor(write_checksum=checksum).compress(stream.getvalue() + extra)
            self.path.write_bytes(compressed)
            with self.subTest(dtype=data.dtype, checksum=checksum), self.assertRaisesRegex(ValueError, 'distance'):
                read_distance(self.path, 2, 3)

    def test_reject_numeric_damage_even_with_valid_checksum(self):
        self.image[1, 2] = np.nan
        stream = BytesIO()
        np.save(stream, byte_planes(self.image))
        self.path.write_bytes(zstd.ZstdCompressor(write_checksum=True).compress(stream.getbuffer()))
        with self.assertRaisesRegex(ValueError, 'distance'):
            read_distance(self.path, 2, 3)
