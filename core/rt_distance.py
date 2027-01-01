"""One independent, checksummed Zstandard frame per CARLA RT distance image."""

import hashlib
from io import BytesIO

import numpy as np
import zstandard as zstd

from config.sensor_catalog import RT_DISTANCE_FORMAT
from core import check


def byte_planes(image, *, delta=True):
    """Keep the first word of each row. All differences wrap modulo 2**32."""
    h, w = image.shape
    words = image.view("<u4")
    if delta:
        differences = np.empty_like(words)
        differences[:, 0] = words[:, 0]
        np.subtract(words[:, 1:], words[:, :-1], out=differences[:, 1:])
        words = differences
    return words.view("u1").reshape(h, w, 4).transpose(2, 0, 1).copy()


def restore_planes(planes, *, delta=True):
    _, h, w = planes.shape
    words = np.empty((h, w), dtype="<u4")
    # Four strided copies are faster than a generic 3-D transpose and copy.
    octets = words.view("u1").reshape(h, w, 4)
    for i in range(4):
        octets[:, :, i] = planes[i]
    if delta:
        np.add.accumulate(words, axis=1, dtype="<u4", out=words)
    return words.view("<f4")


def validate_distance(image, label):
    if (
        image.ndim != 2
        or image.dtype != np.dtype("<f4")
        or not image.size
        or not image.flags.c_contiguous
        or not np.isfinite(image).all()
        or image.min() < 0
        or image.max() > RT_DISTANCE_FORMAT["miss_value"]
    ):
        raise ValueError(f"{label}: invalid float32 ray distance in metres")


def write_distance(path, image):
    """Return the digest of the original callback bytes, before any transforms."""
    validate_distance(image, path)
    digest, stream = hashlib.sha256(image).hexdigest(), BytesIO()
    np.save(stream, byte_planes(image), allow_pickle=False)
    # Each recorder worker owns its compressor. Do not share an active context.
    compressor = zstd.ZstdCompressor(
        level=RT_DISTANCE_FORMAT["level"], write_checksum=True
    )
    path.write_bytes(compressor.compress(stream.getbuffer()))
    return digest


def _decompress(path, height, width):
    size = height * width * 4
    if path.stat().st_size > size * 2 + 4096:
        raise ValueError(f"{path}: oversized distance file")
    compressed = path.read_bytes()
    try:
        params = zstd.get_frame_parameters(compressed)
        check(
            params.has_checksum and size < params.content_size <= size + 4096,
            "unexpected checksum or content size",
        )
        raw = zstd.ZstdDecompressor().decompress(compressed, allow_extra_data=False)
        # Check the NPY header and payload length before allocating from any declared shape.
        stream = BytesIO(raw)
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError("expected NPY v1")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        if (
            shape != (4, height, width)
            or fortran
            or dtype != np.uint8
            or len(raw) - stream.tell() != size
        ):
            raise ValueError("unexpected byte-plane layout")
        planes = np.frombuffer(raw, dtype=np.uint8, offset=stream.tell()).reshape(shape)
    except (ValueError, EOFError, zstd.ZstdError) as exc:
        raise ValueError(f"{path}: invalid compressed distance ({exc})") from exc
    return restore_planes(planes)


def read_distance(path, height, width):
    """Read a single file by extension. Indexed readers also check the source digest."""
    if path.suffix == ".zst":
        data = _decompress(path, height, width)
    elif path.suffix == ".npy":
        with path.open("rb") as stream:
            try:
                data = np.lib.format.read_array(stream, allow_pickle=False)
            except (ValueError, EOFError) as exc:
                raise ValueError(f"{path}: invalid distance NPY ({exc})") from exc
            if (
                data.shape != (height, width)
                or data.dtype != np.float32
                or stream.read(1)
            ):
                raise ValueError(
                    f"{path}: expected a single {width} × {height} float32 distance image"
                )
    else:
        raise ValueError(f"{path}: unknown distance format")
    validate_distance(data, path)
    return data


def read_indexed_distance(path, height, width, raw_sha256):
    data = read_distance(path, height, width)
    if path.suffix == ".zst" or raw_sha256 is not None:
        check(
            hashlib.sha256(data).hexdigest() == raw_sha256,
            f"{path}: distance raw SHA-256 missing or mismatched",
        )
    return data
