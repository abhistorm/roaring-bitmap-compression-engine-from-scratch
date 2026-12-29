"""Binary serialisation with CRC32 integrity checking.

Format (all integers little-endian)::

    header   : magic b"RBM1" | version u8 | reserved u8 | num_containers u32
    entry*   : key u16 | type u8 | cardinality u32 | payload
               array payload : cardinality * u16 (strictly increasing)
               bitset payload: 8192 bytes
               run payload   : num_runs u16, then num_runs * (start u16,
                               length_minus_one u16)
    trailer  : crc32 u32 of every preceding byte

Deserialisation validates the magic, version, CRC32, key ordering,
payload lengths, cardinality consistency, and value ordering, raising
``ValueError`` on any corruption or truncation.
"""

from __future__ import annotations

import struct
import zlib

from .bitmap import RoaringBitmap
from .containers import (
    ArrayContainer, BitsetContainer, RunContainer,
    TYPE_ARRAY, TYPE_BITSET, TYPE_RUN, BITSET_BYTES,
)

MAGIC = b"RBM1"
VERSION = 1
_HEADER = struct.Struct("<4sBBI")
_ENTRY = struct.Struct("<HBI")
_CRC = struct.Struct("<I")


def serialize(bitmap: RoaringBitmap) -> bytes:
    parts = [_HEADER.pack(MAGIC, VERSION, 0, len(bitmap._containers))]
    for key in sorted(bitmap._containers):
        container = bitmap._containers[key]
        parts.append(_ENTRY.pack(key, container.type_id,
                                 container.cardinality))
        if isinstance(container, ArrayContainer):
            parts.append(struct.pack(f"<{len(container.values)}H",
                                     *container.values))
        elif isinstance(container, BitsetContainer):
            parts.append(container.to_bytes())
        elif isinstance(container, RunContainer):
            parts.append(struct.pack("<H", len(container.runs)))
            for start, end in container.runs:
                parts.append(struct.pack("<HH", start, end - start))
        else:  # pragma: no cover - defensive
            raise TypeError(f"unknown container type {type(container)}")
    body = b"".join(parts)
    return body + _CRC.pack(zlib.crc32(body) & 0xFFFFFFFF)


def deserialize(data: bytes) -> RoaringBitmap:
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("expected a bytes-like object")
    data = bytes(data)
    if len(data) < _HEADER.size + _CRC.size:
        raise ValueError("data too short to be a serialised bitmap")
    body, crc_bytes = data[:-_CRC.size], data[-_CRC.size:]
    (expected_crc,) = _CRC.unpack(crc_bytes)
    actual_crc = zlib.crc32(body) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError(
            f"CRC32 mismatch: stored {expected_crc:#010x}, "
            f"computed {actual_crc:#010x} (data is corrupt)")

    magic, version, _reserved, num_containers = _HEADER.unpack_from(body, 0)
    if magic != MAGIC:
        raise ValueError(f"bad magic {magic!r}, expected {MAGIC!r}")
    if version != VERSION:
        raise ValueError(f"unsupported format version {version}")

    offset = _HEADER.size
    containers = {}
    cardinality = 0
    prev_key = -1

    def need(n: int) -> None:
        if offset + n > len(body):
            raise ValueError("truncated serialised bitmap")

    for _ in range(num_containers):
        need(_ENTRY.size)
        key, type_id, card = _ENTRY.unpack_from(body, offset)
        offset += _ENTRY.size
        if key <= prev_key:
            raise ValueError("container keys not strictly increasing")
        prev_key = key
        if card == 0 or card > 65536:
            raise ValueError(f"invalid container cardinality {card}")

        if type_id == TYPE_ARRAY:
            need(2 * card)
            values = list(struct.unpack_from(f"<{card}H", body, offset))
            offset += 2 * card
            if any(b <= a for a, b in zip(values, values[1:])):
                raise ValueError("array container values not increasing")
            container = ArrayContainer._from_sorted(values)
        elif type_id == TYPE_BITSET:
            need(BITSET_BYTES)
            container = BitsetContainer.from_bytes(
                body[offset:offset + BITSET_BYTES])
            offset += BITSET_BYTES
            if container.cardinality != card:
                raise ValueError("bitset cardinality does not match payload")
        elif type_id == TYPE_RUN:
            need(2)
            (num_runs,) = struct.unpack_from("<H", body, offset)
            offset += 2
            if num_runs == 0:
                raise ValueError("run container with zero runs")
            need(4 * num_runs)
            runs = []
            prev_end = -2
            for _ in range(num_runs):
                start, length_minus_one = struct.unpack_from("<HH", body,
                                                             offset)
                offset += 4
                end = start + length_minus_one
                if end > 65535:
                    raise ValueError("run extends past chunk boundary")
                if start <= prev_end + 1:
                    raise ValueError("runs overlap or are adjacent")
                prev_end = end
                runs.append([start, end])
            container = RunContainer._from_clean(runs)
            if container.cardinality != card:
                raise ValueError("run cardinality does not match payload")
        else:
            raise ValueError(f"unknown container type id {type_id}")

        containers[key] = container
        cardinality += card

    if offset != len(body):
        raise ValueError("trailing bytes after last container")

    bitmap = RoaringBitmap.__new__(RoaringBitmap)
    bitmap._containers = containers
    bitmap._cardinality = cardinality
    return bitmap
