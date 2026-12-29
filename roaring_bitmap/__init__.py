"""Roaring-bitmap-style compressed bitmap engine, from scratch.

Public API:
    RoaringBitmap - compressed set of uint32 values
    ArrayContainer, BitsetContainer, RunContainer - 16-bit chunk containers
    serialize / deserialize - binary format with CRC32 integrity check
"""

from .bitmap import RoaringBitmap, MAX_VALUE
from .containers import ArrayContainer, BitsetContainer, RunContainer
from .serialization import serialize, deserialize

__all__ = [
    "RoaringBitmap",
    "MAX_VALUE",
    "ArrayContainer",
    "BitsetContainer",
    "RunContainer",
    "serialize",
    "deserialize",
]

__version__ = "1.0.0"
