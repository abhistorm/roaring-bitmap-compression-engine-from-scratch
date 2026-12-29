"""RoaringBitmap: a compressed bitmap over the 32-bit unsigned universe.

Values are split into a high 16-bit key and a low 16-bit part stored in a
container (see :mod:`roaring_bitmap.containers`).  The public API mirrors a
Python ``set`` of ints plus bitmap-specific operations: AND / OR / XOR /
ANDNOT, rank, select, and compact serialisation with a CRC32 integrity
check.
"""

from __future__ import annotations

from .containers import (
    ArrayContainer, BitsetContainer, RunContainer,
    container_and, container_andnot, container_from_sorted_values,
    container_or, container_xor, maybe_convert,
)

MAX_VALUE = (1 << 32) - 1


def _check_value(value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("bitmap values must be ints")
    if not 0 <= value <= MAX_VALUE:
        raise ValueError(f"value out of 32-bit unsigned range: {value}")


class RoaringBitmap:
    """Compressed set of uint32 values with fast set algebra."""

    __slots__ = ("_containers", "_cardinality")

    def __init__(self, values=()):
        self._containers = {}          # key (high 16 bits) -> Container
        self._cardinality = 0
        if values:
            other = self.from_iterable(values)
            self._containers = other._containers
            self._cardinality = other._cardinality

    # -- construction -------------------------------------------------------
    @classmethod
    def from_iterable(cls, values) -> "RoaringBitmap":
        """Bulk-build from any iterable of ints (sorted internally)."""
        vals = sorted(set(values))
        for v in vals:
            _check_value(v)
        obj = cls.__new__(cls)
        obj._containers = {}
        obj._cardinality = len(vals)
        i = 0
        n = len(vals)
        while i < n:
            key = vals[i] >> 16
            j = i
            while j < n and (vals[j] >> 16) == key:
                j += 1
            lows = [v & 0xFFFF for v in vals[i:j]]
            obj._containers[key] = container_from_sorted_values(lows)
            i = j
        return obj

    @classmethod
    def from_sorted(cls, values) -> "RoaringBitmap":
        """Bulk-build from an already sorted, deduplicated iterable."""
        vals = list(values)
        for prev, cur in zip(vals, vals[1:]):
            if cur <= prev:
                raise ValueError("from_sorted requires strictly increasing input")
        return cls.from_iterable(vals)

    @classmethod
    def from_range(cls, start: int, stop: int, step: int = 1) -> "RoaringBitmap":
        return cls.from_iterable(range(start, stop, step))

    def copy(self) -> "RoaringBitmap":
        return RoaringBitmap.from_iterable(self)

    # -- single-element operations ------------------------------------------
    def add(self, value: int) -> bool:
        """Add ``value``; return True if it was not already present."""
        _check_value(value)
        key, low = value >> 16, value & 0xFFFF
        container = self._containers.get(key)
        if container is None:
            self._containers[key] = ArrayContainer([low])
            self._cardinality += 1
            return True
        if container.add(low):
            self._cardinality += 1
            converted = maybe_convert(container)
            if converted is not container:
                self._containers[key] = converted
            return True
        return False

    def discard(self, value: int) -> bool:
        """Remove ``value`` if present; return True if it was present."""
        _check_value(value)
        key, low = value >> 16, value & 0xFFFF
        container = self._containers.get(key)
        if container is None or not container.remove(low):
            return False
        self._cardinality -= 1
        converted = maybe_convert(container)
        if converted is None:
            del self._containers[key]
        elif converted is not container:
            self._containers[key] = converted
        return True

    def remove(self, value: int) -> None:
        if not self.discard(value):
            raise KeyError(value)

    def update(self, values) -> None:
        for v in values:
            self.add(v)

    def clear(self) -> None:
        self._containers.clear()
        self._cardinality = 0

    def __contains__(self, value) -> bool:
        if not isinstance(value, int) or isinstance(value, bool):
            return False
        if not 0 <= value <= MAX_VALUE:
            return False
        container = self._containers.get(value >> 16)
        return container is not None and container.contains(value & 0xFFFF)

    # -- size / iteration ----------------------------------------------------
    def __len__(self) -> int:
        return self._cardinality

    def cardinality(self) -> int:
        return self._cardinality

    def is_empty(self) -> bool:
        return self._cardinality == 0

    def __iter__(self):
        for key in sorted(self._containers):
            base = key << 16
            for low in self._containers[key]:
                yield base | low

    def to_list(self):
        return list(self)

    def to_set(self):
        return set(self)

    def minimum(self) -> int:
        if not self._containers:
            raise ValueError("minimum of empty bitmap")
        key = min(self._containers)
        return (key << 16) | next(iter(self._containers[key]))

    def maximum(self) -> int:
        if not self._containers:
            raise ValueError("maximum of empty bitmap")
        key = max(self._containers)
        container = self._containers[key]
        return (key << 16) | container.select(container.cardinality - 1)

    # -- rank / select --------------------------------------------------------
    def rank(self, value: int) -> int:
        """Number of stored values strictly below ``value``."""
        if value <= 0:
            return 0
        if value > MAX_VALUE:
            return self._cardinality
        key, low = value >> 16, value & 0xFFFF
        total = 0
        for k, container in self._containers.items():
            if k < key:
                total += container.cardinality
            elif k == key:
                total += container.rank(low)
        return total

    def select(self, k: int) -> int:
        """The k-th smallest stored value (0-indexed)."""
        if k < 0 or k >= self._cardinality:
            raise IndexError(k)
        for key in sorted(self._containers):
            container = self._containers[key]
            if k < container.cardinality:
                return (key << 16) | container.select(k)
            k -= container.cardinality
        raise IndexError(k)  # unreachable given the bounds check

    # -- set algebra -----------------------------------------------------------
    def _binary_op(self, other, op, keys_mode):
        if not isinstance(other, RoaringBitmap):
            return NotImplemented
        result = RoaringBitmap.__new__(RoaringBitmap)
        result._containers = {}
        result._cardinality = 0
        if keys_mode == "intersection":
            keys = self._containers.keys() & other._containers.keys()
        elif keys_mode == "left":
            keys = self._containers.keys()
        else:  # union
            keys = self._containers.keys() | other._containers.keys()
        for key in keys:
            a = self._containers.get(key)
            b = other._containers.get(key)
            if a is None:
                merged = b  # only reachable for OR / XOR
                # copy so the result never aliases the operand's container
                merged = container_or(b, ArrayContainer())
            elif b is None:
                merged = container_or(a, ArrayContainer()) \
                    if keys_mode == "union" else a
                if keys_mode == "left":
                    merged = container_or(a, ArrayContainer())
            else:
                merged = op(a, b)
            if merged is not None and merged.cardinality:
                result._containers[key] = merged
                result._cardinality += merged.cardinality
        return result

    def __and__(self, other):
        return self._binary_op(other, container_and, "intersection")

    def __or__(self, other):
        return self._binary_op(other, container_or, "union")

    def __xor__(self, other):
        return self._binary_op(other, container_xor, "union")

    def __sub__(self, other):
        """ANDNOT: values in self that are not in other."""
        return self._binary_op(other, container_andnot, "left")

    and_ = __and__
    or_ = __or__
    xor = __xor__
    andnot = __sub__

    def intersection(self, other):
        return self & other

    def union(self, other):
        return self | other

    def symmetric_difference(self, other):
        return self ^ other

    def difference(self, other):
        return self - other

    def is_subset(self, other: "RoaringBitmap") -> bool:
        if self._cardinality > other._cardinality:
            return False
        return (self & other)._cardinality == self._cardinality

    def is_superset(self, other: "RoaringBitmap") -> bool:
        return other.is_subset(self)

    def intersects(self, other: "RoaringBitmap") -> bool:
        shared = self._containers.keys() & other._containers.keys()
        return any(container_and(self._containers[k], other._containers[k])
                   is not None for k in shared)

    def jaccard(self, other: "RoaringBitmap") -> float:
        union_card = (self | other)._cardinality
        if union_card == 0:
            return 1.0
        return (self & other)._cardinality / union_card

    # -- comparison -------------------------------------------------------------
    def __eq__(self, other):
        if not isinstance(other, RoaringBitmap):
            return NotImplemented
        if self._cardinality != other._cardinality:
            return False
        if self._containers.keys() != other._containers.keys():
            return False
        return all(self._containers[k].to_list()
                   == other._containers[k].to_list()
                   for k in self._containers)

    __hash__ = None

    def __repr__(self):
        return (f"RoaringBitmap(cardinality={self._cardinality}, "
                f"containers={len(self._containers)})")

    # -- introspection ------------------------------------------------------------
    def container_stats(self) -> dict:
        """Counts of each container type plus payload-size estimate."""
        stats = {"array": 0, "bitset": 0, "run": 0,
                 "containers": len(self._containers),
                 "cardinality": self._cardinality,
                 "payload_bytes": 0}
        for container in self._containers.values():
            stats[container.type_name] += 1
            stats["payload_bytes"] += container.payload_size()
        return stats

    def optimise(self) -> None:
        """Force every container into its smallest representation."""
        from .containers import container_from_bits
        for key, container in list(self._containers.items()):
            best = container_from_bits(container.to_bits())
            if best is None:
                del self._containers[key]
            else:
                self._containers[key] = best

    # -- serialisation (delegates to .serialization) ------------------------------
    def to_bytes(self) -> bytes:
        from .serialization import serialize
        return serialize(self)

    @classmethod
    def from_bytes(cls, data: bytes) -> "RoaringBitmap":
        from .serialization import deserialize
        return deserialize(data)

    def serialized_size(self) -> int:
        return len(self.to_bytes())
