"""16-bit chunk containers for a Roaring-bitmap-style compressed bitmap.

A 32-bit value ``x`` is split into a high key ``x >> 16`` and a low part
``x & 0xFFFF``.  All values sharing a key live in one *container* that stores
only the low 16 bits.  Three container types are implemented, mirroring the
design of the Roaring Bitmap format (Chambi et al.):

* :class:`ArrayContainer`  - sorted list of uint16 values.  Best when sparse.
* :class:`BitsetContainer` - a fixed 8 KiB bitset (65536 bits).  Best when
  dense and unstructured.  Internally a Python ``int`` used as a bit array,
  which makes AND/OR/XOR run as fast C-level big-int operations.
* :class:`RunContainer`    - list of ``[start, end]`` runs.  Best when the
  data is clustered into intervals.

Containers convert automatically: after every mutation the bitmap asks
:func:`maybe_convert` whether another representation would be smaller, and
binary operations always return the smallest representation for the result.
The choice is made by comparing exact serialised sizes:

    array : 2 * cardinality bytes
    bitset: 8192 bytes
    run   : 2 + 4 * number_of_runs bytes
"""

from __future__ import annotations

import bisect

CHUNK_BITS = 65536
CHUNK_MAX = CHUNK_BITS - 1
BITSET_BYTES = CHUNK_BITS // 8
ARRAY_MAX_CARDINALITY = 4096
FULL_MASK = (1 << CHUNK_BITS) - 1

TYPE_ARRAY = 0
TYPE_BITSET = 1
TYPE_RUN = 2


def _check_low(value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("container values must be ints")
    if not 0 <= value <= CHUNK_MAX:
        raise ValueError(f"container value out of range: {value}")


def values_to_runs(values):
    """Convert a sorted iterable of ints to a list of [start, end] runs."""
    runs = []
    for v in values:
        if runs and v == runs[-1][1] + 1:
            runs[-1][1] = v
        elif runs and v <= runs[-1][1]:
            continue  # duplicate / overlap guard
        else:
            runs.append([v, v])
    return runs


def count_runs_in_sorted(values) -> int:
    runs = 0
    prev = -2
    for v in values:
        if v != prev + 1:
            runs += 1
        prev = v
    return runs


def count_runs_capped(values, cap: int) -> int:
    """Run count, but stops early once it exceeds ``cap`` (returns > cap)."""
    runs = 0
    prev = -2
    for v in values:
        if v != prev + 1:
            runs += 1
            if runs > cap:
                return runs
        prev = v
    return runs


def _set_bit_positions(bits: int):
    """Yield indices of set bits in ascending order.

    Scans the little-endian byte representation as uint64 words: far
    faster in Python than repeatedly masking an 8 KiB big-int, and 8x
    fewer loop iterations than a byte scan.
    """
    if bits == 0:
        return
    nbytes = (bits.bit_length() + 7) // 8
    nbytes += (-nbytes) % 8
    words = memoryview(bits.to_bytes(nbytes, "little")).cast("Q")
    for i, word in enumerate(words):
        base = i << 6
        while word:
            lsb = word & -word
            yield base + lsb.bit_length() - 1
            word ^= lsb


def runs_from_bits(bits: int):
    """Extract [start, end] runs from a bitset int using edge masks.

    A bit starts a run when it is set and its predecessor is clear:
    ``bits & ~((bits << 1) & FULL_MASK)``.  Symmetrically for run ends.
    """
    starts = bits & ~((bits << 1) & FULL_MASK)
    ends = bits & ~(bits >> 1)
    return [[s, e] for s, e in zip(_set_bit_positions(starts),
                                    _set_bit_positions(ends))]


def count_runs_in_bits(bits: int) -> int:
    return (bits & ~((bits << 1) & FULL_MASK)).bit_count()


def bits_from_values(values) -> int:
    data = bytearray(BITSET_BYTES)
    for v in values:
        data[v >> 3] |= 1 << (v & 7)
    return int.from_bytes(data, "little")


def bits_from_runs(runs) -> int:
    bits = 0
    for start, end in runs:
        bits |= ((1 << (end - start + 1)) - 1) << start
    return bits


def serialised_sizes(cardinality: int, num_runs: int):
    """Exact payload sizes (bytes) for the three representations."""
    return {
        "array": 2 * cardinality,
        "bitset": BITSET_BYTES,
        "run": 2 + 4 * num_runs,
    }


def best_type(cardinality: int, num_runs: int) -> str:
    sizes = serialised_sizes(cardinality, num_runs)
    # Tie-break towards array, then run, then bitset (cheaper iteration).
    return min(sizes, key=lambda k: (sizes[k], {"array": 0, "run": 1,
                                                 "bitset": 2}[k]))


class Container:
    """Base class.  ``cardinality`` is maintained incrementally."""

    type_id = -1
    type_name = "base"

    def __init__(self, cardinality: int = 0):
        self.cardinality = cardinality

    # -- interface implemented by subclasses -------------------------------
    def contains(self, value: int) -> bool:
        raise NotImplementedError

    def add(self, value: int) -> bool:
        raise NotImplementedError

    def remove(self, value: int) -> bool:
        raise NotImplementedError

    def __iter__(self):
        raise NotImplementedError

    def to_list(self):
        return list(self)

    def to_runs(self):
        return values_to_runs(self)

    def to_bits(self) -> int:
        return bits_from_values(self)

    def num_runs(self) -> int:
        return count_runs_in_sorted(self)

    def rank(self, value: int) -> int:
        """Number of stored values strictly below ``value``."""
        return sum(1 for v in self if v < value)

    def select(self, k: int) -> int:
        for i, v in enumerate(self):
            if i == k:
                return v
        raise IndexError(k)

    def payload_size(self) -> int:
        return serialised_sizes(self.cardinality, self.num_runs())[self.type_name]

    def __len__(self):
        return self.cardinality

    def __contains__(self, value):
        return self.contains(value)

    def __repr__(self):
        return f"{type(self).__name__}(cardinality={self.cardinality})"


class ArrayContainer(Container):
    """Sorted list of uint16 values; binary-search membership."""

    type_id = TYPE_ARRAY
    type_name = "array"

    def __init__(self, values=()):
        self.values = sorted(set(values))
        for v in self.values:
            _check_low(v)
        super().__init__(len(self.values))

    @classmethod
    def _from_sorted(cls, values):
        obj = cls.__new__(cls)
        obj.values = list(values)
        obj.cardinality = len(obj.values)
        return obj

    def contains(self, value):
        i = bisect.bisect_left(self.values, value)
        return i < len(self.values) and self.values[i] == value

    def add(self, value):
        _check_low(value)
        i = bisect.bisect_left(self.values, value)
        if i < len(self.values) and self.values[i] == value:
            return False
        self.values.insert(i, value)
        self.cardinality += 1
        return True

    def remove(self, value):
        i = bisect.bisect_left(self.values, value)
        if i >= len(self.values) or self.values[i] != value:
            return False
        del self.values[i]
        self.cardinality -= 1
        return True

    def __iter__(self):
        return iter(self.values)

    def to_list(self):
        return list(self.values)

    def rank(self, value):
        return bisect.bisect_left(self.values, value)

    def select(self, k):
        return self.values[k]


class BitsetContainer(Container):
    """Fixed 8 KiB bitset stored as a Python int (65536 bits)."""

    type_id = TYPE_BITSET
    type_name = "bitset"

    def __init__(self, bits: int = 0, cardinality: int = None):
        self.bits = bits & FULL_MASK
        self._bytes_cache = None
        super().__init__(self.bits.bit_count() if cardinality is None
                         else cardinality)

    @classmethod
    def from_values(cls, values):
        return cls(bits_from_values(values))

    @classmethod
    def from_bytes(cls, data: bytes):
        if len(data) != BITSET_BYTES:
            raise ValueError("bitset payload must be exactly 8192 bytes")
        return cls(int.from_bytes(data, "little"))

    def to_bytes(self) -> bytes:
        # Cached: contains()/rank()/select() read through this instead of
        # shifting/masking the 8 KiB int on every query.  Invalidated on
        # mutation.  (In-memory only; serialised size is unchanged.)
        if self._bytes_cache is None:
            self._bytes_cache = self.bits.to_bytes(BITSET_BYTES, "little")
        return self._bytes_cache

    def contains(self, value):
        if not 0 <= value <= CHUNK_MAX:
            return False
        return (self.to_bytes()[value >> 3] >> (value & 7)) & 1 == 1

    def to_list(self):
        return list(_set_bit_positions(self.bits))

    def select(self, k):
        if k < 0:
            raise IndexError(k)
        for i, byte in enumerate(self.to_bytes()):
            count = byte.bit_count()
            if k < count:
                while True:
                    lsb = byte & -byte
                    if k == 0:
                        return (i << 3) + lsb.bit_length() - 1
                    byte ^= lsb
                    k -= 1
            k -= count
        raise IndexError(k)

    def add(self, value):
        _check_low(value)
        mask = 1 << value
        if self.bits & mask:
            return False
        self.bits |= mask
        self._bytes_cache = None
        self.cardinality += 1
        return True

    def remove(self, value):
        if not self.contains(value):
            return False
        self.bits &= ~(1 << value)
        self._bytes_cache = None
        self.cardinality -= 1
        return True

    def __iter__(self):
        return _set_bit_positions(self.bits)

    def to_bits(self):
        return self.bits

    def to_runs(self):
        return runs_from_bits(self.bits)

    def num_runs(self):
        return count_runs_in_bits(self.bits)

    def rank(self, value):
        if value <= 0:
            return 0
        if value > CHUNK_BITS:
            return self.cardinality
        data = self.to_bytes()
        whole = int.from_bytes(data[:value >> 3], "little").bit_count()
        rem = value & 7
        if rem:
            whole += (data[value >> 3] & ((1 << rem) - 1)).bit_count()
        return whole

    def payload_size(self):
        return BITSET_BYTES


class RunContainer(Container):
    """List of disjoint, sorted, non-adjacent [start, end] runs."""

    type_id = TYPE_RUN
    type_name = "run"

    def __init__(self, runs=()):
        cleaned = []
        for start, end in sorted((int(s), int(e)) for s, e in runs):
            _check_low(start)
            _check_low(end)
            if end < start:
                raise ValueError("run end before start")
            if cleaned and start <= cleaned[-1][1] + 1:
                cleaned[-1][1] = max(cleaned[-1][1], end)
            else:
                cleaned.append([start, end])
        self.runs = cleaned
        super().__init__(sum(e - s + 1 for s, e in cleaned))

    @classmethod
    def _from_clean(cls, runs):
        obj = cls.__new__(cls)
        obj.runs = [list(r) for r in runs]
        obj.cardinality = sum(e - s + 1 for s, e in obj.runs)
        return obj

    def _find(self, value):
        """Index of the run that could contain value (last start <= value)."""
        return bisect.bisect_right(self.runs, value, key=lambda r: r[0]) - 1

    def contains(self, value):
        i = self._find(value)
        return i >= 0 and self.runs[i][0] <= value <= self.runs[i][1]

    def add(self, value):
        _check_low(value)
        i = self._find(value)
        if i >= 0 and value <= self.runs[i][1]:
            return False
        merge_left = i >= 0 and self.runs[i][1] == value - 1
        j = i + 1
        merge_right = j < len(self.runs) and self.runs[j][0] == value + 1
        if merge_left and merge_right:
            self.runs[i][1] = self.runs[j][1]
            del self.runs[j]
        elif merge_left:
            self.runs[i][1] = value
        elif merge_right:
            self.runs[j][0] = value
        else:
            self.runs.insert(j, [value, value])
        self.cardinality += 1
        return True

    def remove(self, value):
        i = self._find(value)
        if i < 0 or not (self.runs[i][0] <= value <= self.runs[i][1]):
            return False
        start, end = self.runs[i]
        if start == end:
            del self.runs[i]
        elif value == start:
            self.runs[i][0] = start + 1
        elif value == end:
            self.runs[i][1] = end - 1
        else:
            self.runs[i][1] = value - 1
            self.runs.insert(i + 1, [value + 1, end])
        self.cardinality -= 1
        return True

    def __iter__(self):
        for start, end in self.runs:
            yield from range(start, end + 1)

    def to_runs(self):
        return [list(r) for r in self.runs]

    def to_bits(self):
        return bits_from_runs(self.runs)

    def num_runs(self):
        return len(self.runs)

    def rank(self, value):
        total = 0
        for start, end in self.runs:
            if value <= start:
                break
            total += min(end, value - 1) - start + 1
        return total

    def select(self, k):
        if k < 0:
            raise IndexError(k)
        for start, end in self.runs:
            size = end - start + 1
            if k < size:
                return start + k
            k -= size
        raise IndexError(k)

    def payload_size(self):
        return 2 + 4 * len(self.runs)


# --------------------------------------------------------------------------
# Construction / conversion helpers
# --------------------------------------------------------------------------

def container_from_sorted_values(values):
    """Build the smallest container for a sorted, deduplicated value list."""
    if not values:
        return None
    card = len(values)
    if card > ARRAY_MAX_CARDINALITY:
        # Array already loses; run only beats bitset below 2048 runs.
        num_runs = count_runs_capped(values, BITSET_BYTES // 4)
        if num_runs > BITSET_BYTES // 4:
            return BitsetContainer(bits_from_values(values), card)
    else:
        num_runs = count_runs_in_sorted(values)
    kind = best_type(card, num_runs)
    if kind == "array":
        return ArrayContainer._from_sorted(values)
    if kind == "run":
        return RunContainer._from_clean(values_to_runs(values))
    return BitsetContainer(bits_from_values(values), card)


def container_from_bits(bits: int):
    bits &= FULL_MASK
    if bits == 0:
        return None
    card = bits.bit_count()
    num_runs = count_runs_in_bits(bits)
    kind = best_type(card, num_runs)
    if kind == "bitset":
        return BitsetContainer(bits, card)
    if kind == "run":
        return RunContainer._from_clean(runs_from_bits(bits))
    return ArrayContainer._from_sorted(list(_set_bit_positions(bits)))


def container_from_runs(runs):
    """Build the smallest container for a clean run list (may be empty)."""
    runs = [list(r) for r in runs if r[1] >= r[0]]
    if not runs:
        return None
    card = sum(e - s + 1 for s, e in runs)
    kind = best_type(card, len(runs))
    if kind == "run":
        return RunContainer._from_clean(runs)
    if kind == "array":
        values = []
        for s, e in runs:
            values.extend(range(s, e + 1))
        return ArrayContainer._from_sorted(values)
    return BitsetContainer(bits_from_runs(runs), card)


def maybe_convert(container: Container):
    """Convert after a mutation if another representation is now smaller.

    Cheap threshold checks first so single-element updates stay fast:
    arrays only convert once they pass 4096 values, bitsets only once they
    drop to 4096 values or become run-dominated, run containers only once
    their run list outgrows the alternatives.
    """
    if container.cardinality == 0:
        return None
    if isinstance(container, ArrayContainer):
        if container.cardinality > ARRAY_MAX_CARDINALITY:
            return container_from_sorted_values(container.values)
        return container
    if isinstance(container, BitsetContainer):
        if container.cardinality <= ARRAY_MAX_CARDINALITY:
            return container_from_bits(container.bits)
        # Run-domination check is throttled: counting runs touches the
        # whole 8 KiB bitset, so only re-check every 512 mutations.
        container._mutations = getattr(container, "_mutations", 0) + 1
        if container._mutations % 512 == 0 and \
                2 + 4 * container.num_runs() < BITSET_BYTES // 2:
            return container_from_bits(container.bits)
        return container
    if isinstance(container, RunContainer):
        run_size = 2 + 4 * len(container.runs)
        if run_size > min(2 * container.cardinality, BITSET_BYTES):
            return container_from_runs(container.runs)
        return container
    return container


# --------------------------------------------------------------------------
# Binary operations between containers
# --------------------------------------------------------------------------

def _array_and(a, b):
    i = j = 0
    out = []
    va, vb = a.values, b.values
    while i < len(va) and j < len(vb):
        if va[i] == vb[j]:
            out.append(va[i]); i += 1; j += 1
        elif va[i] < vb[j]:
            i += 1
        else:
            j += 1
    return out


def _array_or(a, b):
    i = j = 0
    out = []
    va, vb = a.values, b.values
    while i < len(va) and j < len(vb):
        if va[i] == vb[j]:
            out.append(va[i]); i += 1; j += 1
        elif va[i] < vb[j]:
            out.append(va[i]); i += 1
        else:
            out.append(vb[j]); j += 1
    out.extend(va[i:]); out.extend(vb[j:])
    return out


def _array_xor(a, b):
    i = j = 0
    out = []
    va, vb = a.values, b.values
    while i < len(va) and j < len(vb):
        if va[i] == vb[j]:
            i += 1; j += 1
        elif va[i] < vb[j]:
            out.append(va[i]); i += 1
        else:
            out.append(vb[j]); j += 1
    out.extend(va[i:]); out.extend(vb[j:])
    return out


def _array_andnot(a, b):
    j = 0
    out = []
    vb = b.values
    for v in a.values:
        while j < len(vb) and vb[j] < v:
            j += 1
        if j >= len(vb) or vb[j] != v:
            out.append(v)
    return out


def _runs_and(ra, rb):
    i = j = 0
    out = []
    while i < len(ra) and j < len(rb):
        s = max(ra[i][0], rb[j][0])
        e = min(ra[i][1], rb[j][1])
        if s <= e:
            out.append([s, e])
        if ra[i][1] < rb[j][1]:
            i += 1
        else:
            j += 1
    return out


def _runs_or(ra, rb):
    merged = sorted([list(r) for r in ra] + [list(r) for r in rb])
    out = []
    for s, e in merged:
        if out and s <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def _runs_andnot(ra, rb):
    out = []
    j = 0
    for s, e in ra:
        cur = s
        while j < len(rb) and rb[j][1] < cur:
            j += 1
        k = j
        while k < len(rb) and rb[k][0] <= e:
            if rb[k][0] > cur:
                out.append([cur, min(rb[k][0] - 1, e)])
            cur = max(cur, rb[k][1] + 1)
            if cur > e:
                break
            k += 1
        if cur <= e:
            out.append([cur, e])
    return out


def _runs_xor(ra, rb):
    return _runs_andnot(_runs_or(ra, rb), _runs_and(ra, rb))


# Above this size, CPython's C-implemented set algebra beats a Python
# two-pointer merge by an order of magnitude; below it the merge wins
# because it avoids hashing.  (In a compiled Roaring implementation the
# merge/galloping path is used at every size.)
_SET_OP_THRESHOLD = 64


def container_and(a: Container, b: Container):
    if isinstance(a, BitsetContainer) or isinstance(b, BitsetContainer):
        return container_from_bits(a.to_bits() & b.to_bits())
    if isinstance(a, ArrayContainer) and isinstance(b, ArrayContainer):
        if min(a.cardinality, b.cardinality) > _SET_OP_THRESHOLD:
            return container_from_sorted_values(
                sorted(set(a.values) & set(b.values)))
        return container_from_sorted_values(_array_and(a, b))
    return container_from_runs(_runs_and(a.to_runs(), b.to_runs()))


def container_or(a: Container, b: Container):
    if isinstance(a, BitsetContainer) or isinstance(b, BitsetContainer):
        return container_from_bits(a.to_bits() | b.to_bits())
    if isinstance(a, ArrayContainer) and isinstance(b, ArrayContainer):
        if min(a.cardinality, b.cardinality) > _SET_OP_THRESHOLD:
            return container_from_sorted_values(
                sorted(set(a.values) | set(b.values)))
        return container_from_sorted_values(_array_or(a, b))
    return container_from_runs(_runs_or(a.to_runs(), b.to_runs()))


def container_xor(a: Container, b: Container):
    if isinstance(a, BitsetContainer) or isinstance(b, BitsetContainer):
        return container_from_bits(a.to_bits() ^ b.to_bits())
    if isinstance(a, ArrayContainer) and isinstance(b, ArrayContainer):
        if min(a.cardinality, b.cardinality) > _SET_OP_THRESHOLD:
            return container_from_sorted_values(
                sorted(set(a.values) ^ set(b.values)))
        return container_from_sorted_values(_array_xor(a, b))
    return container_from_runs(_runs_xor(a.to_runs(), b.to_runs()))


def container_andnot(a: Container, b: Container):
    """Values in ``a`` that are not in ``b``."""
    if isinstance(a, BitsetContainer) or isinstance(b, BitsetContainer):
        return container_from_bits(a.to_bits() & ~b.to_bits())
    if isinstance(a, ArrayContainer) and isinstance(b, ArrayContainer):
        if min(a.cardinality, b.cardinality) > _SET_OP_THRESHOLD:
            return container_from_sorted_values(
                sorted(set(a.values) - set(b.values)))
        return container_from_sorted_values(_array_andnot(a, b))
    return container_from_runs(_runs_andnot(a.to_runs(), b.to_runs()))
