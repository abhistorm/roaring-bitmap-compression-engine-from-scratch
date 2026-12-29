"""Benchmarks vs Python ``set`` and a naive dense bitset, plus an
oracle test harness that cross-checks every operation against Python sets.

All workloads are SYNTHETIC (seeded random generation) - see README.
The naive bitset baseline stores one bit per universe element
(``universe / 8`` bytes) and uses Python big-int AND/OR, which is a strong
baseline for dense data.  Python-set size is an approximation:
``sys.getsizeof(set) + 28 * n`` (28 bytes per int object on CPython 3.11+;
small cached ints make this an over-estimate for tiny values only).
"""

from __future__ import annotations

import random
import statistics
import sys
import time

from .bitmap import RoaringBitmap

UNIVERSE = 1 << 22          # 4,194,304 possible values
REPEATS = 5


# ---------------------------------------------------------------------------
# Workload generation (synthetic, seeded)
# ---------------------------------------------------------------------------

def random_values(rng: random.Random, universe: int, density: float):
    n = max(1, int(universe * density))
    return rng.sample(range(universe), n)


def clustered_values(rng: random.Random, universe: int, density: float,
                     run_length: int = 512):
    """Values in long runs - the case run containers exist for."""
    target = max(run_length, int(universe * density))
    values = set()
    while len(values) < target:
        start = rng.randrange(0, universe - run_length)
        values.update(range(start, start + run_length))
    return sorted(values)


def make_workloads(universe: int = UNIVERSE, seed: int = 20261229):
    rng = random.Random(seed)
    specs = [
        ("random 0.01%", "random", 0.0001),
        ("random 0.1%", "random", 0.001),
        ("random 1%", "random", 0.01),
        ("random 10%", "random", 0.10),
        ("random 50%", "random", 0.50),
        ("clustered 0.1%", "clustered", 0.001),
        ("clustered 1%", "clustered", 0.01),
        ("clustered 10%", "clustered", 0.10),
    ]
    workloads = []
    for name, kind, density in specs:
        gen = random_values if kind == "random" else clustered_values
        a = gen(rng, universe, density)
        b = gen(rng, universe, density)
        workloads.append({"name": name, "kind": kind, "density": density,
                          "universe": universe, "a": a, "b": b})
    return workloads


# ---------------------------------------------------------------------------
# Naive dense bitset baseline
# ---------------------------------------------------------------------------

class NaiveBitset:
    """One bit per universe element, backed by a bytearray + big-int ops."""

    def __init__(self, values, universe):
        self.universe = universe
        self.data = bytearray(universe // 8)
        for v in values:
            self.data[v >> 3] |= 1 << (v & 7)

    def __contains__(self, v):
        return (self.data[v >> 3] >> (v & 7)) & 1 == 1

    def as_int(self):
        return int.from_bytes(self.data, "little")

    @property
    def size_bytes(self):
        return len(self.data)


def _median_ms(fn, repeats=REPEATS):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(times)


def benchmark_workload(workload):
    a_vals, b_vals = workload["a"], workload["b"]
    universe = workload["universe"]

    rb_a = RoaringBitmap.from_iterable(a_vals)
    rb_b = RoaringBitmap.from_iterable(b_vals)
    set_a, set_b = set(a_vals), set(b_vals)
    naive_a = NaiveBitset(a_vals, universe)
    naive_b = NaiveBitset(b_vals, universe)
    naive_int_a, naive_int_b = naive_a.as_int(), naive_b.as_int()

    # Correctness spot-check before timing anything.
    assert (rb_a & rb_b).to_set() == set_a & set_b
    assert (rb_a | rb_b).to_set() == set_a | set_b
    assert (rb_a ^ rb_b).to_set() == set_a ^ set_b
    assert (rb_a - rb_b).to_set() == set_a - set_b

    rng = random.Random(7)
    queries = [rng.randrange(universe) for _ in range(4000)]

    def contains_roaring():
        return sum(1 for q in queries if q in rb_a)

    def contains_set():
        return sum(1 for q in queries if q in set_a)

    def contains_naive():
        return sum(1 for q in queries if q in naive_a)

    n = len(set_a)
    result = {
        "name": workload["name"],
        "kind": workload["kind"],
        "density": workload["density"],
        "universe": universe,
        "cardinality_a": n,
        "cardinality_b": len(set_b),
        "intersection_cardinality": len(set_a & set_b),
        "sizes_bytes": {
            "roaring": len(rb_a.to_bytes()),
            "naive_bitset": naive_a.size_bytes,
            "python_set_approx": sys.getsizeof(set_a) + 28 * n,
        },
        "bits_per_element_roaring": round(len(rb_a.to_bytes()) * 8 / n, 3),
        "container_stats_a": rb_a.container_stats(),
        "latency_ms_median": {
            "build_roaring": _median_ms(
                lambda: RoaringBitmap.from_iterable(a_vals), repeats=3),
            "build_set": _median_ms(lambda: set(a_vals), repeats=3),
            "and_roaring": _median_ms(lambda: rb_a & rb_b),
            "and_set": _median_ms(lambda: set_a & set_b),
            "and_naive_int": _median_ms(lambda: naive_int_a & naive_int_b),
            "or_roaring": _median_ms(lambda: rb_a | rb_b),
            "or_set": _median_ms(lambda: set_a | set_b),
            "or_naive_int": _median_ms(lambda: naive_int_a | naive_int_b),
            "xor_roaring": _median_ms(lambda: rb_a ^ rb_b),
            "andnot_roaring": _median_ms(lambda: rb_a - rb_b),
            "contains_4000_roaring": _median_ms(contains_roaring),
            "contains_4000_set": _median_ms(contains_set),
            "contains_4000_naive": _median_ms(contains_naive),
            "iterate_roaring": _median_ms(lambda: sum(1 for _ in rb_a),
                                          repeats=3),
            "iterate_set": _median_ms(lambda: sum(1 for _ in set_a),
                                      repeats=3),
            "serialize_roaring": _median_ms(lambda: rb_a.to_bytes(),
                                            repeats=3),
            "deserialize_roaring": _median_ms(
                lambda: RoaringBitmap.from_bytes(rb_a.to_bytes()), repeats=3),
        },
    }
    return result


def run_benchmarks(seed: int = 20261229):
    return [benchmark_workload(w) for w in make_workloads(seed=seed)]


# ---------------------------------------------------------------------------
# Oracle testing against Python sets
# ---------------------------------------------------------------------------

def run_oracle(seed: int = 424242, trials: int = 400):
    """Randomised differential test: every bitmap op vs a Python set.

    Returns dict with total checked operations and mismatch count.
    Workloads mix uniform values, clustered runs, and values straddling
    16-bit chunk boundaries, with cardinalities crossing the 4096 array
    threshold so all container conversions are exercised.
    """
    rng = random.Random(seed)
    operations = 0
    mismatches = 0

    def gen_values():
        style = rng.randrange(4)
        if style == 0:      # sparse uniform across several chunks
            return [rng.randrange(0, 6 * 65536)
                    for _ in range(rng.randrange(0, 300))]
        if style == 1:      # clustered runs
            vals = []
            for _ in range(rng.randrange(1, 12)):
                start = rng.randrange(0, 5 * 65536)
                vals.extend(range(start, start + rng.randrange(1, 900)))
            return vals
        if style == 2:      # dense single chunk (bitset territory)
            base = rng.randrange(0, 4) * 65536
            return [base + rng.randrange(65536)
                    for _ in range(rng.randrange(3000, 12000))]
        # boundary-heavy: values near chunk edges and universe extremes
        vals = [0, 1, 65534, 65535, 65536, 65537, 131071, 131072,
                (1 << 32) - 2, (1 << 32) - 1]
        vals += [rng.choice([65535, 65536, 131071, 131072])
                 + rng.randrange(-3, 4) for _ in range(60)]
        return [v for v in vals if 0 <= v < (1 << 32)]

    for _trial in range(trials):
        a_vals, b_vals = gen_values(), gen_values()
        rb_a, rb_b = RoaringBitmap(), RoaringBitmap()
        set_a, set_b = set(), set()
        # incremental adds (exercises mutation-time conversion)
        for v in a_vals:
            operations += 1
            if rb_a.add(v) != (v not in set_a):
                mismatches += 1
            set_a.add(v)
        for v in b_vals:
            rb_b.add(v)
            set_b.add(v)
            operations += 1
        # removals
        for v in rng.sample(a_vals, min(len(a_vals), 80)) if a_vals else []:
            operations += 1
            if rb_a.discard(v) != (v in set_a):
                mismatches += 1
            set_a.discard(v)
        # membership probes
        for _ in range(120):
            q = rng.randrange(0, 6 * 65536)
            operations += 1
            if (q in rb_a) != (q in set_a):
                mismatches += 1
        # binary ops
        for rb_result, set_result in [
                (rb_a & rb_b, set_a & set_b), (rb_a | rb_b, set_a | set_b),
                (rb_a ^ rb_b, set_a ^ set_b), (rb_a - rb_b, set_a - set_b),
                (rb_b - rb_a, set_b - set_a)]:
            operations += 1
            if rb_result.to_set() != set_result:
                mismatches += 1
            if len(rb_result) != len(set_result):
                mismatches += 1
        # cardinality / iteration order
        operations += 2
        if len(rb_a) != len(set_a) or rb_a.to_list() != sorted(set_a):
            mismatches += 1
        # rank / select
        sorted_a = sorted(set_a)
        for _ in range(25):
            q = rng.randrange(0, 6 * 65536)
            operations += 1
            if rb_a.rank(q) != sum(1 for v in set_a if v < q):
                mismatches += 1
            if sorted_a:
                k = rng.randrange(len(sorted_a))
                operations += 1
                if rb_a.select(k) != sorted_a[k]:
                    mismatches += 1
        # serialisation round-trip
        operations += 1
        if RoaringBitmap.from_bytes(rb_a.to_bytes()) != rb_a:
            mismatches += 1

    return {"seed": seed, "trials": trials, "operations_checked": operations,
            "mismatches": mismatches}
