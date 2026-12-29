# Roaring Bitmap Compression Engine (from scratch)

A compressed bitmap engine in pure Python (stdlib core), implementing the
Roaring Bitmap design from scratch: 32-bit values are split into a high
16-bit key and a low 16-bit part, and each 65,536-value chunk is stored in
whichever of three container types is smallest for its contents. It supports
AND / OR / XOR / ANDNOT set algebra, rank/select, and a compact binary
serialisation format with CRC32 integrity checking.

**Correctness headline:** an oracle differential test cross-checks every
operation against Python `set` — **2,272,493 operations checked, 0
mismatches** (400 seeded random trials mixing sparse, clustered, dense and
chunk-boundary workloads). 117 unit tests pass.

## Why compressed bitmaps?

A naive bitset over a 4M-value universe always costs 512 KiB, whether it
holds 400 values or 2M. A Python `set` of 2M ints costs ~126 MB. Roaring
bitmaps adapt per chunk: sparse chunks cost 2 bytes/value, dense chunks
cost 1 bit/value, and clustered chunks cost 4 bytes per *run* — so the
same structure stays small across all densities and still supports fast
set algebra. This is the format used by Lucene, Spark, Druid and many
columnar databases for index intersection.

## Architecture

```
value (uint32) ──► key = value >> 16 ──► dict[key -> Container]
                   low = value & 0xFFFF        │
                                               ├─ ArrayContainer   sorted uint16 list   (sparse)
                                               ├─ BitsetContainer  8 KiB bitset as int  (dense)
                                               └─ RunContainer     [start, end] runs    (clustered)
```

| Module | Contents |
|---|---|
| `roaring_bitmap/containers.py` | The three container types, automatic conversion, pairwise container AND/OR/XOR/ANDNOT |
| `roaring_bitmap/bitmap.py` | `RoaringBitmap`: add/remove/contains, iteration, rank/select, set algebra, subset/Jaccard |
| `roaring_bitmap/serialization.py` | Binary format (`RBM1` magic, per-container entries, CRC32 trailer) with full validation on load |
| `roaring_bitmap/benchmark.py` | Synthetic workload generation, naive-bitset baseline, oracle test harness |
| `roaring_bitmap/experiment.py` | Runs oracle + benchmarks, writes `results/results.json` and the plots below |

**Automatic conversion.** After every mutation (and for every binary-op
result) the container representation is re-chosen by exact serialised size:
array = `2·cardinality` bytes, bitset = `8192` bytes, run =
`2 + 4·runs` bytes. Arrays convert up past 4,096 values (the classic
Roaring threshold, where 2·4096 = 8192), bitsets convert back down when
they thin out or become run-dominated, and run containers convert away
when their runs fragment. Run extraction from a bitset uses edge masks
(`bits & ~((bits << 1) & FULL_MASK)` finds every run start at once).

**Python-specific choices, stated plainly:** bitset containers store the
8 KiB bitset as a Python `int`, so bitset AND/OR/XOR run as C-level
big-int operations; array–array operations above 64 elements use
CPython's C-implemented set algebra instead of a Python two-pointer merge
(the merge path is kept for small arrays). A compiled Roaring
implementation would use SIMD merges everywhere and be far faster — this
project is about the data structure and its trade-offs, not beating C.

## Usage

```python
from roaring_bitmap import RoaringBitmap

a = RoaringBitmap.from_iterable([1, 2, 3, 70_000, 70_001])
b = RoaringBitmap.from_range(2, 100_000)

a.add(42)
42 in a                 # True
len(a & b)              # intersection cardinality
(a | b).to_list()[:5]   # sorted iteration
a.rank(70_000)          # values strictly below 70_000
a.select(0)             # smallest value
a.jaccard(b)            # |A∩B| / |A∪B|
a.container_stats()     # {'array': .., 'bitset': .., 'run': .., ...}

data = a.to_bytes()                 # compact, CRC32-protected
assert RoaringBitmap.from_bytes(data) == a
```

## Results (real measurements, synthetic workloads)

All workloads are **synthetic** (seeded generation, universe =
4,194,304 values; "clustered" = values in runs of ~512). Sizes and
latencies are real measurements from `python3 run_experiment.py` on
Python 3.12.3 (Linux x86-64); latencies are medians of 5 runs. Full data
in [`results/results.json`](results/results.json). Python-set size is an
approximation (`getsizeof(set) + 28·n`).

### Serialised size

| Workload | n | Roaring (B) | Naive bitset (B) | Python set (B, approx) | Roaring bits/elem |
|---|---:|---:|---:|---:|---:|
| random 0.01% | 419 | 1,300 | 524,288 | ~44,716 | 24.8 |
| random 0.1% | 4,194 | 8,850 | 524,288 | ~248,720 | 16.9 |
| random 1% | 41,943 | 84,348 | 524,288 | ~3,271,772 | 16.1 |
| random 10% | 419,430 | 524,750 | 524,288 | ~28,521,472 | 10.0 |
| random 50% | 2,097,152 | 524,750 | 524,288 | ~125,829,336 | 2.0 |
| clustered 0.1% | 4,608 | 131 | 524,288 | ~260,312 | 0.23 |
| clustered 1% | 41,984 | 756 | 524,288 | ~3,272,920 | 0.14 |
| clustered 10% | 419,842 | 3,718 | 524,288 | ~28,533,008 | 0.07 |

![Size vs density](docs/images/size_vs_density.png)

### Latency (ms, median)

| Workload | AND roaring | AND set | AND naive int | OR roaring | OR set | contains×4000 roaring | contains×4000 set | build roaring | build set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random 0.01% | 0.125 | 0.005 | 0.116 | 0.465 | 0.014 | 1.806 | 0.111 | 0.4 | 0.0 |
| random 0.1% | 0.927 | 0.101 | 0.047 | 2.306 | 0.259 | 2.134 | 0.153 | 2.5 | 0.2 |
| random 1% | 6.783 | 1.377 | 0.045 | 28.032 | 5.239 | 3.095 | 0.163 | 26.2 | 2.4 |
| random 10% | 20.557 | 20.423 | 0.043 | 1.731 | 78.236 | 1.870 | 0.202 | 417.8 | 68.8 |
| random 50% | 2.427 | 174.725 | 0.041 | 1.672 | 270.557 | 1.955 | 0.592 | 1,289.6 | 388.3 |
| clustered 0.1% | 0.005 | 0.095 | 0.082 | 0.120 | 0.172 | 1.225 | 0.223 | 2.0 | 0.1 |
| clustered 1% | 0.081 | 0.684 | 0.041 | 0.429 | 2.003 | 2.200 | 0.204 | 18.0 | 1.5 |
| clustered 10% | 1.087 | 20.577 | 0.043 | 1.560 | 63.181 | 3.433 | 0.402 | 243.7 | 34.9 |

![AND latency by workload](docs/images/and_latency_by_workload.png)
![Container distribution](docs/images/container_distribution.png)

### Reading the results honestly

- **Size is the win.** At 1% random density the bitmap is 39× smaller
  than a Python set and 6× smaller than a naive bitset; clustered data
  compresses to 0.07–0.23 bits/element (3,718 B for 419,842 values).
  At ≥10% *random* density every chunk is a bitset container, so size
  converges to the naive bitset (+462 B of headers) — no compression is
  possible there, and none is claimed.
- **The naive big-int bitset wins raw AND/OR latency at almost every
  density** (~0.04 ms): one C-level operation over the whole universe
  beats 64 per-container Python dispatches. Roaring's advantage over it
  is size and adaptivity, not latency in this implementation.
- **vs Python set:** roaring AND/OR wins big at high density (50%
  random AND: 2.4 ms vs 174.7 ms) and on clustered data (10% clustered
  AND: 1.1 ms vs 20.6 ms), and loses at low random density (1% AND:
  6.8 ms vs 1.4 ms) where per-container overhead dominates.
- **Membership and build are slower than `set`** (contains is ~3–19×
  slower; bulk build ~3–10× slower). Iteration over dense bitmaps is
  also slower than iterating a set, since each value is materialised
  through a Python generator.
- One quirk worth knowing: random-10% AND (20.6 ms) is slower than
  random-50% AND (2.4 ms) because the intersection thins each chunk
  from bitset to ~655 values, and converting 64 bitsets back to array
  containers costs more than the AND itself.

## Serialisation format

```
header : magic "RBM1" | version u8 | reserved u8 | num_containers u32
entry* : key u16 | type u8 | cardinality u32 | payload
         array: cardinality × u16 · bitset: 8192 B · run: u16 count + (start u16, length−1 u16)*
trailer: CRC32 u32 of all preceding bytes
```

Loading validates magic, version, CRC32, key ordering, payload lengths,
cardinality consistency and value ordering, raising `ValueError` on any
corruption or truncation (covered by tests, including forged-CRC cases).

## How to run

```bash
python3 -m unittest discover     # 117 tests (containers, bitmap, serialisation, oracle)
python3 run_experiment.py        # oracle (2.27M ops) + benchmarks -> results/results.json + plots
```

The core library is stdlib-only; `matplotlib` (see `requirements.txt`) is
used only for the plots.

## Limitations

- Pure Python: per-container dispatch and generator iteration dominate at
  low densities; a C/Rust Roaring library is 10–100× faster.
- Universe is uint32 only (no 64-bit Roaring extension, no portable
  Roaring format compatibility — the serialisation format here is custom).
- No SIMD/galloping intersection, no lazy/in-place binary ops, no
  memory-mapped or streaming serialisation.
- Bitset containers cache an 8 KiB `bytes` copy in memory for O(1)
  membership (serialised size unaffected); in-memory footprint of a
  dense bitmap can therefore be ~2× its serialised size.
- Benchmarks are synthetic and single-machine; treat latencies as
  indicative, sizes as exact.

## License

MIT — see [LICENSE](LICENSE).
