import random
import unittest

from roaring_bitmap.containers import (
    ArrayContainer, BitsetContainer, RunContainer,
    container_and, container_andnot, container_from_bits,
    container_from_runs, container_from_sorted_values, container_or,
    container_xor, maybe_convert, best_type, values_to_runs,
    runs_from_bits, bits_from_runs, count_runs_in_bits,
)


def make(kind, values):
    values = sorted(set(values))
    if kind == "array":
        return ArrayContainer(values)
    if kind == "bitset":
        return BitsetContainer.from_values(values)
    return RunContainer(values_to_runs(values))


class TestArrayContainer(unittest.TestCase):
    def test_add_contains_remove(self):
        c = ArrayContainer()
        self.assertTrue(c.add(5)); self.assertTrue(c.add(1))
        self.assertFalse(c.add(5))
        self.assertEqual(c.to_list(), [1, 5])
        self.assertIn(5, c); self.assertNotIn(6, c)
        self.assertTrue(c.remove(5)); self.assertFalse(c.remove(5))
        self.assertEqual(len(c), 1)

    def test_sorted_dedup_construction(self):
        self.assertEqual(ArrayContainer([9, 3, 3, 7]).to_list(), [3, 7, 9])

    def test_rank_select(self):
        c = ArrayContainer([10, 20, 30])
        self.assertEqual(c.rank(20), 1)
        self.assertEqual(c.rank(0), 0)
        self.assertEqual(c.rank(65536), 3)
        self.assertEqual(c.select(2), 30)

    def test_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            ArrayContainer().add(65536)
        with self.assertRaises(ValueError):
            ArrayContainer().add(-1)


class TestBitsetContainer(unittest.TestCase):
    def test_add_contains_remove(self):
        c = BitsetContainer.from_values([0, 65535, 100])
        self.assertEqual(len(c), 3)
        self.assertIn(65535, c); self.assertNotIn(101, c)
        self.assertFalse(c.add(100)); self.assertTrue(c.add(101))
        self.assertTrue(c.remove(0)); self.assertFalse(c.remove(0))
        self.assertEqual(c.to_list(), [100, 101, 65535])

    def test_bytes_roundtrip(self):
        c = BitsetContainer.from_values([1, 8, 4096, 65535])
        data = c.to_bytes()
        self.assertEqual(len(data), 8192)
        self.assertEqual(BitsetContainer.from_bytes(data).to_list(),
                         c.to_list())

    def test_bytes_wrong_length(self):
        with self.assertRaises(ValueError):
            BitsetContainer.from_bytes(b"\x00" * 100)

    def test_rank(self):
        c = BitsetContainer.from_values([5, 10, 15])
        self.assertEqual(c.rank(10), 1)
        self.assertEqual(c.rank(65536), 3)
        self.assertEqual(c.rank(0), 0)

    def test_full_chunk(self):
        c = BitsetContainer((1 << 65536) - 1)
        self.assertEqual(len(c), 65536)
        self.assertEqual(c.num_runs(), 1)
        self.assertEqual(c.to_runs(), [[0, 65535]])


class TestRunContainer(unittest.TestCase):
    def test_construction_merges_adjacent(self):
        c = RunContainer([[10, 20], [21, 30], [40, 40], [5, 8]])
        self.assertEqual(c.runs, [[5, 8], [10, 30], [40, 40]])
        self.assertEqual(len(c), 4 + 21 + 1)

    def test_add_bridges_runs(self):
        c = RunContainer([[0, 5], [7, 10]])
        self.assertTrue(c.add(6))
        self.assertEqual(c.runs, [[0, 10]])

    def test_add_extends_and_new(self):
        c = RunContainer([[10, 20]])
        c.add(9); c.add(21); c.add(100)
        self.assertEqual(c.runs, [[9, 21], [100, 100]])
        self.assertFalse(c.add(15))

    def test_remove_splits_run(self):
        c = RunContainer([[0, 10]])
        self.assertTrue(c.remove(5))
        self.assertEqual(c.runs, [[0, 4], [6, 10]])
        self.assertEqual(len(c), 10)

    def test_remove_edges_and_singleton(self):
        c = RunContainer([[0, 2], [9, 9]])
        c.remove(0); c.remove(2); c.remove(9)
        self.assertEqual(c.runs, [[1, 1]])
        self.assertFalse(c.remove(50))

    def test_contains_rank_select(self):
        c = RunContainer([[10, 19], [30, 39]])
        self.assertIn(19, c); self.assertNotIn(20, c)
        self.assertEqual(c.rank(30), 10)
        self.assertEqual(c.rank(35), 15)
        self.assertEqual(c.select(0), 10)
        self.assertEqual(c.select(10), 30)
        with self.assertRaises(IndexError):
            c.select(20)

    def test_invalid_run_rejected(self):
        with self.assertRaises(ValueError):
            RunContainer([[10, 5]])


class TestConversion(unittest.TestCase):
    def test_best_type_sparse_is_array(self):
        self.assertEqual(best_type(100, 100), "array")

    def test_best_type_dense_random_is_bitset(self):
        self.assertEqual(best_type(30000, 15000), "bitset")

    def test_best_type_clustered_is_run(self):
        self.assertEqual(best_type(30000, 10), "run")
        self.assertEqual(best_type(100, 1), "run")

    def test_from_sorted_sparse(self):
        c = container_from_sorted_values([1, 100, 5000, 60000])
        self.assertIsInstance(c, ArrayContainer)

    def test_from_sorted_clustered(self):
        c = container_from_sorted_values(list(range(1000, 2000)))
        self.assertIsInstance(c, RunContainer)
        self.assertEqual(len(c), 1000)

    def test_from_sorted_dense(self):
        rng = random.Random(1)
        vals = sorted(rng.sample(range(65536), 30000))
        c = container_from_sorted_values(vals)
        self.assertIsInstance(c, BitsetContainer)
        self.assertEqual(c.to_list(), vals)

    def test_from_empty_is_none(self):
        self.assertIsNone(container_from_sorted_values([]))
        self.assertIsNone(container_from_bits(0))
        self.assertIsNone(container_from_runs([]))

    def test_maybe_convert_array_overflow(self):
        c = ArrayContainer(range(0, 10000, 2))  # 5000 scattered values
        converted = maybe_convert(c)
        self.assertIsInstance(converted, BitsetContainer)
        self.assertEqual(converted.to_list(), c.to_list())

    def test_maybe_convert_bitset_shrinks(self):
        c = BitsetContainer.from_values([10, 20, 30])
        converted = maybe_convert(c)
        self.assertIsInstance(converted, ArrayContainer)

    def test_maybe_convert_run_explosion(self):
        # many singleton runs: array is smaller
        c = RunContainer([[i, i] for i in range(0, 2000, 2)])
        converted = maybe_convert(c)
        self.assertIsInstance(converted, ArrayContainer)
        self.assertEqual(len(converted), 1000)

    def test_runs_bits_roundtrip(self):
        runs = [[0, 0], [5, 9], [100, 200], [65535, 65535]]
        self.assertEqual(runs_from_bits(bits_from_runs(runs)), runs)
        self.assertEqual(count_runs_in_bits(bits_from_runs(runs)), 4)


class TestContainerOps(unittest.TestCase):
    """Every container-type pair x every operation vs Python sets."""

    A = [0, 1, 2, 3, 100, 101, 102, 5000, 60000, 65535]
    B = [2, 3, 4, 101, 103, 5000, 5001, 65535]
    OPS = [("and", container_and, lambda a, b: a & b),
           ("or", container_or, lambda a, b: a | b),
           ("xor", container_xor, lambda a, b: a ^ b),
           ("andnot", container_andnot, lambda a, b: a - b)]


def _add_op_tests():
    for kind_a in ("array", "bitset", "run"):
        for kind_b in ("array", "bitset", "run"):
            for op_name, op, ref in TestContainerOps.OPS:
                def test(self, ka=kind_a, kb=kind_b, op=op, ref=ref):
                    result = op(make(ka, self.A), make(kb, self.B))
                    expected = sorted(ref(set(self.A), set(self.B)))
                    got = result.to_list() if result is not None else []
                    self.assertEqual(got, expected)
                setattr(TestContainerOps,
                        f"test_{op_name}_{kind_a}_{kind_b}", test)


_add_op_tests()


class TestContainerOpsExtra(unittest.TestCase):
    def test_and_disjoint_is_none(self):
        self.assertIsNone(container_and(ArrayContainer([1]),
                                        ArrayContainer([2])))

    def test_or_with_empty(self):
        c = container_or(RunContainer([[5, 9]]), ArrayContainer())
        self.assertEqual(c.to_list(), list(range(5, 10)))

    def test_random_ops_vs_sets(self):
        rng = random.Random(99)
        for _ in range(60):
            a = sorted(rng.sample(range(65536), rng.randrange(0, 8000)))
            b = sorted(rng.sample(range(65536), rng.randrange(0, 8000)))
            ca = container_from_sorted_values(a) or ArrayContainer()
            cb = container_from_sorted_values(b) or ArrayContainer()
            for op, ref in [(container_and, set(a) & set(b)),
                            (container_or, set(a) | set(b)),
                            (container_xor, set(a) ^ set(b)),
                            (container_andnot, set(a) - set(b))]:
                result = op(ca, cb)
                got = result.to_list() if result is not None else []
                self.assertEqual(got, sorted(ref))


if __name__ == "__main__":
    unittest.main()
