import random
import unittest

from roaring_bitmap import RoaringBitmap


class TestBasicOps(unittest.TestCase):
    def test_empty(self):
        rb = RoaringBitmap()
        self.assertEqual(len(rb), 0)
        self.assertTrue(rb.is_empty())
        self.assertEqual(rb.to_list(), [])
        self.assertNotIn(0, rb)

    def test_add_contains_discard(self):
        rb = RoaringBitmap()
        self.assertTrue(rb.add(42)); self.assertFalse(rb.add(42))
        self.assertIn(42, rb)
        self.assertTrue(rb.discard(42)); self.assertFalse(rb.discard(42))
        self.assertEqual(len(rb), 0)

    def test_remove_raises(self):
        with self.assertRaises(KeyError):
            RoaringBitmap([1]).remove(2)

    def test_extremes(self):
        rb = RoaringBitmap([0, (1 << 32) - 1, 65535, 65536])
        self.assertIn(0, rb); self.assertIn((1 << 32) - 1, rb)
        self.assertEqual(rb.minimum(), 0)
        self.assertEqual(rb.maximum(), (1 << 32) - 1)

    def test_out_of_range(self):
        rb = RoaringBitmap()
        for bad in (-1, 1 << 32):
            with self.assertRaises(ValueError):
                rb.add(bad)
        with self.assertRaises(TypeError):
            rb.add("5")
        with self.assertRaises(TypeError):
            rb.add(True)

    def test_contains_wrong_type_is_false(self):
        self.assertNotIn("x", RoaringBitmap([1]))
        self.assertNotIn(-1, RoaringBitmap([1]))

    def test_iteration_sorted_across_chunks(self):
        vals = [200000, 5, 65536, 65535, 131072, 0]
        self.assertEqual(RoaringBitmap(vals).to_list(), sorted(vals))

    def test_from_iterable_dedup(self):
        self.assertEqual(len(RoaringBitmap.from_iterable([7, 7, 7, 8])), 2)

    def test_from_sorted_rejects_unsorted(self):
        with self.assertRaises(ValueError):
            RoaringBitmap.from_sorted([3, 1])

    def test_from_range(self):
        rb = RoaringBitmap.from_range(10, 20)
        self.assertEqual(rb.to_list(), list(range(10, 20)))

    def test_update_and_clear(self):
        rb = RoaringBitmap([1])
        rb.update([2, 3, 3])
        self.assertEqual(len(rb), 3)
        rb.clear()
        self.assertTrue(rb.is_empty())

    def test_copy_is_independent(self):
        rb = RoaringBitmap(range(100))
        clone = rb.copy()
        clone.add(10 ** 6)
        self.assertNotIn(10 ** 6, rb)
        self.assertEqual(len(rb), 100)

    def test_equality(self):
        self.assertEqual(RoaringBitmap([1, 2, 70000]),
                         RoaringBitmap([70000, 2, 1]))
        self.assertNotEqual(RoaringBitmap([1]), RoaringBitmap([2]))
        self.assertNotEqual(RoaringBitmap([1]), {1})

    def test_min_max_empty_raises(self):
        with self.assertRaises(ValueError):
            RoaringBitmap().minimum()
        with self.assertRaises(ValueError):
            RoaringBitmap().maximum()


class TestSetAlgebra(unittest.TestCase):
    def setUp(self):
        self.a = RoaringBitmap([1, 2, 3, 70000, 70001, 200000])
        self.b = RoaringBitmap([3, 4, 70001, 300000])

    def test_and(self):
        self.assertEqual((self.a & self.b).to_set(), {3, 70001})

    def test_or(self):
        self.assertEqual((self.a | self.b).to_set(),
                         {1, 2, 3, 4, 70000, 70001, 200000, 300000})

    def test_xor(self):
        self.assertEqual((self.a ^ self.b).to_set(),
                         {1, 2, 4, 70000, 200000, 300000})

    def test_andnot(self):
        self.assertEqual((self.a - self.b).to_set(), {1, 2, 70000, 200000})
        self.assertEqual((self.b - self.a).to_set(), {4, 300000})

    def test_named_aliases(self):
        self.assertEqual(self.a.intersection(self.b), self.a & self.b)
        self.assertEqual(self.a.union(self.b), self.a | self.b)
        self.assertEqual(self.a.symmetric_difference(self.b), self.a ^ self.b)
        self.assertEqual(self.a.difference(self.b), self.a - self.b)

    def test_operands_not_mutated_or_aliased(self):
        result = self.a | self.b
        result.add(999999)
        self.assertNotIn(999999, self.a)
        self.assertNotIn(999999, self.b)
        self.assertEqual(len(self.a), 6)

    def test_subset_superset(self):
        self.assertTrue(RoaringBitmap([1, 3]).is_subset(self.a))
        self.assertTrue(self.a.is_superset(RoaringBitmap([1, 3])))
        self.assertFalse(self.a.is_subset(self.b))

    def test_intersects(self):
        self.assertTrue(self.a.intersects(self.b))
        self.assertFalse(self.a.intersects(RoaringBitmap([123456])))

    def test_jaccard(self):
        self.assertAlmostEqual(self.a.jaccard(self.b), 2 / 8)
        self.assertEqual(RoaringBitmap().jaccard(RoaringBitmap()), 1.0)

    def test_op_with_wrong_type(self):
        with self.assertRaises(TypeError):
            self.a & {1, 2}


class TestRankSelect(unittest.TestCase):
    def test_rank(self):
        rb = RoaringBitmap([10, 20, 30, 70000])
        self.assertEqual(rb.rank(0), 0)
        self.assertEqual(rb.rank(10), 0)
        self.assertEqual(rb.rank(11), 1)
        self.assertEqual(rb.rank(70000), 3)
        self.assertEqual(rb.rank(1 << 32), 4)

    def test_select(self):
        rb = RoaringBitmap([10, 20, 30, 70000])
        self.assertEqual([rb.select(i) for i in range(4)],
                         [10, 20, 30, 70000])
        with self.assertRaises(IndexError):
            rb.select(4)
        with self.assertRaises(IndexError):
            rb.select(-1)

    def test_rank_select_inverse(self):
        rng = random.Random(3)
        vals = sorted(rng.sample(range(500000), 5000))
        rb = RoaringBitmap(vals)
        for k in (0, 1, 2500, 4999):
            self.assertEqual(rb.rank(rb.select(k)), k)


class TestContainerSelection(unittest.TestCase):
    def test_sparse_uses_array(self):
        stats = RoaringBitmap([1, 1000, 60000]).container_stats()
        self.assertEqual(stats["array"], 1)

    def test_clustered_uses_run(self):
        stats = RoaringBitmap(range(100000, 140000)).container_stats()
        self.assertGreaterEqual(stats["run"], 1)
        self.assertEqual(stats["bitset"], 0)

    def test_dense_random_uses_bitset(self):
        rng = random.Random(5)
        rb = RoaringBitmap(rng.sample(range(65536), 30000))
        self.assertEqual(rb.container_stats()["bitset"], 1)

    def test_full_chunk_is_one_run(self):
        rb = RoaringBitmap(range(65536))
        stats = rb.container_stats()
        self.assertEqual(stats["run"], 1)
        self.assertLess(rb.serialized_size(), 64)

    def test_incremental_add_converts(self):
        rb = RoaringBitmap()
        for v in range(0, 20000, 2):   # 10000 scattered in one chunk
            rb.add(v)
        self.assertEqual(rb.container_stats()["bitset"], 1)
        self.assertEqual(len(rb), 10000)

    def test_incremental_remove_converts_back(self):
        rng = random.Random(11)
        vals = rng.sample(range(65536), 20000)
        rb = RoaringBitmap(vals)
        self.assertEqual(rb.container_stats()["bitset"], 1)
        for v in vals[100:]:
            rb.discard(v)
        self.assertEqual(len(rb), 100)
        self.assertEqual(rb.container_stats()["bitset"], 0)

    def test_optimise(self):
        rb = RoaringBitmap(range(5000))
        rb.optimise()
        self.assertEqual(rb.container_stats()["run"], 1)
        self.assertEqual(rb.to_list(), list(range(5000)))


class TestOracleSmall(unittest.TestCase):
    def test_random_workloads_vs_set(self):
        from roaring_bitmap.benchmark import run_oracle
        result = run_oracle(seed=123, trials=60)
        self.assertEqual(result["mismatches"], 0)
        self.assertGreater(result["operations_checked"], 5000)


if __name__ == "__main__":
    unittest.main()
