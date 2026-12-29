import random
import struct
import unittest
import zlib

from roaring_bitmap import RoaringBitmap, serialize, deserialize
from roaring_bitmap.serialization import MAGIC


class TestRoundTrip(unittest.TestCase):
    def assert_roundtrip(self, rb):
        data = rb.to_bytes()
        clone = RoaringBitmap.from_bytes(data)
        self.assertEqual(clone, rb)
        self.assertEqual(clone.to_bytes(), data)
        return data

    def test_empty(self):
        self.assert_roundtrip(RoaringBitmap())

    def test_sparse_array_containers(self):
        self.assert_roundtrip(RoaringBitmap([0, 5, 70000, 4000000]))

    def test_run_containers(self):
        self.assert_roundtrip(RoaringBitmap(range(1000, 5000)))

    def test_bitset_container(self):
        rng = random.Random(8)
        self.assert_roundtrip(RoaringBitmap(rng.sample(range(65536), 30000)))

    def test_mixed_containers(self):
        rng = random.Random(9)
        vals = (list(range(0, 3000))                       # run
                + rng.sample(range(65536, 131072), 25000)  # bitset
                + [200000, 200005, 200100])                # array
        rb = RoaringBitmap(vals)
        stats = rb.container_stats()
        self.assertEqual((stats["run"], stats["bitset"], stats["array"]),
                         (1, 1, 1))
        self.assert_roundtrip(rb)

    def test_extreme_values(self):
        self.assert_roundtrip(RoaringBitmap([0, (1 << 32) - 1]))

    def test_module_level_functions(self):
        rb = RoaringBitmap([1, 2, 3])
        self.assertEqual(deserialize(serialize(rb)), rb)

    def test_magic_header(self):
        self.assertTrue(RoaringBitmap([1]).to_bytes().startswith(MAGIC))

    def test_clustered_compression_ratio(self):
        # 100k consecutive values should serialise to a few dozen bytes.
        rb = RoaringBitmap(range(100000))
        self.assertLess(len(rb.to_bytes()), 100)


class TestCorruption(unittest.TestCase):
    def setUp(self):
        self.data = bytearray(RoaringBitmap(range(0, 10000, 3)).to_bytes())

    def test_flipped_payload_byte_detected(self):
        bad = bytearray(self.data)
        bad[len(bad) // 2] ^= 0xFF
        with self.assertRaises(ValueError):
            RoaringBitmap.from_bytes(bytes(bad))

    def test_flipped_crc_detected(self):
        bad = bytearray(self.data)
        bad[-1] ^= 0x01
        with self.assertRaises(ValueError):
            RoaringBitmap.from_bytes(bytes(bad))

    def test_truncated(self):
        with self.assertRaises(ValueError):
            RoaringBitmap.from_bytes(bytes(self.data[:20]))

    def test_empty_input(self):
        with self.assertRaises(ValueError):
            RoaringBitmap.from_bytes(b"")

    def test_bad_magic_with_valid_crc(self):
        body = b"XXXX" + bytes(self.data[4:-4])
        forged = body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)
        with self.assertRaises(ValueError):
            RoaringBitmap.from_bytes(forged)

    def test_trailing_bytes_with_valid_crc(self):
        body = bytes(self.data[:-4]) + b"\x00\x00"
        forged = body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)
        with self.assertRaises(ValueError):
            RoaringBitmap.from_bytes(forged)

    def test_wrong_type(self):
        with self.assertRaises(TypeError):
            RoaringBitmap.from_bytes("not bytes")


if __name__ == "__main__":
    unittest.main()
