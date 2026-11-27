"""Unit tests for RFC 9562 UUIDv7 generation, bit layout, and strict monotonicity."""

from __future__ import annotations

import unittest
from uuid import uuid4

from anamnesis.domain.ids import extract_unix_ms, is_uuid7, new_id, uuid7_from_ms


class TestUuidV7(unittest.TestCase):
    def test_new_id_sets_rfc9562_version_and_variant(self) -> None:
        uid = new_id()
        self.assertTrue(is_uuid7(uid))
        self.assertEqual(uid.version, 7)
        self.assertEqual((uid.int >> 62) & 0b11, 0b10)

    def test_uuid7_from_ms_roundtrips_48bit_timestamp(self) -> None:
        target_ms = 1_795_592_400_123
        uid = uuid7_from_ms(target_ms)
        self.assertTrue(is_uuid7(uid))
        self.assertEqual(extract_unix_ms(uid), target_ms)

    def test_strict_monotonic_ordering_across_burst_of_5000_ids(self) -> None:
        generated = [new_id() for _ in range(5_000)]
        self.assertEqual(len(set(generated)), 5_000)
        self.assertEqual(generated, sorted(generated))

    def test_rejects_uuidv4_and_out_of_range_timestamps(self) -> None:
        v4 = uuid4()
        self.assertFalse(is_uuid7(v4))
        with self.assertRaises(ValueError):
            extract_unix_ms(v4)
        with self.assertRaises(ValueError):
            uuid7_from_ms(-1)
        with self.assertRaises(ValueError):
            uuid7_from_ms(1 << 48)


if __name__ == "__main__":
    unittest.main()
