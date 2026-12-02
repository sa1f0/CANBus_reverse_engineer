"""Phase 2 verification using the pure idle portion of the Phase 1 fixture."""

import unittest
from statistics import pstdev

import can

from can_re_agent.hygiene.baseline import Classification as Kind, MessageKey, profile_idle
from can_re_agent.ingestion.can_listener import CanListener
from can_re_agent.ingestion.mock_bus import iter_mock_samples


class PhaseTwoTests(unittest.TestCase):
    def setUp(self):
        # Exactly 20 idle samples at 20 Hz, before any door or brake actions.
        self.samples = list(iter_mock_samples(seed=42, sample_count=20, start_timestamp=100.0))
        listener = CanListener()
        for sample in self.samples:
            for frame in sample.frames:
                listener.on_message_received(frame)
        self.frames = listener.slice(100.0, 101.0)
        self.profiles = profile_idle(self.frames)

    def profile_for(self, message):
        key = MessageKey(message.arbitration_id, message.is_extended_id, message.dlc, message.is_fd)
        return self.profiles[key]

    def test_low_nibble_counter_and_checksum_masks_are_exact(self):
        status = self.profile_for(self.samples[0].frames[1])
        self.assertEqual(status.sample_count, 20)
        self.assertEqual(status.exclusion_mask, bytes((0, 0, 0x0F, 0, 0, 0xFF)))
        self.assertEqual(status.bytes[2].static_mask, 0xF0)
        counters = [field for field in status.fields if field.classification == Kind.ROLLING_COUNTER]
        self.assertEqual([(field.start_bit, field.bit_length) for field in counters], [(16, 4)])
        self.assertEqual(status.bytes[5].classification, Kind.CHECKSUM)

    def test_rpm_noise_is_recorded_for_byte_and_word_without_masking(self):
        status = self.profile_for(self.samples[0].frames[1])
        rpm_values = [int.from_bytes(sample.frames[1].data[3:5], "little") for sample in self.samples]
        self.assertEqual(status.bytes[3].classification, Kind.ANALOG_JITTER)
        self.assertEqual(status.bytes[4].classification, Kind.STATIC)
        rpm = next(field for field in status.fields if field.start_bit == 24 and field.bit_length == 16)
        self.assertEqual(rpm.classification, Kind.ANALOG_JITTER)
        self.assertEqual(rpm.byte_order, "little")
        self.assertEqual(rpm.noise_floor.minimum, min(rpm_values))
        self.assertEqual(rpm.noise_floor.maximum, max(rpm_values))
        self.assertAlmostEqual(rpm.noise_floor.stddev, pstdev(rpm_values))
        self.assertGreater(rpm.noise_floor.stddev, 0)
        self.assertEqual(status.exclusion_mask[3:5], b"\x00\x00")

    def test_unchanged_frames_and_bytes_are_static_and_unmasked(self):
        for message in (self.samples[0].frames[0], self.samples[0].frames[2]):
            with self.subTest(can_id=message.arbitration_id):
                profile = self.profile_for(message)
                self.assertEqual(profile.classification, Kind.STATIC)
                self.assertTrue(all(byte.classification == Kind.STATIC for byte in profile.bytes))
                self.assertTrue(all(byte.static_mask == 0xFF for byte in profile.bytes))
                self.assertFalse(any(profile.exclusion_mask))
        status = self.profile_for(self.samples[0].frames[1])
        self.assertEqual(status.bytes[0].classification, Kind.STATIC)
        self.assertEqual(status.bytes[1].classification, Kind.STATIC)

    def test_timing_and_out_of_order_input(self):
        self.assertEqual(profile_idle(reversed(self.frames)), self.profiles)
        status = self.profile_for(self.samples[0].frames[1])
        self.assertAlmostEqual(status.median_period_s, 0.05, delta=0.004)
        self.assertGreater(status.period_stddev_s, 0)
        static = self.profile_for(self.samples[0].frames[2])
        self.assertEqual(static.sample_count, 4)
        self.assertAlmostEqual(static.median_period_s, 0.25, delta=0.004)

    def test_counter_requires_wrap_and_masks_upper_nibble_when_applicable(self):
        messages = [can.Message(timestamp=i, arbitration_id=1, data=[((i % 16) << 4) | 3]) for i in range(20)]
        profile = next(iter(profile_idle(messages).values()))
        self.assertEqual(profile.exclusion_mask, b"\xf0")
        self.assertEqual(profile.bytes[0].static_mask, 0x0F)
        short = next(iter(profile_idle(messages[:12]).values()))
        self.assertEqual(short.exclusion_mask, b"\x00")

    def test_corrupt_checksum_is_not_masked(self):
        messages = [sample.frames[1] for sample in self.samples]
        messages[-1].data[5] ^= 1
        profile = next(iter(profile_idle(messages).values()))
        self.assertNotEqual(profile.bytes[5].classification, Kind.CHECKSUM)
        self.assertEqual(profile.exclusion_mask[5], 0)

    def test_insufficient_evidence_empty_and_unsupported_frames(self):
        self.assertEqual(profile_idle([]), {})
        self.assertEqual(profile_idle([can.Message(is_error_frame=True), can.Message(is_remote_frame=True)]), {})
        single = next(iter(profile_idle([self.frames[0]]).values()))
        self.assertEqual(single.classification, Kind.UNKNOWN)
        self.assertTrue(all(byte.classification == Kind.UNKNOWN for byte in single.bytes))
        self.assertFalse(any(single.exclusion_mask))

    def test_message_formats_and_lengths_are_profiled_separately(self):
        messages = [can.Message(arbitration_id=1, is_extended_id=extended, data=data)
                    for extended, data in ((False, b"a"), (True, b"a"), (False, b"ab"))]
        self.assertEqual(len(profile_idle(messages)), 3)
        with self.assertRaises(ValueError):
            profile_idle([can.Message(data=b"a", dlc=2)])
        with self.assertRaises(ValueError):
            profile_idle([can.Message(timestamp=float("nan"))])


if __name__ == "__main__":
    unittest.main()
