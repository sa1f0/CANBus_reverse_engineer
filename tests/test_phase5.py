"""Phase 5 replay and independent packed-field checks."""

import math
import unittest
from dataclasses import replace

from cantools.database.can import Message, Signal

from can_re_agent.hygiene.baseline import MessageKey, profile_idle
from can_re_agent.ingestion.can_listener import CanListener
from can_re_agent.ingestion.mock_bus import iter_mock_samples
from can_re_agent.sensors.ground_truth import SpeedSample, SpeedStream, streams_from_mock
from can_re_agent.solvers.continuous import match_continuous


class PhaseFiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = list(iter_mock_samples(seed=42, start_timestamp=100))
        capture = CanListener()
        for sample in cls.samples:
            for message in sample.frames:
                capture.on_message_received(message)
        cls.baseline = profile_idle(capture.slice(100, 100.98))
        cls.frames = capture.slice(102, 110)
        cls.speed, cls.imu = streams_from_mock(cls.samples)
        cls.motion_id = cls.samples[0].frames[0].arbitration_id

    def assert_motion_field(self, best, bit, order, signed):
        self.assertEqual(best.message_key, MessageKey(self.motion_id, False, 8, False))
        self.assertEqual((best.start_bit, best.bit_length, best.byte_order, best.is_signed),
                         (bit, 16, order, signed))
        self.assertGreater(best.r_squared, 0.95)
        self.assertAlmostEqual(best.scale, 0.01, delta=0.00001)
        self.assertAlmostEqual(best.offset, 0.0, delta=0.002)

    def test_speed_sweep_and_equivalent_sign_hypothesis(self):
        candidates = match_continuous(self.frames, self.baseline, self.speed)
        self.assert_motion_field(candidates[0], 7, "big_endian", False)
        self.assertEqual(candidates[0].lag_ms, 0)
        signed = next(c for c in candidates if c.message_key == candidates[0].message_key
                      and c.start_bit == 7 and c.bit_length == 16 and c.byte_order == "big_endian"
                      and c.is_signed)
        self.assertEqual(signed.r_squared, candidates[0].r_squared)

    def test_signed_steering_crosses_zero_and_rejects_unsigned_rollover(self):
        truth = [sample.ground_truth for sample in self.samples]
        self.assertLess(min(s.steering_angle_deg for s in truth), 0)
        self.assertGreater(max(s.steering_angle_deg for s in truth), 0)
        candidates = match_continuous(self.frames, self.baseline, truth, "steering_angle_deg",
                                      min_r_squared=0)
        best = candidates[0]
        self.assert_motion_field(best, 48, "little_endian", True)
        unsigned = next(c for c in candidates if c.message_key == best.message_key
                        and c.start_bit == 48 and c.bit_length == 16
                        and c.byte_order == "little_endian" and not c.is_signed)
        self.assertGreater(unsigned.normalized_variation, best.normalized_variation)
        self.assertLess(unsigned.score, unsigned.r_squared)

    def test_imu_yaw_recovers_its_own_field(self):
        best = match_continuous(self.frames, self.baseline, self.imu, "yaw_rate_deg_s")[0]
        self.assert_motion_field(best, 39, "big_endian", True)

    def test_sensor_lag_keeps_packing_and_calibration(self):
        for delay in (150, -150):
            with self.subTest(delay=delay):
                delayed = SpeedStream(replace(s, timestamp=s.timestamp + delay / 1000) for s in self.speed)
                best = match_continuous(self.frames, self.baseline, delayed)[0]
                self.assert_motion_field(best, 7, "big_endian", False)
                self.assertEqual(best.lag_ms, delay)

    def test_non_aligned_fields_limited_by_physical_exclusion_bits(self):
        for order, start, physical_mask in (("big_endian", 2, bytes([7, 255, 128])),
                                            ("little_endian", 5, bytes([224, 255, 1]))):
            with self.subTest(order=order):
                encoder = Message(0x321, "Sweep", 3, [Signal("x", start, 12, byte_order=order)])
                frames, truth = [], []
                for i in range(120):
                    value = round(2048 + 2000 * math.sin(i / 13))
                    payload = encoder.encode({"x": value})
                    frames.append(replace(self.frames[0], arbitration_id=0x321, dlc=3,
                                          timestamp=i / 20, data=payload))
                    truth.append(SpeedSample(i / 20, 5000 - 0.75 * value))
                key, idle = next(iter(profile_idle(frames[:10]).items()))
                masked = tuple(replace(b, exclusion_mask=255 ^ m) for b, m in zip(idle.bytes, physical_mask))
                matches = match_continuous(frames, {key: replace(idle, bytes=masked)}, truth)
                best = matches[0]
                self.assertEqual((best.start_bit, best.bit_length, best.byte_order, best.is_signed),
                                 (start, 12, order, False))
                self.assertAlmostEqual(best.scale, -0.75)
                self.assertAlmostEqual(best.offset, 5000)
                for candidate in matches:
                    # Validate every reported footprint with an independent DBC encoder.
                    signal = Signal("x", candidate.start_bit, candidate.bit_length, byte_order=candidate.byte_order)
                    footprint = Message(1, "Field", 3, [signal]).encode({"x": (1 << candidate.bit_length) - 1})
                    self.assertFalse(any(b & ~allowed for b, allowed in zip(footprint, physical_mask)))

    def test_motorola_rpm_retains_the_observed_low_bit(self):
        # The adjacent byte-aligned interpretation at start 7 loses one bit.
        encoder = Message(0x317, "Motor", 4, [Signal("rpm", 6, 16, byte_order="big_endian")])
        frames, truth = [], []
        for i in range(160):
            raw = round(8190 + 47 * math.sin(i / 12))
            frames.append(replace(self.frames[0], arbitration_id=encoder.frame_id, dlc=4,
                                  timestamp=i / 20, data=encoder.encode({"rpm": raw})))
            truth.append(SpeedSample(i / 20, raw * 0.25))
        matches = match_continuous(frames, {}, truth)
        candidates = [m for m in matches if m.byte_order == "big_endian" and not m.is_signed
                      and m.bit_length == 16 and m.start_bit in (6, 7)]
        self.assertEqual([m.start_bit for m in candidates], [6, 7])
        self.assertGreater(candidates[1].r_squared, 0.999)
        self.assertAlmostEqual(candidates[0].scale, 0.25)

    def test_flat_or_disjoint_reference_has_no_fit(self):
        for values in ([replace(s, speed_mps=0) for s in self.speed],
                       [replace(s, timestamp=s.timestamp + 60) for s in self.speed]):
            self.assertEqual(match_continuous(self.frames, self.baseline, values), [])
