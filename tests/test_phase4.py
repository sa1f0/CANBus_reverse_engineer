"""Phase 4 checks using timestamped CAN slices, idle profiles, and confirmations."""

import unittest
from dataclasses import replace

from can_re_agent.hygiene.baseline import Classification, profile_idle
from can_re_agent.ingestion.can_listener import CanListener
from can_re_agent.ingestion.mock_bus import iter_mock_samples
from can_re_agent.sensors.ground_truth import UserConfirmation
from can_re_agent.solvers.discrete import SignatureType as Sig, match_discrete


class PhaseFourTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        samples = list(iter_mock_samples(seed=42, start_timestamp=100))
        cls.listener = CanListener()
        for sample in samples:
            for message in sample.frames:
                cls.listener.on_message_received(message)
        cls.status_id = samples[0].frames[1].arbitration_id
        cls.baselines = profile_idle(cls.listener.slice(100, 100.98))
        cls.brake_on = next(s.ground_truth.timestamp for s in samples
                            if s.ground_truth.timestamp > 107 and s.ground_truth.brake_pressed)

    def matches(self, prompt, confirmed, *, settle_s=4.5):
        event = UserConfirmation("guided action", 100 + prompt, 100 + confirmed)
        frames = self.listener.slice(event.prompted_at - 2, event.confirmed_at + settle_s)
        matches = match_discrete(frames, self.baselines, event, settle_s=settle_s)
        scores = [m.confidence for m in matches]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(0 <= score <= 1 for score in scores))
        for match in matches:
            mask = int.from_bytes(self.baselines[match.message_key].exclusion_mask, "little")
            self.assertEqual(mask & (((1 << match.bit_length) - 1) << match.start_bit), 0)
        return matches

    def test_returned_switch_strictly_outranks_one_way_drift(self):
        template = self.listener.snapshot().frames[0]
        frames = [replace(template, timestamp=i / 20, dlc=1,
                          data=bytes([(i >= 40) | ((48 <= i < 72) << 1)])) for i in range(150)]
        matches = match_discrete(frames, {}, UserConfirmation("door", 2, 3.4))
        steps = [m for m in matches if m.signature_type == Sig.STEP_AND_HOLD and m.bit_length == 1]
        self.assertEqual([m.start_bit for m in steps], [1, 0])
        self.assertGreater(steps[0].confidence, steps[1].confidence)

    def test_brake_step_with_late_user_confirmation(self):
        confirmed = self.brake_on + 1.8
        matches = self.matches(7.4, confirmed - 100)
        self.assertIn((self.status_id, 8, 1, Sig.STEP_AND_HOLD),
                      [(m.arbitration_id, m.start_bit, m.bit_length, m.signature_type) for m in matches])

    def test_gear_field_outranks_its_individual_bits(self):
        best = self.matches(9.65, 10.1)[0]
        self.assertEqual((best.arbitration_id, best.start_bit, best.bit_length, best.signature_type),
                         (self.status_id, 13, 2, Sig.STEP_AND_HOLD))

    def test_door_lock_pulses_return_before_confirmation(self):
        for prompt, confirmed in ((1.31, 1.55), (2.11, 2.38)):
            with self.subTest(prompt=prompt):
                matches = self.matches(prompt, confirmed)
                # The second lock command overlaps a genuine gear change.
                best = next(m for m in matches if m.signature_type == Sig.BRIEF_PULSE)
                self.assertEqual((best.arbitration_id, best.start_bit, best.bit_length, best.signature_type),
                                 (self.status_id, 9, 1, Sig.BRIEF_PULSE))

    def test_each_blinker_requires_repeated_cycles_in_the_settle_window(self):
        for prompt, bit in ((2.95, 11), (5.95, 12)):
            with self.subTest(bit=bit):
                best = self.matches(prompt, prompt + 0.25)[0]
                self.assertEqual((best.arbitration_id, best.start_bit, best.bit_length, best.signature_type),
                                 (self.status_id, bit, 1, Sig.PERIODIC_TOGGLE))
                short = self.matches(prompt, prompt + 0.25, settle_s=0.75)
                self.assertFalse(any(m.arbitration_id == self.status_id and m.start_bit == bit
                                     and m.signature_type == Sig.PERIODIC_TOGGLE for m in short))

    def test_excluding_a_gear_bit_removes_all_overlapping_candidates(self):
        event = UserConfirmation("shift", 109.65, 110.1)
        frames = self.listener.slice(107.65, 114.6)
        baselines = self.baselines.copy()
        key = next(key for key in baselines if key.arbitration_id == self.status_id)
        baseline = baselines[key]
        profiles = list(baseline.bytes)
        profiles[1] = replace(profiles[1], exclusion_mask=0x20)
        baselines[key] = replace(baseline, bytes=tuple(profiles))
        matches = match_discrete(frames, baselines, event)
        self.assertFalse(any(m.start_bit <= 13 < m.start_bit + m.bit_length
                             for m in matches if m.message_key == key))

    def test_capture_gap_cannot_supply_missing_hold_evidence(self):
        event = UserConfirmation("brake", self.brake_on - 0.1, self.brake_on + 0.1)
        frames = self.listener.slice(self.brake_on - 1, self.brake_on + 2)
        frames = [f for f in frames if not self.brake_on + 0.11 < f.timestamp < self.brake_on + 1.0]
        matches = match_discrete(frames, self.baselines, event)
        self.assertFalse(any(m.arbitration_id == self.status_id and m.start_bit == 8 for m in matches))

    def test_settle_window_alone_cannot_introduce_an_unrelated_onset(self):
        matches = self.matches(0.2, 0.3)
        self.assertFalse(any(m.arbitration_id == self.status_id and 8 <= m.start_bit < 16
                             for m in matches))

    def test_toggle_frequency_band_and_active_low_pulse(self):
        prototype = self.listener.snapshot().frames[0]
        event = UserConfirmation("action", 100.95, 101.10)
        for hz in (0.5, 3.0, 5.0):
            with self.subTest(hz=hz):
                frames = []
                for tick in range(360):
                    on = tick >= 60 and int((tick - 60) * 2 * hz / 60) % 2 == 0
                    frames.append(replace(prototype, timestamp=100 + tick / 60, dlc=1, data=bytes([on])))
                matches = match_discrete(frames, {}, event)
                self.assertEqual(any(m.signature_type == Sig.PERIODIC_TOGGLE for m in matches), hz <= 3)

        frames = [replace(prototype, timestamp=100 + tick / 20, dlc=1,
                          data=bytes([0 if 20 <= tick < 23 else 1])) for tick in range(50)]
        self.assertEqual(match_discrete(frames, {}, event)[0].signature_type, Sig.BRIEF_PULSE)

    def test_half_second_excursion_is_outside_the_brief_pulse_limit(self):
        prototype = self.listener.snapshot().frames[0]
        event = UserConfirmation("switch", 100.9, 101.1)
        frames = [replace(prototype, timestamp=100 + tick / 20, dlc=1,
                          data=bytes([20 <= tick < 30])) for tick in range(60)]
        matches = match_discrete(frames, {}, event)
        self.assertFalse(any(m.signature_type == Sig.BRIEF_PULSE for m in matches))

    def test_idle_rpm_jitter_during_stationary_brake_press(self):
        # The first mock brake press occurs at idle. Also mirror the switch in an
        # idle-static bit of the noisy RPM byte to exercise mixed-use payloads.
        frames = []
        for frame in self.listener.slice(100, 102.49):
            if frame.arbitration_id == self.status_id:
                data = bytearray(frame.data)
                data[3] |= (data[1] & 1) << 7
                data[-1] = sum(data[:-1]) & 255
                frames.append(replace(frame, data=bytes(data)))
        baselines = profile_idle(f for f in frames if f.timestamp < 100.98)
        baseline = next(iter(baselines.values()))
        self.assertEqual(baseline.bytes[3].classification, Classification.ANALOG_JITTER)
        matches = match_discrete(frames, baselines, UserConfirmation("brake", 101.65, 102.0))
        steps = {m.start_bit for m in matches if m.bit_length == 1 and m.signature_type == Sig.STEP_AND_HOLD}
        self.assertTrue({8, 31} <= steps)
        noisy_bits = (0xFF ^ baseline.bytes[3].static_mask) << 24
        self.assertTrue(noisy_bits)
        self.assertFalse(any(noisy_bits & (((1 << m.bit_length) - 1) << m.start_bit) for m in matches))
        self.assertEqual(baseline.exclusion_mask[3:5], bytes(2))

    def test_event_driven_door_lock_with_sparse_updates(self):
        prototype = self.listener.snapshot().frames[0]
        event = UserConfirmation("lock", 100.9, 101.3)
        for updates, expected in (
            ([(100, 0), (101, 4)], Sig.STEP_AND_HOLD),
            ([(100, 0), (101, 4), (101.15, 0)], Sig.BRIEF_PULSE),
            ([(100, 0), (100.02, 0), (101, 4), (101.02, 4),
              (101.15, 0), (101.17, 0)], Sig.BRIEF_PULSE),
        ):
            with self.subTest(updates=updates):
                frames = [replace(prototype, timestamp=t, data=bytes([v]), dlc=1) for t, v in updates]
                matches = match_discrete(frames, {}, event)
                self.assertEqual([(m.start_bit, m.bit_length, m.signature_type) for m in matches],
                                 [(2, 1, expected)])
                self.assertLess(matches[0].confidence, 0.7)
                cyclic = profile_idle(replace(frames[0], timestamp=98 + i / 50) for i in range(30))
                self.assertEqual(match_discrete(frames, cyclic, event), [])

        # A burst of identical reports needs a previous state to identify a changed bit.
        burst = [replace(prototype, timestamp=t, data=b"\x04", dlc=1) for t in (101, 101.02)]
        self.assertEqual(match_discrete(burst, {}, event), [])
        idle = profile_idle(replace(burst[0], timestamp=t, data=b"\x00") for t in (96, 98))
        self.assertEqual([(m.start_bit, m.signature_type) for m in match_discrete(burst, idle, event)],
                         [(2, Sig.STEP_AND_HOLD)])

    def test_switch_bounce_before_the_settled_hold(self):
        prototype = self.listener.snapshot().frames[0]
        event = UserConfirmation("brake", 100.95, 101.5)
        for rebound_ticks in (1, 2):
            with self.subTest(rebound_ticks=rebound_ticks):
                frames = []
                for tick in range(60):
                    pressed = tick in (20, 21) or tick >= 22 + rebound_ticks
                    frames.append(replace(prototype, timestamp=100 + tick / 20,
                                          data=bytes([pressed]), dlc=1))
                matches = match_discrete(frames, {}, event)
                self.assertEqual([(m.start_bit, m.signature_type) for m in matches],
                                 [(0, Sig.STEP_AND_HOLD)])


if __name__ == "__main__":
    unittest.main()
