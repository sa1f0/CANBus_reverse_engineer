"""Offline checks for the Phase 1 ingestion path."""

import math
import unittest
from itertools import groupby
from threading import Event
from uuid import uuid4

import can

from can_re_agent.ingestion.can_listener import CanListener
from can_re_agent.ingestion.mock_bus import MockGear, iter_mock_samples


class PhaseOneTests(unittest.TestCase):
    def test_virtual_bus_capture_retains_latest_frames_in_receive_order(self):
        samples = list(iter_mock_samples(seed=42, sample_count=20))
        sent = [frame for sample in samples for frame in sample.frames]
        capacity = 7
        listener = CanListener(capacity)
        received_last = Event()
        channel = f"phase1-{uuid4()}"

        def mark_last(frame):
            if frame.timestamp == sent[-1].timestamp and frame.arbitration_id == sent[-1].arbitration_id:
                received_last.set()

        with (
            can.Bus(channel, interface="virtual", preserve_timestamps=True, ignore_config=True) as tx,
            can.Bus(channel, interface="virtual", ignore_config=True) as rx,
            can.Notifier(rx, [listener, mark_last], timeout=0.05) as notifier,
        ):
            for frame in sent:
                tx.send(frame)
            self.assertTrue(received_last.wait(timeout=3), "virtual bus did not deliver the last frame")
            self.assertIsNone(notifier.exception)

        snapshot = listener.snapshot()
        self.assertEqual(snapshot.received_count, len(sent))
        self.assertEqual(len(snapshot.frames), capacity)
        self.assertEqual(snapshot.evicted_count, len(sent) - capacity)
        for captured, original in zip(snapshot.frames, sent[-capacity:]):
            self.assertEqual(captured.timestamp, original.timestamp)
            self.assertEqual(captured.arbitration_id, original.arbitration_id)
            self.assertEqual(captured.data, bytes(original.data))
            self.assertEqual(captured.dlc, original.dlc)

    def test_buffer_preserves_payload_copy_and_frame_kinds(self):
        listener = CanListener(3)
        data_frame = can.Message(arbitration_id=0x123, data=b"\x11", is_extended_id=False)
        remote_frame = can.Message(arbitration_id=0x123, is_remote_frame=True, dlc=4)
        error_frame = can.Message(is_error_frame=True)
        for frame in (data_frame, remote_frame, error_frame):
            listener.on_message_received(frame)
        data_frame.data[0] = 0x22

        data, remote, error = listener.snapshot().frames
        self.assertEqual(data.data, b"\x11")
        self.assertFalse(data.is_extended_id)
        self.assertTrue(remote.is_extended_id)
        self.assertTrue(remote.is_remote_frame)
        self.assertEqual(remote.dlc, 4)
        self.assertFalse(remote.data)
        self.assertTrue(error.is_error_frame)

    def test_slice_selects_retained_frames_in_a_half_open_time_window(self):
        listener = CanListener(capacity=5)
        for index, timestamp in enumerate((9.0, 12.0, 11.0, 10.0, 10.0, 13.0)):
            listener.on_message_received(can.Message(timestamp=timestamp, data=[index]))

        frames = listener.slice(10.0, 12.0)
        self.assertEqual([frame.timestamp for frame in frames], [11.0, 10.0, 10.0])
        self.assertEqual([frame.data[0] for frame in frames], [2, 3, 4])
        self.assertEqual(listener.slice(9.0, 10.0), ())
        self.assertEqual(listener.slice(10.0, 10.0), ())
        with self.assertRaises(ValueError):
            listener.slice(12.0, 10.0)

    def test_default_buffer_retains_sixty_seconds_at_one_hundred_frames_per_second(self):
        listener = CanListener()
        for index in range(6_000):
            listener.on_message_received(can.Message(timestamp=index / 100))

        snapshot = listener.snapshot()
        self.assertEqual(len(snapshot.frames), 6_000)
        self.assertEqual(snapshot.evicted_count, 0)
        self.assertEqual(len(listener.slice(0.0, 60.0)), 6_000)

    def test_mock_seed_reproduces_frames_and_ground_truth(self):
        samples = list(iter_mock_samples(seed=42))
        repeated = list(iter_mock_samples(seed=42))
        self.assertEqual(len(repeated), len(samples))
        for sample, repeat in zip(samples, repeated):
            self.assertEqual(sample.ground_truth, repeat.ground_truth)
            self.assertEqual(len(sample.frames), len(repeat.frames))
            for frame, repeat_frame in zip(sample.frames, repeat.frames):
                self.assertTrue(frame.equals(repeat_frame, timestamp_delta=0))

        different = next(iter_mock_samples(seed=43))
        self.assertNotEqual(
            [frame.arbitration_id for frame in samples[0].frames],
            [frame.arbitration_id for frame in different.frames],
        )

    def test_mock_timeline_and_payloads_match_ground_truth(self):
        samples = list(iter_mock_samples(seed=42, start_timestamp=1234.0))
        self.assertEqual(samples[0].ground_truth.timestamp, 1234.0)
        self.assertEqual(samples[0].ground_truth.speed_mps, 0)
        self.assertGreater(max(sample.ground_truth.speed_mps for sample in samples), 0)
        self.assertEqual(samples[-1].ground_truth.speed_mps, 0)
        self.assertTrue(any(sample.ground_truth.door_open for sample in samples))

        previous_timestamp = 0.0
        for tick, sample in enumerate(samples):
            truth = sample.ground_truth
            self.assertGreater(truth.timestamp, previous_timestamp)
            previous_timestamp = truth.timestamp
            for frame in sample.frames:
                self.assertEqual(frame.timestamp, truth.timestamp)
            motion, status = (frame.data for frame in sample.frames[:2])
            self.assertEqual(len(motion), 8)
            self.assertAlmostEqual(int.from_bytes(motion[:2], "big") / 100, truth.speed_mps, places=2)
            self.assertAlmostEqual(
                int.from_bytes(motion[2:4], "little", signed=True) / 100,
                truth.longitudinal_accel_mps2,
                places=2,
            )
            self.assertAlmostEqual(
                int.from_bytes(motion[4:6], "big", signed=True) / 100, truth.yaw_rate_deg_s, places=2
            )
            self.assertAlmostEqual(
                int.from_bytes(motion[6:8], "little", signed=True) / 100,
                truth.steering_angle_deg,
                places=2,
            )
            self.assertEqual(bool(status[1] & 0x01), truth.brake_pressed)
            self.assertEqual(bool(status[1] & 0x02), truth.door_lock_pulse)
            self.assertEqual(bool(status[1] & 0x04), truth.door_open)
            self.assertEqual(bool(status[1] & 0x08), truth.left_blinker_on)
            self.assertEqual(bool(status[1] & 0x10), truth.right_blinker_on)
            self.assertEqual((status[1] >> 5) & 0x03, truth.gear)
            self.assertEqual(status[2] & 0x0F, tick % 16)
            self.assertEqual(int.from_bytes(status[3:5], "little"), round(truth.engine_rpm))
            self.assertEqual(status[-1], sum(status[:-1]) & 0xFF)
            self.assertEqual(len(sample.frames), 3 if tick % 5 == 0 else 2)

    def test_mock_idle_rpm_jitters_while_vehicle_is_stationary(self):
        samples = list(iter_mock_samples(seed=42, sample_count=20))
        rpms = [int.from_bytes(sample.frames[1].data[3:5], "little") for sample in samples]
        self.assertEqual(len(samples), 20)
        self.assertTrue(all(sample.ground_truth.speed_mps == 0 for sample in samples))
        self.assertTrue(all(792 <= rpm <= 808 for rpm in rpms))
        self.assertGreater(len(set(rpms)), 5)

    def test_mock_contains_brake_and_gear_holds_lock_pulses_and_periodic_blinkers(self):
        truth = [sample.ground_truth for sample in iter_mock_samples(seed=42)]
        brake_holds = [len(list(run)) for on, run in groupby(s.brake_pressed for s in truth) if on]
        self.assertEqual(len(brake_holds), 2)
        self.assertTrue(all(length >= 14 for length in brake_holds))

        gear_runs = [(gear, len(list(run))) for gear, run in groupby(s.gear for s in truth)]
        self.assertEqual(
            [gear for gear, _ in gear_runs],
            [MockGear.PARK, MockGear.DRIVE, MockGear.NEUTRAL, MockGear.REVERSE, MockGear.PARK],
        )
        self.assertTrue(all(length >= 6 for _, length in gear_runs))

        lock_pulses = [len(list(run)) for on, run in groupby(s.door_lock_pulse for s in truth) if on]
        self.assertEqual(len(lock_pulses), 3)
        self.assertTrue(all(2 <= length <= 4 for length in lock_pulses))

        for blinker in ("left_blinker_on", "right_blinker_on"):
            with self.subTest(blinker=blinker):
                runs = [(on, len(list(run))) for on, run in groupby(getattr(s, blinker) for s in truth)]
                self.assertEqual([on for on, _ in runs], [False, True, False, True, False, True, False])
                self.assertTrue(all(8 <= length <= 12 for _, length in runs[1:-1]))
        self.assertFalse(any(s.left_blinker_on and s.right_blinker_on for s in truth))

    def test_mock_steering_crosses_zero_with_synchronized_yaw(self):
        moving = [s.ground_truth for s in iter_mock_samples(seed=42) if s.ground_truth.speed_mps > 1]
        angles = [sample.steering_angle_deg for sample in moving]
        self.assertLess(min(angles), -1.0)
        self.assertGreater(max(angles), 1.0)
        for sample in moving:
            yaw_rate = math.degrees(
                sample.speed_mps * math.tan(math.radians(sample.steering_angle_deg)) / 2.7
            )
            self.assertAlmostEqual(sample.yaw_rate_deg_s, yaw_rate)


if __name__ == "__main__":
    unittest.main()
