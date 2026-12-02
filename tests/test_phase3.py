"""Phase 3 verification for sensor replay, CLI confirmations, and DBC priors."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from cantools.database.errors import UnsupportedDatabaseFormatError

from can_re_agent.ingestion.mock_bus import iter_mock_samples
from can_re_agent.sensors.ground_truth import (
    IMUSample,
    IMUStream,
    PriorLoader,
    SpeedSample,
    SpeedStream,
    UserConfirmation,
    UserPromptAdapter,
    streams_from_mock,
)

REFERENCE_DBC = '''\
VERSION ""
NS_ :
BS_:
BU_: Simulator
BO_ 291 Motion: 2 Simulator
 SG_ Speed : 7|16@0+ (0.01,0) [0|655.35] "m/s" Simulator
'''


class PhaseThreeTests(unittest.TestCase):
    def test_mock_streams_align_with_can_when_consumed_independently(self):
        samples = list(iter_mock_samples(seed=42, start_timestamp=1234.0))
        speed_stream, imu_stream = streams_from_mock(iter(samples))
        speeds = list(speed_stream)
        imu = list(imu_stream)

        self.assertEqual(len(speeds), len(samples))
        self.assertEqual(len(imu), len(samples))
        self.assertEqual(speeds[0].timestamp, 1234.0)
        self.assertGreater(max(reading.speed_mps for reading in speeds), 0)
        self.assertLess(min(reading.yaw_rate_deg_s for reading in imu), 0)
        for sample, speed_reading, imu_reading in zip(samples, speeds, imu):
            truth = sample.ground_truth
            self.assertEqual(speed_reading, SpeedSample(truth.timestamp, truth.speed_mps))
            self.assertEqual(
                imu_reading,
                IMUSample(truth.timestamp, truth.longitudinal_accel_mps2, truth.yaw_rate_deg_s),
            )
            for frame in sample.frames:
                self.assertEqual(speed_reading.timestamp, frame.timestamp)
                self.assertEqual(imu_reading.timestamp, frame.timestamp)
        self.assertEqual(list(speed_stream), speeds)
        self.assertEqual(list(imu_stream), imu)

    def test_streams_accept_lazy_typed_sources_with_acquisition_timestamps(self):
        speed = SpeedSample(125.2, 3.0)
        imu = IMUSample(125.3, 0.5, -2.0)
        for stream_type, sample in ((SpeedStream, speed), (IMUStream, imu)):
            with self.subTest(stream=stream_type.__name__):
                read = Mock()

                def source():
                    read()
                    yield sample

                stream = stream_type(source())
                read.assert_not_called()
                self.assertEqual(next(iter(stream)), sample)
                read.assert_called_once_with()

    def test_prompt_uses_cli_and_captures_time_on_both_sides_of_input(self):
        now = 10.0

        def respond(prompt):
            nonlocal now
            self.assertIn("Press the brake pedal.", prompt)
            self.assertIn("[y/N]", prompt)
            now = 12.5
            return " YES "

        with patch("builtins.input", side_effect=respond):
            adapter = UserPromptAdapter(clock=lambda: now)
            result = adapter.confirm("brake", "Press the brake pedal.")
        self.assertEqual(result, UserConfirmation("brake", prompted_at=10.0, confirmed_at=12.5))

    def test_unconfirmed_input_and_eof_produce_no_confirmation(self):
        for answer in ("", "n", "cancel", "later", EOFError()):
            with self.subTest(answer=answer):
                read_input = Mock(side_effect=[answer])
                clock = Mock(return_value=10.0)
                adapter = UserPromptAdapter(read_input=read_input, clock=clock)
                self.assertIsNone(adapter.confirm("brake", "Press the brake pedal."))
                clock.assert_called_once_with()

    def test_prompt_rejects_a_backwards_clock(self):
        adapter = UserPromptAdapter(read_input=lambda _: "y", clock=Mock(side_effect=[10.0, 9.0]))
        with self.assertRaisesRegex(ValueError, "clock moved backwards"):
            adapter.confirm("brake", "Press the brake pedal.")

    def test_loads_reference_dbc_as_unverified_hypothesis(self):
        self.assertIsNone(PriorLoader.load())
        with TemporaryDirectory() as directory:
            path = Path(directory) / "reference.dbc"
            path.write_text(REFERENCE_DBC, encoding="ascii")
            prior = PriorLoader.load(path)

        self.assertIsNotNone(prior)
        self.assertIs(prior.verified, False)
        self.assertEqual(prior.source_path, path.resolve())
        motion = prior.database.get_message_by_frame_id(0x123)
        self.assertEqual(motion.decode(b"\x01\x00"), {"Speed": 2.56})

    def test_supplied_invalid_or_missing_dbc_raises_an_error(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "reference.dbc"
            with self.assertRaises(FileNotFoundError):
                PriorLoader.load(path)
            path.write_text("This is not a DBC.", encoding="ascii")
            with self.assertRaises(UnsupportedDatabaseFormatError):
                PriorLoader.load(path)


if __name__ == "__main__":
    unittest.main()
