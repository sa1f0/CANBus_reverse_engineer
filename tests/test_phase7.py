"""Round-trip discovery output and verify receive-only telemetry."""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import can
from cantools.database import load_file
from cantools.database.errors import Error as CantoolsError
from rich.console import Console

from can_re_agent import main
from can_re_agent.agent.orchestrator import DiscoveryReport, Finding, Mode, SignalField
from can_re_agent.compiler.dbc_builder import compile_dbc, flagged_reasons
from can_re_agent.compiler.telemetry_ui import TelemetryDashboard, TelemetryUpdate, run_dashboard
from can_re_agent.hygiene.baseline import MessageKey
from can_re_agent.ingestion.can_listener import CanListener
from can_re_agent.ingestion.mock_bus import iter_mock_samples
from can_re_agent.main import _discover_mock, _read_reference_rows
from can_re_agent.sensors.ground_truth import IMUSample, SpeedSample, UserConfirmation, UserPromptAdapter


class PhaseSevenTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "test.dbc"
        key = MessageKey(0x413, False, 8, False)
        speed = SignalField(key, 7, 16, "big_endian", False, 0.01, 0, 1)
        steering = SignalField(key, 48, 16, "little_endian", True, 0.25, 1.5, 1)
        self.report = DiscoveryReport(Mode.COMPLETE, {
            "speed": Finding("speed", "m/s", speed),
            "steering": Finding("steering", "deg", steering),
        }, {}, ())

    def test_strict_round_trip_preserves_wire_layout_and_decodes_physical_values(self):
        # The same numeric ID can occur separately as a standard and extended frame.
        extended = SignalField(MessageKey(0x413, True, 12, True), 0, 8, "little_endian", False, 2, 1, 1)
        report = replace(self.report, high_confidence={
            **self.report.high_confidence, "pedal": Finding("pedal", "%", extended),
        })
        compile_dbc(report, self.path)
        dbc = load_file(self.path, strict=True)
        messages = {(m.frame_id, m.is_extended_frame): m for m in dbc.messages}
        self.assertEqual(len(messages), 2)
        for name, finding in report.high_confidence.items():
            field = finding.candidate
            key = field.message_key
            message = messages[key.arbitration_id, key.is_extended_id]
            signal = message.get_signal_by_name(name)
            self.assertEqual((message.length, message.is_fd), (key.dlc, key.is_fd))
            self.assertEqual((signal.start, signal.length, signal.byte_order, signal.is_signed),
                             (field.start_bit, field.bit_length, field.byte_order, field.is_signed))
            self.assertEqual((signal.scale, signal.offset, signal.unit),
                             (field.scale, field.offset, finding.unit))
        payload = bytes.fromhex("04 D2 00 00 00 00 D8 FF")
        values = messages[0x413, False].decode(payload)
        self.assertAlmostEqual(values["speed"], 12.34)
        self.assertAlmostEqual(values["steering"], -8.5)

    def test_flagged_reasons_round_trip_verbatim_without_active_signals(self):
        reasons = ('Prior said "left"; observed a different bit.',
                   'Evidence café → \\trace\\end\nTwo conflicting frames.')
        flagged = {
            "left_blinker": Finding("left_blinker", "", self.report.high_confidence["speed"].candidate, reasons),
            "door_open": Finding("door_open", "", None, ("No expected transition",)),
        }
        compile_dbc(replace(self.report, flagged=flagged), self.path)
        dbc = load_file(self.path, strict=True)
        self.assertEqual(flagged_reasons(dbc), {name: finding.reasons for name, finding in flagged.items()})
        text = self.path.read_text(encoding="utf-8")
        self.assertIn('CM_ "CAN discovery report:', text)
        self.assertNotIn("SG_ left_blinker", text)
        self.assertNotIn("SG_ door_open", text)
        self.assertEqual(sum(len(m.signals) for m in dbc.messages), 2)

    def test_overlap_rejection_preserves_existing_artifact(self):
        compile_dbc(self.report, self.path)
        previous = self.path.read_bytes()
        # Motorola speed spans physical byte 0 and byte 1.
        overlap = replace(self.report.high_confidence["steering"].candidate, start_bit=12)
        invalid = replace(self.report, high_confidence={
            **self.report.high_confidence, "overlap": Finding("overlap", "deg", overlap),
        })
        with self.assertRaisesRegex(CantoolsError, "overlap"):
            compile_dbc(invalid, self.path)
        self.assertEqual(self.path.read_bytes(), previous)
        load_file(self.path, strict=True)

    def test_dashboard_decodes_snapshots_once_and_renders_reference_and_confidence(self):
        report = replace(self.report, flagged={"door_open": Finding("door_open", "", None, ("No action",))})
        compile_dbc(report, self.path)
        listener = CanListener()
        for kwargs in ({}, {"is_extended_id": True}, {"is_fd": True}):
            listener.on_message_received(can.Message(timestamp=100, arbitration_id=0x413,
                data=bytes.fromhex("04 D2 00 00 00 00 D8 FF"),
                **({"is_extended_id": False} | kwargs)))
        snapshot = listener.snapshot()
        dashboard = TelemetryDashboard(self.path)
        speed = SpeedSample(100, 12.36)
        imu = tuple(IMUSample(99.7 + i * 0.1, value, -3.2) for i, value in enumerate((0, 1, 0, 1)))
        output = io.StringIO()
        console = Console(file=output, width=86, force_terminal=False)
        run_dashboard(dashboard, [TelemetryUpdate(snapshot, speed, imu)] * 2, console=console)
        self.assertEqual(dashboard.decoded_frames, 1)
        for value in ("12.34 m/s", "44.4 km/h", "12.36 m/s", "-8.50 deg", "-3.20 deg/s",
                      "Vibration proxy", "0.50 m/s^2", "2 verified", "1 flagged"):
            self.assertIn(value, output.getvalue())

    def test_discovered_mock_frames_decode_against_independent_measurements(self):
        report, samples = _discover_mock()
        self.assertFalse(report.flagged)
        self.assertEqual(len(report.high_confidence), 11)
        dbc = compile_dbc(report, self.path)
        motion = [sample for sample in samples[-240:] if sample.ground_truth.speed_mps > 0]
        self.assertTrue(motion)
        for sample in motion:
            motion_frame, status_frame, *_ = sample.frames
            # Test the saved DBC against real mock payloads, with no re-encoding.
            decoded = dbc.decode_message(motion_frame.arbitration_id, motion_frame.data)
            status = dbc.decode_message(status_frame.arbitration_id, status_frame.data)
            truth = sample.ground_truth
            self.assertAlmostEqual(decoded["speed"], truth.speed_mps, delta=0.006)
            self.assertAlmostEqual(decoded["steering"], truth.steering_angle_deg, delta=0.006)
            self.assertAlmostEqual(status["neutral_rpm"], truth.engine_rpm, delta=0.7)
            self.assertEqual(status["brake_switch"], int(truth.brake_pressed))
            self.assertEqual(status["gear_selector"], int(truth.gear))

    def test_live_reference_tail_retains_partial_and_future_rows(self):
        stream = io.StringIO("100,12,1,-2\n101,13,2,3\n")
        self.assertEqual(list(_read_reference_rows(stream, 100.1)),
                         [(SpeedSample(100, 12), IMUSample(100, 1, -2))])
        self.assertEqual(list(_read_reference_rows(stream, 101)),
                         [(SpeedSample(101, 13), IMUSample(101, 2, 3))])
        partial = io.StringIO("102,14,3,")
        self.assertEqual(list(_read_reference_rows(partial, 102)), [])
        self.assertEqual(partial.tell(), 0)

    def test_live_command_decodes_through_a_virtual_receive_bus(self):
        compile_dbc(self.report, self.path)
        output = io.StringIO()
        console = Console(file=output, width=86, force_terminal=False)
        host = SimpleNamespace(platform="linux", stderr=output)
        args = SimpleNamespace(dbc=self.path, channel="vcan0", capacity=32, reference_csv=None, seconds=0.4)
        with can.Bus(interface="virtual", channel="phase7-live", ignore_config=True) as tx:
            with can.Bus(interface="virtual", channel="phase7-live", ignore_config=True) as rx:
                tx.send(can.Message(arbitration_id=0x413, is_extended_id=False,
                                    data=bytes.fromhex("04 D2 00 00 00 00 D8 FF")))
                with (
                    patch.object(main, "sys", host),
                    patch.object(main.can, "Bus", return_value=rx) as open_bus,
                    patch.object(main, "run_dashboard", side_effect=lambda d, u: run_dashboard(d, u, console=console)),
                ):
                    self.assertEqual(main._live(args), 0)
                open_bus.assert_called_once_with(interface="socketcan", channel="vcan0", fd=True, ignore_config=True)
        self.assertIn("12.34 m/s", output.getvalue())

    def test_discover_on_virtual_bus_with_skips_and_optional_passive_verification(self):
        for with_reference in (False, True):
            with self.subTest(reference=with_reference):
                self._run_virtual_discovery(with_reference)

    def test_discover_countdown_on_virtual_bus(self):
        self._run_virtual_discovery(False, countdown=True)

    def test_countdown_timestamps_cover_capture_only_and_skip_is_immediate(self):
        now = 100.0
        delays = []
        answers = iter(("", " S "))

        def respond(_):
            nonlocal now
            now += 5  # Time at the keyboard is outside the action window.
            return next(answers)

        def delay(seconds):
            nonlocal now
            delays.append(seconds)
            now += seconds

        adapter = UserPromptAdapter(read_input=respond, clock=lambda: now, delay=delay, countdown=4)
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(adapter.confirm("left", "Hold left"), UserConfirmation("left", 108, 112))
            self.assertIsNone(adapter.confirm("right", "Hold right"))
        self.assertEqual(delays, [1, 1, 1, 4])
        self.assertIn("3\n2\n1\nGo. Capturing for 4s.", output.getvalue())

    def _run_virtual_discovery(self, with_reference, *, countdown=False):
        frames = []
        for tick in range(67):
            timestamp = 100 + tick / 2
            if countdown:
                value = 1 if 108.5 <= timestamp <= 112 else 2 if 120 <= timestamp <= 123.5 else 0
            else:
                # ICSim-style indicators emit one frame per half-cycle.
                value = 1 if tick in (11, 13, 15) else 2 if tick in (27, 29, 31) else 0
            frames.append(can.Message(timestamp=timestamp, arbitration_id=0x221,
                                      is_extended_id=False, data=[0, value]))
        argv = ["main", "discover", "--channel", "virtual", "--output", str(self.path), "--seconds", "0.2"]
        if countdown:
            argv += ["--countdown", "4"]
        if with_reference:
            reference_path = self.path.with_name("ref.csv")
            prior = self.path.with_name("prior.dbc")
            prior.write_text('VERSION ""\nNS_ :\nBS_:\nBU_: Ref\nBO_ 512 Motion: 2 Ref\n'
                             ' SG_ speed : 7|16@0+ (0.02,0) [0|100] "m/s" Ref\n', encoding="ascii")
            with reference_path.open("w", encoding="ascii") as stream:
                stream.write(",".join(main.REFERENCE_HEADER) + "\n")
                for sample in iter_mock_samples(start_timestamp=121.2):
                    truth = sample.ground_truth
                    frames.append(can.Message(timestamp=truth.timestamp, arbitration_id=512,
                                              is_extended_id=False, data=sample.frames[0].data[:2]))
                    stream.write(f"{truth.timestamp},{truth.speed_mps},{truth.longitudinal_accel_mps2},"
                                 f"{truth.yaw_rate_deg_s}\n")
            argv += ["--prior", str(prior), "--reference-csv", str(reference_path), "--motion-seconds", "12"]
        frames.sort(key=lambda frame: frame.timestamp)
        received = Event()

        class SynchronizedListener(CanListener):
            def on_message_received(self, message):
                super().on_message_received(message)
                if self.snapshot().received_count == len(frames):
                    received.set()

        now = 100.0
        sent = False
        output = io.StringIO()
        console = Console(file=output, width=86, force_terminal=False)
        with can.Bus(interface="virtual", channel="virtual", preserve_timestamps=True, ignore_config=True) as tx:
            def clock():
                nonlocal sent
                if not sent:
                    sent = True
                    for frame in frames:
                        tx.send(frame)
                    self.assertTrue(received.wait(3), "discover did not receive frames through the virtual bus")
                return now

            def sleep(seconds):
                nonlocal now
                now += seconds

            def respond(instruction):
                nonlocal now
                if countdown:
                    return "" if "LEFT indicator" in instruction or "RIGHT indicator" in instruction else "s"
                if "LEFT indicator" in instruction:
                    now = 108.7
                    return "y"
                if "RIGHT indicator" in instruction:
                    now = 116.7
                    return "y"
                return "n" if "brake" in instruction else ""

            with (
                patch.object(sys, "argv", argv),
                patch.object(main, "CanListener", SynchronizedListener),
                patch.object(main, "time", SimpleNamespace(time=clock, monotonic=clock, sleep=sleep)),
                patch("builtins.input", side_effect=respond),
                patch.object(main, "run_dashboard", side_effect=lambda d, u: run_dashboard(d, u, console=console)),
                redirect_stdout(output),
            ):
                self.assertEqual(main.main(), 0)
        dbc = load_file(self.path, strict=True)
        message = dbc.get_message_by_frame_id(0x221)
        self.assertEqual({signal.name for signal in message.signals}, {"left_blinker", "right_blinker"})
        self.assertEqual(message.decode(b"\x00\x02"), {"left_blinker": 0, "right_blinker": 1})
        flags = flagged_reasons(dbc)
        for name in ("door_open", "lock", "unlock"):
            self.assertIn("User did not confirm this trial", flags[name])
        self.assertIn("User did not confirm this trial", flags["brake_switch"])
        self.assertIn("User did not confirm this trial", flags["steering"])
        self.assertIn("Unresolved prerequisite: brake_switch", flags["gear_selector"])
        self.assertIn("2 verified", output.getvalue())
        self.assertIn("CAN live verifier", output.getvalue())
        if countdown:
            self.assertEqual(output.getvalue().count("3\n2\n1\nGo. Capturing for 4s."), 2)
        if with_reference:
            self.assertIn("Passive capture", output.getvalue())
            self.assertTrue(any("scale: observed" in reason for reason in flags["speed"]), flags["speed"])
        else:
            self.assertNotIn("Passive capture", output.getvalue())
